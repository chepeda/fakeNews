"""Independent T3 fine-tuning: local CPU handoff and two article-balanced GPU objectives."""
from pathlib import Path
import json
import math
import runpy
import sys
import time
import hashlib
import zipfile
import io

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

MAX_LENGTH = 256
OVERLAP = 96
OVERLAP_CANDIDATES = (0, 16, 24, 32, 48, 64, 96, 128)
HANDOFF_SCHEMA = 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def frame_digest(frame):
    # Stable across Windows/Linux and CSV serialization; includes row order and model inputs.
    h = hashlib.sha256()
    for row in frame[['row_id','label','title_raw','text_raw']].itertuples(index=False,name=None):
        data = [int(row[0]),int(row[1]),str(row[2]),str(row[3])]
        h.update((json.dumps(data,ensure_ascii=False,separators=(',',':'))+'\n').encode('utf-8'))
    return h.hexdigest()


def read_prepared(path):
    return pd.read_csv(path, keep_default_na=False,
                       dtype={'row_id': int, 'title_raw': str, 'text_raw': str})


def window_ranges(body_length, capacity, overlap):
    """Half-open intervals, including a single empty-body window."""
    if capacity < 0 or overlap < 0 or (body_length > capacity and capacity <= overlap):
        raise ValueError('Title/body incompatible with token budget and overlap.')
    if body_length <= capacity:
        return [(0, body_length)]
    windows = []
    start = 0
    while True:
        end = min(start + capacity, body_length)
        windows.append((start, end))
        if end == body_length:
            return windows
        start += capacity - overlap


def token_ids(tokenizer, text):
    return tokenizer(text, add_special_tokens=False, truncation=False,
                     verbose=False)['input_ids']


def native_pair(tokenizer, title, body, title_ids, body_ids):
    """Use exactly the original T0 tokenizer path, checking that no content is lost."""
    encoded = tokenizer(title, body, truncation=False, verbose=False,
                        return_special_tokens_mask=True)
    ids = encoded['input_ids']
    mask = encoded['special_tokens_mask']
    require(len(ids)==len(mask), 'Invalid special-token mask.')
    payload = [i for i,m in zip(ids,mask) if not m]
    require(payload==title_ids+body_ids,
            'Native pair content differs from standalone tokenization; inspect tokenizer inputs.')
    return ids, sum(mask)


def article_special_count(tokenizer, title, body, title_ids, body_ids):
    # The native fast-tokenizer call can treat an empty second string as a
    # single sequence, unlike build_inputs_with_special_tokens(title_ids, []).
    if not body_ids:
        _, count = native_pair(tokenizer,title,body,title_ids,body_ids)
        require(count in (tokenizer.num_special_tokens_to_add(pair=False),
                          tokenizer.num_special_tokens_to_add(pair=True)),
                'Unexpected empty-body special-token count.')
        return count
    return tokenizer.num_special_tokens_to_add(pair=True)


def analyze_overlap(datasets, tokenizer, sentence_tokenizer):
    """Same sentence-offset and window definitions as the original Colab EDA."""
    require(tokenizer.is_fast, 'Fast tokenizer required.')
    pair_special = tokenizer.num_special_tokens_to_add(pair=True)
    results, sentence_stats, budget_stats = [], [], []
    dev_budget = None
    for name, frame in datasets.items():
        counters = {o: dict(windows=0, sentences=0, complete_sentences=0,
                            body_tokens=0, repeated_tokens=0, input_tokens=0,
                            incompatible_articles=0) for o in OVERLAP_CANDIDATES}
        lengths, budget = [], []
        for row in tqdm(frame.itertuples(index=False), total=len(frame), desc=name):
            title_ids = token_ids(tokenizer, row.title_raw)
            encoded = tokenizer(row.text_raw, add_special_tokens=False,
                                return_offsets_mapping=True, truncation=False, verbose=False)
            n = len(encoded['input_ids'])
            special = article_special_count(tokenizer,row.title_raw,row.text_raw,title_ids,encoded['input_ids'])
            capacity = MAX_LENGTH - len(title_ids) - special
            total = len(title_ids) + n + special
            budget.append(dict(row_id=row.row_id, label=row.label,
                               title_tokens=len(title_ids), body_tokens=n,
                               total_tokens=total, special_tokens=special, body_window_capacity=capacity,
                               requires_sliding_window=total > MAX_LENGTH,
                               valid_overlap=capacity > OVERLAP))
            offsets = np.asarray(encoded['offset_mapping'], dtype=int).reshape(-1, 2)
            sentence_ranges = []
            for start_char, end_char in sentence_tokenizer.span_tokenize(row.text_raw):
                indices = np.flatnonzero((offsets[:, 1] > start_char) &
                                         (offsets[:, 0] < end_char) &
                                         (offsets[:, 1] > offsets[:, 0]))
                if len(indices):
                    start, end = int(indices[0]), int(indices[-1]) + 1
                    sentence_ranges.append((start, end))
                    lengths.append(end-start)
            for overlap, c in counters.items():
                try:
                    windows = window_ranges(n, capacity, overlap)
                except ValueError:
                    c['incompatible_articles'] += 1
                    continue
                processed = sum(e-s for s,e in windows)
                c['windows'] += len(windows)
                c['sentences'] += len(sentence_ranges)
                c['complete_sentences'] += sum(any(ws <= ss and se <= we for ws,we in windows)
                                               for ss,se in sentence_ranges)
                c['body_tokens'] += n
                c['repeated_tokens'] += processed-n
                c['input_tokens'] += processed + len(windows)*(len(title_ids)+special)
        budget = pd.DataFrame(budget)
        if name == 'Internal Validation':
            dev_budget = budget
        budget_stats.append(dict(dataset=name, articles=len(frame), special_tokens=pair_special,
                                 min_actual_special_tokens=int(budget.special_tokens.min()),
                                 max_actual_special_tokens=int(budget.special_tokens.max()),
                                 empty_body_articles=int((budget.body_tokens==0).sum()),
                                 max_title_tokens=int(budget.title_tokens.max()),
                                 mean_total_tokens=budget.total_tokens.mean(),
                                 median_total_tokens=budget.total_tokens.median(),
                                 max_total_tokens=int(budget.total_tokens.max()),
                                 articles_exceeding_limit=int(budget.requires_sliding_window.sum()),
                                 exceeding_limit_pct=100*budget.requires_sliding_window.mean(),
                                 mean_body_capacity=budget.body_window_capacity.mean(),
                                 min_body_capacity=int(budget.body_window_capacity.min()),
                                 overlap=OVERLAP,
                                 incompatible_articles=counters[OVERLAP]['incompatible_articles']))
        s = pd.Series(lengths, dtype=float)
        sentence_stats.append(dict(dataset=name, sentences=len(s), mean=s.mean(), median=s.median(),
                                   p90=s.quantile(.90), p95=s.quantile(.95), p99=s.quantile(.99), maximum=s.max()))
        for overlap,c in counters.items():
            den = max(c['sentences'], 1)
            results.append(dict(dataset=name, overlap=overlap,
                                complete_sentences_pct=100*c['complete_sentences']/den,
                                incomplete_sentences_pct=100*(c['sentences']-c['complete_sentences'])/den,
                                total_windows=c['windows'],
                                average_windows=c['windows']/max(len(frame)-c['incompatible_articles'],1),
                                extra_body_tokens_pct=100*c['repeated_tokens']/max(c['body_tokens'],1),
                                total_input_tokens=c['input_tokens'],
                                incompatible_articles=c['incompatible_articles']))
    return pd.DataFrame(budget_stats), pd.DataFrame(sentence_stats), pd.DataFrame(results), dev_budget


def article_features(tokenizer, title, body, overlap=OVERLAP):
    """Preserve original pair encoding and the entire body token sequence."""
    title_ids, body_ids = token_ids(tokenizer, title), token_ids(tokenizer, body)
    special = article_special_count(tokenizer,title,body,title_ids,body_ids)
    capacity = MAX_LENGTH-len(title_ids)-special
    windows = window_ranges(len(body_ids), capacity, overlap)
    records = []
    if len(windows)==1:
        # The canonical T0 call is authoritative for articles that fit.
        # Check the untruncated payload and the actual T0 input independently.
        native, count = native_pair(tokenizer,title,body,title_ids,body_ids)
        original = tokenizer(title,body,truncation='longest_first',max_length=MAX_LENGTH)['input_ids']
        require(native==original and count==special and len(original)<=MAX_LENGTH,
                'T0/T3 single-window encoding mismatch or unexpected truncation.')
        records.append((0,len(body_ids),{'input_ids':original,'attention_mask':[1]*len(original)}))
    else:
        for start,end in windows:
            ids = tokenizer.build_inputs_with_special_tokens(title_ids,body_ids[start:end])
            require(len(ids)==len(title_ids)+end-start+special and len(ids)<=MAX_LENGTH,
                    'Window exceeds input limit or has unexpected special tokens.')
            records.append((start,end,{'input_ids':ids,'attention_mask':[1]*len(ids)}))
    return records, len(title_ids), len(body_ids)


def _metrics(y, score):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    score = np.asarray(score,dtype=np.float64)
    y = np.asarray(y,dtype=int)
    pred = (score>0).astype(int)
    require(len(y)>0 and np.isfinite(score).all(), 'Invalid prediction scores.')
    loss = np.logaddexp(0,np.where(y==1,-score,score)).mean()
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    confidence = np.exp(-np.logaddexp(0,-np.abs(score)))
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0),macro_f1=f1_score(y,pred,average='macro',labels=[0,1],zero_division=0),
                validation_loss=loss,mean_confidence=confidence.mean(),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))



MODE = 'p2_extended_cleaning'
VARIANTS = ('II_A_chunk_level', 'II_B_article_level')
CONFIG = dict(model='distilroberta-base', max_length=MAX_LENGTH, overlap=OVERLAP,
              title_repeated=True, aggregation='mean_logit_difference',
              lr=2e-5, epochs=10, patience=3, min_delta=0.0,
              lr_threshold=1e-4, lr_patience=1, lr_factor=.5, min_lr=1e-7,
              seed=42, weight_decay=.01, gradient_clip=1.,
              effective_article_batch_size=32, microbatch_articles=4,
              forward_window_batch_size=16, gradient_checkpointing=True,
              mixed_precision='fp16', preprocessing=MODE, blender=False)


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def make_plans(frame, tokenizer, path, desc):
    count = tokens = 0
    with Path(path).open('w', encoding='utf-8', newline='\n') as f:
        for row in tqdm(frame.itertuples(index=False), total=len(frame), desc=desc):
            features, nt, nb = article_features(tokenizer, row.title_raw, row.text_raw)
            windows = [dict(start=s,end=e,input_ids=x['input_ids']) for s,e,x in features]
            item = dict(row_id=int(row.row_id), label=int(row.label), title_tokens=nt,
                        body_tokens=nb, windows=windows)
            f.write(json.dumps(item, separators=(',',':'))+'\n')
            count += len(windows)
            tokens += sum(len(w['input_ids']) for w in windows)
    return dict(articles=len(frame),windows=count,input_tokens=tokens,frame_digest=frame_digest(frame))


def build_local_job(project_root, drive_root, original_job_id='c0249ffe27af04c38a0e'):
    """Run EDA from local P2 prepared CSVs and export train/dev token windows. No model weights loaded."""
    from transformers import AutoTokenizer
    import transformers
    import nltk
    from nltk.tokenize import PunktTokenizer
    import tempfile
    project_root, drive_root = Path(project_root).resolve(), Path(drive_root)
    sys.path.insert(0,str(project_root))
    from metamodel.source import prepare
    from metamodel.split import read_original
    candidates = list((project_root/'metamodel_runs').glob(f'*/{original_job_id}/manifest.json'))
    require(len(candidates)==1, 'Expected one local original Model I job manifest.')
    source_root = candidates[0].parent
    old = read_json(candidates[0])
    require(old['job_id']==original_job_id and MODE in old['modes'], 'Wrong source job.')
    require(old['config']['model']==CONFIG['model'] and old['config']['max_length']==MAX_LENGTH,'Original model config mismatch.')
    require(sha256(project_root/'dataset'/'data.csv')==old['source_data_sha256'],'Original dataset changed.')
    # Only the original public pretrained revision is reused, not any trained weights.
    revision = read_json(drive_root/'runs'/original_job_id/'revision.json')['revision']
    require(isinstance(revision,str) and len(revision)==40 and all(c in '0123456789abcdef' for c in revision.lower()),'Expected immutable pretrained commit SHA.')
    tokenizer = AutoTokenizer.from_pretrained(CONFIG['model'],revision=revision,use_fast=True)
    frames = {role:read_prepared(source_root/MODE/f'{role}.csv') for role in ('train','dev')}
    membership = pd.read_csv(source_root/'split_roles.csv')
    for role, frame in frames.items():
        expected = membership.loc[membership.role==role,['row_id','label']].reset_index(drop=True)
        require(len(frame)==old['roles'][role] and frame.row_id.is_unique and set(frame.label)=={0,1},f'Invalid {role} frame.')
        require(frame[['row_id','label']].reset_index(drop=True).equals(expected),f'{role} membership mismatch.')
    require(set(frames['train'].row_id).isdisjoint(frames['dev'].row_id),'Train/dev overlap.')
    test_ids = pd.read_csv(source_root/'held_out_test_ids.csv').row_id
    require(len(test_ids)==old['held_out_test_count'] and test_ids.is_unique and set(test_ids).isdisjoint(set(frames['train'].row_id)|set(frames['dev'].row_id)),'Held-out membership mismatch.')
    ext_path = project_root/'dataset'/'validation_data.csv'
    external = prepare(read_original(ext_path,external=True),MODE)
    datasets = {'Internal Training':frames['train'],'Internal Validation':frames['dev'],'External Validation':external}
    nltk.download('punkt_tab',quiet=True)
    budget, sentences, overlap, dev_budget = analyze_overlap(datasets,tokenizer,PunktTokenizer('english'))
    require((overlap.loc[overlap.overlap==OVERLAP,'incompatible_articles']==0).all(),'Overlap incompatible with at least one article; no handoff exported.')
    base = project_root/'metamodel_runs'/old['run_id']/'model_II_training'
    base.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base,prefix='build_') as tmp:
        stage=Path(tmp)
        tokenizer.save_pretrained(stage/'tokenizer')
        for name,table in [('token_budget_summary',budget),('sentence_length_statistics',sentences),('overlap_comparison',overlap),('token_budget_dev',dev_budget)]:
            table.to_csv(stage/f'{name}.csv',index=False)
        roles={}
        for role,frame in frames.items():
            roles[role]=make_plans(frame,tokenizer,stage/f'{role}_windows.jsonl',f'Build {role} windows')
            name='Internal Training' if role=='train' else 'Internal Validation'
            expected=overlap.loc[(overlap.dataset==name)&(overlap.overlap==OVERLAP)].iloc[0]
            require(roles[role]['windows']==int(expected.total_windows) and roles[role]['input_tokens']==int(expected.total_input_tokens),f'{role} analysis/window count mismatch.')
        frames['dev'][['row_id','label','title_raw','text_raw']].to_csv(stage/'dev.csv',index=False)
        files={p.relative_to(stage).as_posix():sha256(p) for p in sorted(stage.rglob('*')) if p.is_file()}
        manifest=dict(schema=HANDOFF_SCHEMA,config=CONFIG,variants=list(VARIANTS),run_id=old['run_id'],original_job_id=original_job_id,
                      revision=revision,source_data_sha256=old['source_data_sha256'],external_data_sha256=sha256(ext_path),
                      roles=roles,files=files,module_sha256=sha256(__file__),transformers_local=transformers.__version__,
                      held_out_test_used=False,external_labels_used=False,external_used_for_overlap_selection=True)
        job_id=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:20]
        manifest['job_id']=job_id
        write_json(stage/'manifest.json',manifest)
        out=base/job_id; out.mkdir(exist_ok=True)
        archive=out/'model_II_training_job.zip'
        tmp_zip=archive.with_suffix('.tmp')
        with zipfile.ZipFile(tmp_zip,'w',zipfile.ZIP_DEFLATED) as z:
            for name in ['manifest.json',*files]: z.write(stage/name,name)
        with zipfile.ZipFile(tmp_zip) as z: require(z.testzip() is None,'Corrupt handoff.')
        tmp_zip.replace(archive)
        for name in ['manifest.json','token_budget_summary.csv','sentence_length_statistics.csv','overlap_comparison.csv','token_budget_dev.csv']:
            import shutil
            shutil.copy2(stage/name,out/name)
    print('Independent Model II job:',job_id)
    print('Training windows:',roles['train']['windows'],'| Validation windows:',roles['dev']['windows'])
    print('Local handoff:',archive)
    return budget,sentences,overlap,archive


def read_plans(path, expected, vocab_size, pair_special, single_special):
    plans=[]; seen=set(); tokens=windows=0
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            p=json.loads(line); rid=p['row_id']; label=p['label']; ws=p['windows']
            require(rid not in seen and label in (0,1) and len(ws)>0,'Invalid article plan.')
            seen.add(rid)
            nt,nb=p['title_tokens'],p['body_tokens']
            special=len(ws[0]['input_ids'])-nt-(ws[0]['end']-ws[0]['start'])
            require(special==pair_special or (nb==0 and special==single_special),'Unexpected special tokens.')
            require([(w['start'],w['end']) for w in ws]==window_ranges(nb,MAX_LENGTH-nt-special,OVERLAP),'Window plan mismatch.')
            for w in ws:
                ids=w['input_ids']
                require(0<len(ids)<=MAX_LENGTH and len(ids)==nt+w['end']-w['start']+special and all(isinstance(i,int) and 0<=i<vocab_size for i in ids),'Invalid input IDs.')
                tokens+=len(ids)
            windows+=len(ws); plans.append(p)
    require(len(plans)==expected['articles'] and windows==expected['windows'] and tokens==expected['input_tokens'],'Window totals differ from manifest.')
    return plans


def open_job(archive, scratch):
    """Validate complete CPU handoff before GPU training. Unpack only into local Colab disk."""
    archive, scratch=Path(archive),Path(scratch)
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('manifest.json'))
        require(manifest['schema']==HANDOFF_SCHEMA and manifest['config']==CONFIG and manifest['variants']==list(VARIANTS),'Wrong handoff or configuration.')
        require(manifest['module_sha256']==sha256(__file__),'Local and GPU module versions differ. Copy the new module.')
        require(not manifest['held_out_test_used'] and not manifest['external_labels_used'],'Unexpected data usage.')
        names=z.namelist(); require(len(names)==len(set(names)) and set(names)=={'manifest.json',*manifest['files']},'Unexpected archive contents.')
        check=dict(manifest); job=check.pop('job_id')
        require(hashlib.sha256(json.dumps(check,sort_keys=True).encode()).hexdigest()[:20]==job,'Invalid manifest ID.')
        root=scratch/job; root.mkdir(parents=True,exist_ok=True)
        for name in names:
            dest=root/name
            require(dest.resolve().is_relative_to(root.resolve()),'Unsafe archive path.')
            data=z.read(name)
            if name!='manifest.json': require(hashlib.sha256(data).hexdigest()==manifest['files'][name],f'File hash mismatch: {name}')
            dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(data)
    return root,manifest


def microgroups(articles, max_articles, max_windows):
    """Keep complete article groups; unusually long articles run alone, never truncated."""
    group=[]; n=0
    for a in articles:
        k=len(a['windows'])
        if group and (len(group)>=max_articles or n+k>max_windows):
            yield group; group=[]; n=0
        group.append(a); n+=k
    if group: yield group


def objectives(margins, counts, labels, variant):
    """Both objectives average equally across articles; binary CE via stable softplus."""
    import torch
    import torch.nn.functional as F
    require(variant in VARIANTS,'Unknown training variant.')
    article_scores=[]; losses=[]
    for s,y in zip(torch.split(margins,counts),labels):
        mean=s.mean(); article_scores.append(mean)
        sign=2*y-1
        loss=F.softplus(-sign*s).mean() if variant==VARIANTS[0] else F.softplus(-sign*mean)
        losses.append(loss)
    scores=torch.stack(article_scores)
    return torch.stack(losses),scores


def forward_windows(model, collator, group, device, width):
    import torch
    features=[{'input_ids':w['input_ids'],'attention_mask':[1]*len(w['input_ids'])} for a in group for w in a['windows']]
    output=[]
    for start in range(0,len(features),width):
        batch={k:v.to(device) for k,v in collator(features[start:start+width]).items()}
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            logits=model(**batch).logits.float()
        output.append(logits[:,1]-logits[:,0])
    return torch.cat(output)


def validate(model, collator, plans, device, detail=False):
    import torch
    model.eval(); rows=[]; chunks=[]
    # Batch windows across complete article groups; no weight updates.
    with torch.inference_mode():
        for group in tqdm(microgroups(plans,32,CONFIG['forward_window_batch_size']),desc='Article-level validation',total=None,leave=False):
            values=forward_windows(model,collator,group,device,CONFIG['forward_window_batch_size']).cpu().numpy().astype(np.float64)
            pos=0
            for a in group:
                k=len(a['windows']); s=values[pos:pos+k]; pos+=k
                score=float(s.mean()); y=a['label']
                rows.append(dict(row_id=a['row_id'],label=y,transformer_score=score,prediction=int(score>0),
                                 article_loss=float(np.logaddexp(0,-(2*y-1)*score)),windows=k,
                                 title_tokens=a['title_tokens'],body_tokens=a['body_tokens'],
                                 total_tokens=len(a['windows'][0]['input_ids'])+a['body_tokens']-(a['windows'][0]['end']-a['windows'][0]['start'])))
                if detail:
                    for i,(w,v) in enumerate(zip(a['windows'],s),1):
                        chunks.append(dict(row_id=a['row_id'],window=i,body_start=w['start'],body_end=w['end'],window_score=float(v),input_tokens=len(w['input_ids'])))
    frame=pd.DataFrame(rows)
    metrics=_metrics(frame.label,frame.transformer_score)
    return metrics,frame,pd.DataFrame(chunks)


def train_epoch(model,collator,train,optimizer,scaler,device,variant,epoch,cfg):
    import torch
    model.train(); gen=torch.Generator().manual_seed(cfg['seed']+epoch)
    order=torch.randperm(len(train),generator=gen).tolist()
    n=correct=0; objective_sum=article_sum=0.; skipped=0
    size=cfg['effective_article_batch_size']
    for start in tqdm(range(0,len(order),size),desc=f'{variant} | Epoch {epoch}'):
        batch=[train[i] for i in order[start:start+size]]
        optimizer.zero_grad(set_to_none=True)
        # Accumulate sums divided by the actual number of articles in the optimizer batch.
        for group in microgroups(batch,cfg['microbatch_articles'],cfg['forward_window_batch_size']):
            margins=forward_windows(model,collator,group,device,cfg['forward_window_batch_size'])
            labels=torch.tensor([a['label'] for a in group],device=device,dtype=torch.float32)
            losses,scores=objectives(margins,[len(a['windows']) for a in group],labels,variant)
            loss=losses.sum()/len(batch)
            require(bool(torch.isfinite(loss)), 'Non-finite training loss.')
            scaler.scale(loss).backward()
            with torch.no_grad():
                s=scores.detach().cpu().numpy().astype(np.float64); y=labels.cpu().numpy()
                article_sum+=float(np.logaddexp(0,-(2*y-1)*s).sum())
                objective_sum+=float(losses.detach().double().sum().item())
                correct+=int(((s>0)==y).sum()); n+=len(group)
            del margins,labels,losses,scores,loss
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
        previous_scale=scaler.get_scale(); scaler.step(optimizer); scaler.update()
        skipped+=int(scaler.get_scale()<previous_scale)
    require(n==len(train),'Missing training articles.')
    return dict(train_loss=objective_sum/n,train_article_loss=article_sum/n,train_accuracy=correct/n,amp_skipped_steps=skipped)


def train_variant(root, manifest, tokenizer, train, dev, dev_frame, variant):
    import gc
    import random
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding
    cfg=manifest['config']; out=root/variant; out.mkdir(exist_ok=True)
    setup=dict(job_id=manifest['job_id'],variant=variant,config=cfg,revision=manifest['revision'],
               torch=str(torch.__version__),transformers=transformers.__version__,cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(0))
    if (out/'setup.json').exists():
        require(read_json(out/'setup.json')==setup,'Resume environment/configuration differs; keep old results and use a separate run if necessary.')
    else: write_json(out/'setup.json',setup)
    if (out/'done.json').is_file():
        require((out/'best_model'/'config.json').is_file() and (out/'dev_predictions.csv').is_file() and (out/'history.csv').is_file(),'Incomplete completed run.')
        print(variant,'already complete'); return read_json(out/'done.json')
    # Reset before BOTH model initializations. Never read a Model I trained checkpoint.
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    device=torch.device('cuda')
    model=AutoModelForSequenceClassification.from_pretrained(cfg['model'],revision=manifest['revision'],num_labels=2).to(device)
    if cfg['gradient_checkpointing']:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    collator=DataCollatorWithPadding(tokenizer)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=cfg['lr_factor'],patience=cfg['lr_patience'],threshold=cfg['lr_threshold'],threshold_mode='abs',min_lr=cfg['min_lr'])
    scaler=torch.amp.GradScaler('cuda')
    history=[]; best_loss=float('inf'); best_epoch=0; wait=0; start=1
    checkpoints=sorted(out.glob('epoch_*.pt'))
    if checkpoints:
        ck=torch.load(checkpoints[-1],map_location='cpu',weights_only=False)
        require(ck['job_id']==manifest['job_id'] and ck['variant']==variant,'Checkpoint identity mismatch.')
        model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler'])
        history=ck['history']; best_loss=ck['best_loss']; best_epoch=ck['best_epoch']; wait=ck['wait']; start=ck['epoch']+1
        torch.set_rng_state(ck['rng_cpu']); torch.cuda.set_rng_state_all(ck['rng_cuda']); random.setstate(ck['rng_python']); np.random.set_state(ck['rng_numpy']); del ck
        require((out/f'epoch_{best_epoch:03d}.pt').is_file(),'Missing best checkpoint.')
        print(variant,'resuming at epoch',start)
    for epoch in range(start,cfg['epochs']+1):
        if wait>=cfg['patience']: break
        t=time.perf_counter(); lr=optimizer.param_groups[0]['lr']
        stats=train_epoch(model,collator,train,optimizer,scaler,device,variant,epoch,cfg)
        metrics,_,_=validate(model,collator,dev,device)
        loss=float(metrics['validation_loss']); require(math.isfinite(loss),'Non-finite validation loss.')
        if loss<best_loss: best_loss=loss; best_epoch=epoch; wait=0
        else: wait+=1
        scheduler.step(loss)
        history.append(dict(epoch=epoch,**stats,validation_loss=loss,validation_accuracy=float(metrics['accuracy']),validation_macro_f1=float(metrics['macro_f1']),learning_rate=lr,next_learning_rate=optimizer.param_groups[0]['lr'],patience_counter=wait,best_epoch=best_epoch,seconds=time.perf_counter()-t))
        # Atomic checkpoint commit; preserve actual minimum and last completed epoch.
        ck=dict(job_id=manifest['job_id'],variant=variant,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),history=history,best_loss=best_loss,best_epoch=best_epoch,wait=wait,rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state())
        p=out/f'epoch_{epoch:03d}.pt'; tmp=p.with_suffix('.tmp'); torch.save(ck,tmp); tmp.replace(p); del ck
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        keep={p.name,f'epoch_{best_epoch:03d}.pt'}
        for old in out.glob('epoch_*.pt'):
            if old.name not in keep: old.unlink()
        print(history[-1],flush=True)
        if wait>=cfg['patience']: print('Early stopping:',variant,'epoch',epoch); break
    require(best_epoch>0,'No completed epoch.')
    ck=torch.load(out/f'epoch_{best_epoch:03d}.pt',map_location='cpu',weights_only=False); model.load_state_dict(ck['model']); del ck
    model.eval(); model.save_pretrained(out/'best_model'); tokenizer.save_pretrained(out/'best_model')
    metrics,predictions,chunks=validate(model,collator,dev,device,detail=True)
    merged=dev_frame.merge(predictions,on=['row_id','label'],validate='one_to_one')
    require(len(merged)==len(dev),'Missing validation predictions.')
    s=merged.transformer_score.to_numpy(dtype=np.float64); y=merged.label.to_numpy(dtype=int); pred=merged.prediction.to_numpy()
    merged['probability_real']=np.exp(-np.logaddexp(0,-s)); merged['confidence']=np.exp(-np.logaddexp(0,-np.abs(s)))
    merged['outcome']=np.select([(y==0)&(pred==0),(y==0)&(pred==1),(y==1)&(pred==0)],['TN','FP','FN'],default='TP')
    merged.to_csv(out/'dev_predictions.csv',index=False); chunks.to_csv(out/'window_scores.csv',index=False)
    for outcome in ('TN','FP','FN','TP'): merged.loc[merged.outcome==outcome].to_csv(out/f'dev_{outcome}.csv',index=False)
    groups=[]
    for name,subset in merged.groupby(np.where(merged.total_tokens<=MAX_LENGTH,'Within 256 tokens','Above 256 tokens')):
        groups.append(dict(length_group=name,articles=len(subset),**_metrics(subset.label,subset.transformer_score)))
    pd.DataFrame(groups).to_csv(out/'length_metrics.csv',index=False)
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    result=dict(variant=variant,best_epoch=best_epoch,best_validation_loss=best_loss,epochs_completed=len(history),stop_reason='patience' if wait>=cfg['patience'] else 'max_epochs',**{k:float(v) if k not in ('TN','FP','FN','TP') else int(v) for k,v in metrics.items()})
    write_json(out/'done.json',result)
    del model,optimizer,scaler,scheduler; gc.collect(); torch.cuda.empty_cache()
    print('Saved:',out,flush=True)
    return result


def run_independent_training(archive, drive_root):
    """Train both variants sequentially and persist each epoch on Drive."""
    import torch
    from transformers import AutoTokenizer
    require(torch.cuda.is_available(),'Enable a Colab GPU runtime.')
    root,manifest=open_job(archive,Path('/content/model_II_inputs'))
    drive_root=Path(drive_root)
    # Verify original pretrained revision, not the fine-tuned P2 weights.
    require(read_json(drive_root/'runs'/manifest['original_job_id']/'revision.json')['revision']==manifest['revision'],'Pretrained revision mismatch.')
    tokenizer=AutoTokenizer.from_pretrained(root/'tokenizer',use_fast=True,local_files_only=True)
    vocab=len(tokenizer); pair=tokenizer.num_special_tokens_to_add(pair=True); single=tokenizer.num_special_tokens_to_add(pair=False)
    train,dev=[read_plans(root/f'{role}_windows.jsonl',manifest['roles'][role],vocab,pair,single) for role in ('train','dev')]
    require(set(a['row_id'] for a in train).isdisjoint(a['row_id'] for a in dev),'Train/dev overlap.')
    dev_frame=read_prepared(root/'dev.csv')
    require(frame_digest(dev_frame)==manifest['roles']['dev']['frame_digest'],'Dev text identity mismatch.')
    require([(a['row_id'],a['label']) for a in dev]==list(dev_frame[['row_id','label']].itertuples(index=False,name=None)),'Dev plan order mismatch.')
    out=drive_root/'runs_model_II'/manifest['job_id']; out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists(): require(read_json(out/'manifest.json')==manifest,'Existing job manifest mismatch.')
    else: write_json(out/'manifest.json',manifest)
    print('GPU:',torch.cuda.get_device_name(0),'| Job:',manifest['job_id'],'| Revision:',manifest['revision'])
    print('Train:',len(train),'articles;',manifest['roles']['train']['windows'],'windows')
    print('Validation:',len(dev),'articles;',manifest['roles']['dev']['windows'],'windows')
    results=[]
    for variant in VARIANTS:
        results.append(train_variant(out,manifest,tokenizer,train,dev,dev_frame,variant))
    ranking=pd.DataFrame(results).sort_values(['best_validation_loss','variant']).reset_index(drop=True)
    ranking.to_csv(out/'model_II_comparison.csv',index=False)
    # Concrete comparison with all article IDs preserved.
    a,b=[pd.read_csv(out/v/'dev_predictions.csv',keep_default_na=False) for v in VARIANTS]
    cols=['row_id','label','prediction','transformer_score','confidence','outcome','article_loss']
    cross=a[cols].merge(b[cols],on=['row_id','label'],suffixes=('_A','_B'),validate='one_to_one')
    cross=cross.merge(dev_frame,on=['row_id','label'],validate='one_to_one')
    cross['prediction_changed']=cross.prediction_A!=cross.prediction_B
    cross.to_csv(out/'cross_model_predictions.csv',index=False)
    cross.loc[cross.prediction_changed].to_csv(out/'changed_predictions.csv',index=False)
    # Small result archive for local analysis; full weights/checkpoints stay on Drive.
    archive=out/'model_II_results.zip'; tmp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix in ('.csv','.json') and 'best_model' not in p.parts:
                z.write(p,p.relative_to(out).as_posix())
    with zipfile.ZipFile(tmp) as z: require(z.testzip() is None,'Corrupt result archive.')
    tmp.replace(archive)
    print('Model II results:',archive)
    return ranking,out,archive
