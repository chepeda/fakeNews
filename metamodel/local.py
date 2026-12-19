"""CPU-side pipeline: preprocessing, SVM, blending, evaluation and submission."""
from pathlib import Path
import csv, hashlib, json, zipfile, io
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from .split import read_original, get_stratified_parts
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, precision_score, recall_score, log_loss
from .source import MODES, prepare, MEDIA_RE, URL_RE

SEED = 42
CONFIG = dict(model='distilroberta-base', max_length=256, batch_size=32, epochs=10, lr=2e-5, seed=SEED, weight_decay=.01, patience=3, min_delta=1e-4, lr_patience=1, lr_factor=.5, min_lr=1e-7, gradient_clip=1.0)
HERE=Path(__file__).resolve().parent

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2),encoding='utf-8')

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def read_prepared(path):
    return pd.read_csv(path,keep_default_na=False,dtype={'row_id':int,'title_raw':str,'text_raw':str,'content':str})

def build_job(parts, run_id):
    """Use Stratified split. Only train and internal validation enter this job."""
    train=parts['train'].reset_index(drop=True).copy(); val=parts['val'].reset_index(drop=True).copy()
    for role, frame in [('train', train), ('val', val)]:
        required = {'row_id', 'label', 'title', 'text'}
        if not required.issubset(frame.columns):
            raise ValueError(f'{role}: missing columns {required - set(frame.columns)}')
        if not frame.row_id.is_unique or frame.row_id.isna().any():
            raise ValueError(f'{role}: row IDs must be unique and non-null')
        if set(frame.label) != {0, 1}:
            raise ValueError(f'{role}: expected both numeric labels 0 and 1')
    if not set(train.row_id).isdisjoint(val.row_id):
        raise ValueError('The existing train and validation memberships overlap')
    test_ids = list(map(int, parts['test_ids']))
    assert len(test_ids) == len(set(test_ids)) and set(test_ids).isdisjoint(set(train.row_id) | set(val.row_id))
    roles={'train':train,'dev':val}
    # Fingerprint source code, actual data and split roles to isolate experiments.
    data_hash=digest(Path('dataset/data.csv'))
    h=hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode())
    h.update(data_hash.encode()); h.update(str(run_id).encode()); h.update(json.dumps(test_ids).encode())
    for name in ('source.py','local.py','gpu.py','split.py'): h.update((HERE/name).read_bytes())
    for role, frame in roles.items():
        h.update(role.encode()); h.update(frame[['row_id','label','title','text']].to_csv(index=False).encode())
    job_id=h.hexdigest()[:20]
    root=Path('metamodel_runs')/str(run_id)/job_id
    root.mkdir(parents=True,exist_ok=True)
    manifest={'job_id':job_id,'run_id':str(run_id),'config':CONFIG,'modes':list(MODES),'roles':{k:len(v) for k,v in roles.items()}, 'source_data_sha256':data_hash, 'split_strategy':'stratified_72_8_20_v1', 'held_out_test_count':len(test_ids)}
    write_json(root/'manifest.json',manifest)
    ids=pd.concat([d[['row_id','label']].assign(role=k) for k,d in roles.items()],ignore_index=True)
    ids.to_csv(root/'split_roles.csv',index=False)
    pd.DataFrame({'row_id':test_ids}).to_csv(root/'held_out_test_ids.csv',index=False)
    stats=[]; examples=[]
    for mode in MODES:
        folder=root/mode; folder.mkdir(exist_ok=True)
        for role, frame in roles.items():
            d=prepare(frame,mode); d['original_title']=frame['title'].values; d['original_text']=frame['text'].values; d.to_csv(folder/f'{role}.csv',index=False)
            if role=='train':
                for field in ('title_raw','text_raw'):
                    s=d[field]; lengths=s.str.split().str.len()
                    stats.append(dict(mode=mode,field=field,documents=len(s),empty_documents=int(s.eq('').sum()),mean_words=lengths.mean(),media_mentions=int(s.map(lambda t:len(MEDIA_RE.findall(t))).sum()),source_placeholders=int(s.str.count(r'\[SOURCE\]').sum()),urls=int(s.map(lambda t:len(URL_RE.findall(t))).sum())))
                example_idx=train.index[train['text'].fillna('').str.contains(MEDIA_RE,na=False)][:3]
                examples.append(d.loc[example_idx].assign(mode=mode))
    pd.DataFrame(stats).to_csv(root/'preprocessing_statistics.csv',index=False)
    pd.concat(examples).to_csv(root/'preprocessing_examples.csv',index=False)
    with zipfile.ZipFile(root/'gpu_job.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(root/'manifest.json','manifest.json'); z.write(HERE/'gpu.py','gpu.py')
        for mode in MODES:
            for role in roles:
                d=read_prepared(root/mode/f'{role}.csv')
                cols=['row_id','title_raw','text_raw']+(['label'] if role in ('train','dev') else [])
                z.writestr(f'{mode}/{role}.csv',d[cols].to_csv(index=False))
    print('Job:',root.resolve()); print(ids.groupby(['role','label']).size()); print('Upload:',(root/'gpu_job.zip').resolve())
    return root


def build_retraining_job(previous_root):
    """Create a P1/P2-only min-delta experiment from the existing baseline job.

    Reuse the prepared inputs and fitted SVMs byte-for-byte; never alter the source job.
    """
    import shutil
    previous_root = Path(previous_root).resolve()
    previous = read_json(previous_root / 'manifest.json')
    modes = ['p1_anonymization', 'p2_extended_cleaning']
    assert set(modes).issubset(previous['modes']), 'Original job must contain P1 and P2'
    assert previous['config']['min_delta'] == 1e-4, 'Select the original min_delta=1e-4 job'
    assert previous['roles'].keys() == {'train', 'dev'}, 'Use the corrected validation job'
    assert digest(Path('dataset/data.csv')) == previous['source_data_sha256'], 'Original dataset changed'
    cfg = dict(previous['config'])
    cfg['lr_threshold'] = cfg.get('lr_threshold', cfg['min_delta'])
    cfg['min_delta'] = 1e-6
    files = ['split_roles.csv', 'held_out_test_ids.csv']
    for mode in modes:
        files.extend(f'{mode}/{name}' for name in ('train.csv', 'dev.csv', 'svm.joblib', 'svm_dev.csv'))
    for name in files:
        if not (previous_root / name).is_file():
            raise FileNotFoundError(previous_root / name)
    # Bind the rerun to the original prepared data and fitted SVM artifacts.
    manifest = dict(previous, config=cfg, modes=modes, parent_job_id=previous['job_id'])
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    fingerprint.update((HERE / 'gpu.py').read_bytes())
    for name in files:
        fingerprint.update(name.encode()); fingerprint.update(digest(previous_root / name).encode())
    job_id = fingerprint.hexdigest()[:20]
    manifest['job_id'] = job_id
    root = previous_root.parent / job_id
    assert root != previous_root
    root.mkdir(exist_ok=True)
    for name in files:
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous_root / name, dest)
    for name in ('preprocessing_statistics.csv', 'preprocessing_examples.csv'):
        data = pd.read_csv(previous_root / name, keep_default_na=False)
        data[data['mode'].isin(modes)].to_csv(root / name, index=False)
    write_json(root / 'manifest.json', manifest)
    with zipfile.ZipFile(root / 'gpu_job.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(root / 'manifest.json', 'manifest.json')
        z.write(HERE / 'gpu.py', 'gpu.py')
        for mode in modes:
            for role in ('train', 'dev'):
                d = read_prepared(root / mode / f'{role}.csv')
                z.writestr(f'{mode}/{role}.csv', d[['row_id','title_raw','text_raw','label']].to_csv(index=False))
    print('Original job:', previous_root)
    print('New job:', root)
    print('Modes:', modes, '| min_delta:', cfg['min_delta'], '| LR threshold:', cfg['lr_threshold'])
    print('Upload:', root / 'gpu_job.zip')
    return root

def train_svms(root):
    root=Path(root)
    for mode in read_json(root/'manifest.json')['modes']:
        folder=root/mode; train=read_prepared(folder/'train.csv')
        vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_df=.9,sublinear_tf=True,strip_accents='unicode',stop_words='english')
        X=vectorizer.fit_transform(train.content)
        svm=LinearSVC(C=5,random_state=SEED).fit(X,train.label)
        joblib.dump((vectorizer,svm),folder/'svm.joblib',compress=3)
        for role in ('dev',):
            d=read_prepared(folder/f'{role}.csv')
            pd.DataFrame({'row_id':d.row_id,'svm_score':svm.decision_function(vectorizer.transform(d.content))}).to_csv(folder/f'svm_{role}.csv',index=False)
        print(mode,'SVM trained; vocabulary:',len(vectorizer.vocabulary_))

def ingest_gpu(root, archive, final=False):
    root=Path(root); dest=root/('gpu_final' if final else 'gpu_scores'); dest.mkdir(exist_ok=True)
    expected=read_json(root/'manifest.json')['job_id']
    with zipfile.ZipFile(archive) as z:
        info=json.loads(z.read('result_manifest.json'))
        assert info['job_id']==expected, 'Wrong GPU job ID'
        assert info['kind']==('final' if final else 'validation'), 'Wrong archive type'
        if final: assert info['mode']==read_json(root/'selection.json')['mode']
        if final: assert info['request_hash']==digest(root/'final_gpu_job.zip'), 'Wrong final request'
        for name in z.namelist():
            target=(dest/name).resolve()
            if not target.is_relative_to(dest.resolve()): raise ValueError('Unsafe archive')
        z.extractall(dest)
    return dest

def join_scores(d, s, t):
    for x,col in ((s,'svm_score'),(t,'transformer_score')):
        assert x.row_id.is_unique and set(x.row_id)==set(d.row_id), f'Row IDs mismatch: {col}'
        assert np.isfinite(x[col]).all(), f'Invalid scores: {col}'
    return d.merge(s,on='row_id',validate='one_to_one').merge(t,on='row_id',validate='one_to_one')

def evaluate(d,pred,folder,prob=None):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    y=d.label.to_numpy(dtype=int); pred=np.asarray(pred,dtype=int)
    m=dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro'),precision_real=precision_score(y,pred,zero_division=0),recall_real=recall_score(y,pred,zero_division=0),n=len(y))
    if prob is not None: m['log_loss']=log_loss(y,prob,labels=[0,1])
    write_json(folder/'metrics.json',m)
    pd.DataFrame(classification_report(y,pred,labels=[0,1],target_names=['Fake (0)','Real (1)'],output_dict=True,zero_division=0)).T.to_csv(folder/'classification_report.csv')
    cm=confusion_matrix(y,pred,labels=[0,1]); pd.DataFrame(cm,index=['Actual Fake','Actual Real'],columns=['Predicted Fake','Predicted Real']).to_csv(folder/'confusion_matrix.csv')
    cases=d.copy(); cases['prediction']=pred
    cases['outcome']=np.select([(y==0)&(pred==0),(y==0)&(pred==1),(y==1)&(pred==0),(y==1)&(pred==1)],['TN','FP','FN','TP'],default='')
    if prob is not None: cases['p_real']=prob
    cases.to_csv(folder/'cases.csv',index=False)
    for tag in ('TN','FP','FN','TP'): cases[cases.outcome==tag].to_csv(folder/f'{tag}.csv',index=False)
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay(cm,display_labels=['Fake (0)','Real (1)']).plot(ax=ax,colorbar=False); fig.tight_layout(); fig.savefig(folder/'confusion_matrix.png',dpi=180); plt.close(fig)
    return m

def blend_and_compare(root):
    root=Path(root); results=[]
    manifest=read_json(root/'manifest.json'); expected=manifest['config']; modes=manifest['modes']
    setups=[read_json(root/'gpu_scores'/mode/'setup.json') for mode in modes]
    if any(s['config'] != expected for s in setups) or any(s != setups[0] for s in setups[1:]):
        raise ValueError('GPU results use inconsistent training configurations or model revisions')
    for mode in modes:
        folder=root/mode
        def load(role):
            return join_scores(read_prepared(folder/f'{role}.csv'),pd.read_csv(folder/f'svm_{role}.csv'),pd.read_csv(root/'gpu_scores'/mode/f'{role}_scores.csv'))
        v=load('dev'); cols=['svm_score','transformer_score']
        blender=LogisticRegression().fit(v[cols],v.label)
        joblib.dump(blender,folder/'blender.joblib')
        for model,pred,prob in [('svm',(v.svm_score>0).astype(int),None),('transformer',(v.transformer_score>0).astype(int),1/(1+np.exp(-np.clip(v.transformer_score,-80,80)))),('ensemble',blender.predict(v[cols]),blender.predict_proba(v[cols])[:,1])]:
            results.append(dict(mode=mode,model=model,evaluation_scope=('dev_blender_fit' if model=='ensemble' else 'dev'),**evaluate(v,pred,folder/'dev_evaluation'/model,prob)))
    print('Development results only. Ensemble scores are in-sample for the blender; not independent validation.')
    rank=pd.DataFrame(results).sort_values(['macro_f1','accuracy'],ascending=False)
    rank.to_csv(root/'model_comparison.csv',index=False)
    import matplotlib.pyplot as plt
    ax=rank.assign(experiment=rank['mode']+' / '+rank['model']).set_index('experiment')[['accuracy','macro_f1']].plot.barh(figsize=(10,6)); ax.set_xlabel('Development score (ensemble fitted on dev)'); ax.set_xlim(0,1.12); ax.invert_yaxis()
    for c in ax.containers: ax.bar_label(c,fmt='%.4f',padding=3)
    ax.figure.tight_layout(); ax.figure.savefig(root/'model_comparison.png',dpi=180); plt.close(ax.figure)
    return rank

def lock_and_export_final(root, mode):
    """Call ONLY after all intended model families have been compared and the choice is fixed using development data only."""
    root=Path(root); assert mode in read_json(root/'manifest.json')['modes']
    assert (root/mode/'blender.joblib').exists()
    lock=root/'selection.json'
    if lock.exists(): raise RuntimeError('Selection is already locked; do not reuse test for model selection.')
    assert digest(Path('dataset/data.csv'))==read_json(root/'manifest.json')['source_data_sha256'], 'Original dataset bytes changed'
    ids=pd.read_csv(root/'split_roles.csv'); df=read_original('dataset/data.csv')
    manifest=read_json(root/'manifest.json')
    current_parts, current_run_id=get_stratified_parts(verbose=False)
    assert current_run_id==manifest['run_id'], 'Split changed since training'
    expected_dev=set(current_parts['train'].row_id)|set(current_parts['val'].row_id)
    assert set(ids.row_id)==expected_dev, 'Development memberships changed'
    observed=df.set_index('row_id').loc[ids.row_id,'label'].to_numpy(dtype=int)
    assert np.array_equal(observed,ids.label.to_numpy(dtype=int)), 'Original data changed'
    test_ids=pd.read_csv(root/'held_out_test_ids.csv').row_id.astype(int).tolist()
    assert test_ids==current_parts['test_ids'], 'Held-out test memberships changed'
    assert len(test_ids)==manifest['held_out_test_count'] and set(test_ids).isdisjoint(ids.row_id)
    # Never use the complement of the raw CSV: it contains excluded duplicates/short rows.
    test=df.set_index('row_id',drop=False).loc[test_ids].reset_index(drop=True)
    test['label']=test.label.astype(int)
    for field in ('title','text'): test[field]=test[field].fillna('').astype(str)
    ext=read_original('dataset/validation_data.csv',external=True)
    write_json(lock,{'job_id':read_json(root/'manifest.json')['job_id'],'mode':mode,'model':'ensemble','external_sha256':digest(Path('dataset/validation_data.csv'))})
    folder=root/'final_inputs'; folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(root/'final_gpu_job.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(lock,'selection.json')
        for role,data in [('test',test),('external',ext)]:
            d=prepare(data,mode); d['original_title']=data['title'].values; d['original_text']=data['text'].values; d.to_csv(folder/f'{role}.csv',index=False)
            z.writestr(f'{role}.csv',d[['row_id','title_raw','text_raw']].to_csv(index=False))
    return root/'final_gpu_job.zip'

def finish_final(root, original_external='dataset/validation_data.csv'):
    root=Path(root); selection=read_json(root/'selection.json'); mode=selection['mode']; folder=root/mode
    assert digest(original_external)==selection['external_sha256'], 'External CSV changed since final export'
    vec,svm=joblib.load(folder/'svm.joblib'); blender=joblib.load(folder/'blender.joblib')
    for role in ('test','external'):
        d=read_prepared(root/'final_inputs'/f'{role}.csv')
        s=pd.DataFrame({'row_id':d.row_id,'svm_score':svm.decision_function(vec.transform(d.content))})
        x=join_scores(d,s,pd.read_csv(root/'gpu_final'/f'{role}_scores.csv')); cols=['svm_score','transformer_score']; pred=blender.predict(x[cols]); prob=blender.predict_proba(x[cols])[:,1]
        if role=='test': print('FINAL TEST:',evaluate(x,pred,root/'final_test',prob))
        else:
            order=pd.Series(pred,index=x.row_id).sort_index(); assert list(order.index)==list(range(len(d)))
            output=root/'validation_data_predicted.csv'; replace_csv_labels(original_external,output,order.to_numpy()); print('Submission:',output.resolve()); print(order.value_counts())

def replace_csv_labels(source,destination,predictions):
    """Replace only label field bytes (standard CSV quoting); verify all other cells."""
    source=Path(source); raw=source.read_bytes(); bom=raw.startswith(b'\xef\xbb\xbf'); text=raw.decode('utf-8-sig')
    sep=csv.Sniffer().sniff(text.splitlines()[0],delimiters=',;\t|').delimiter
    lines=io.StringIO(text,newline='').readlines(); reader=csv.reader(lines,delimiter=sep); header=next(reader); label_idx=header.index('label'); end=reader.line_num; chunks=[''.join(lines[:end])]; rows=[]
    def spans(record):
        start=0; i=0; quoted=False; result=[]
        while i<len(record):
            ch=record[i]
            if ch=='"' and (quoted or i==start):
                if quoted and i+1<len(record) and record[i+1]=='"': i+=2; continue
                quoted=not quoted
            elif not quoted and (ch==sep or ch in '\r\n'):
                result.append((start,i))
                if ch!=sep: return result
                start=i+1
            i+=1
        result.append((start,i)); return result
    for row in reader:
        record=''.join(lines[end:reader.line_num]); end=reader.line_num
        if not row: chunks.append(record); continue
        assert len(row)==len(header) and row[label_idx]=='2', 'Unexpected CSV schema or label'
        index=len(rows); assert index<len(predictions); p=str(int(predictions[index])); assert p in ('0','1')
        a,b=spans(record)[label_idx]; old=record[a:b]; assert old in ('2','"2"'), 'Unsupported label field formatting'
        chunks.append(record[:a]+('"'+p+'"' if old.startswith('"') else p)+record[b:]); row[label_idx]=p; rows.append(row)
    assert len(rows)==len(predictions)
    output=''.join(chunks); verified=[r for r in csv.reader(io.StringIO(output,newline=''),delimiter=sep) if r]
    assert verified==[header]+rows, 'Output verification failed'
    Path(destination).write_bytes((b'\xef\xbb\xbf' if bom else b'')+output.encode('utf-8'))
