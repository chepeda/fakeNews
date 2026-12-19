"""GPU-only T0 training and inference; runs on a Colab GPU.
Epoch checkpoints and model artifacts remain on Drive. No test labels are loaded.
"""
from pathlib import Path
import hashlib, json, zipfile, random, gc
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from huggingface_hub import model_info
from tqdm.auto import tqdm
from sklearn.metrics import f1_score


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write_json(path,obj):
    path=Path(path); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); tmp.replace(path)

def safe_extract(archive,root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (root/name).resolve().is_relative_to(root.resolve()): raise ValueError('Unsafe archive')
        z.extractall(root)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

class NewsDataset(Dataset):
    def __init__(self,frame,tokenizer,max_length,labels=False):
        self.ids=frame.row_id.to_numpy(); self.titles=frame.title_raw.tolist(); self.texts=frame.text_raw.tolist(); self.tok=tokenizer; self.length=max_length
        self.labels=frame.label.to_numpy(dtype=int) if labels else None
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        item=self.tok(self.titles[i],self.texts[i],truncation='longest_first',max_length=self.length)
        if self.labels is not None: item['labels']=int(self.labels[i])
        return item

def load_frame(path): return pd.read_csv(path,keep_default_na=False,dtype={'row_id':int,'title_raw':str,'text_raw':str})

@torch.inference_mode()
def scores(model,ds,collator,batch_size,device):
    model.eval(); result=[]
    for batch in DataLoader(ds,batch_size=batch_size,shuffle=False,collate_fn=collator):
        batch={k:v.to(device) for k,v in batch.items() if k!='labels'}
        with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=True):
            logits=model(**batch).logits.float()
        result.append((logits[:,1]-logits[:,0]).cpu().numpy())
    return np.concatenate(result)

def score_frame(model,tokenizer,frame,cfg,device,batch_size):
    ds=NewsDataset(frame,tokenizer,cfg['max_length']); collator=DataCollatorWithPadding(tokenizer)
    return pd.DataFrame({'row_id':ds.ids,'transformer_score':scores(model,ds,collator,batch_size,device)})

def train_mode(root,mode,cfg,revision,batch_size):
    folder=root/mode; out=folder/'training'; out.mkdir(exist_ok=True)
    setup={'config':cfg,'model_revision':revision,'effective_batch_size':batch_size,'torch':str(torch.__version__)}
    # Changes in training settings cannot silently resume an incompatible checkpoint.
    if (out/'setup.json').exists():
        old=read_json(out/'setup.json'); assert old==setup, 'Training configuration changed. Use a fresh job/work directory.'
    else: write_json(out/'setup.json',setup)
    if (out/'done.json').exists() and (out/'dev_scores.csv').exists() and (out/'best_model'/'config.json').exists():
        print(mode,'already complete'); return
    device=torch.device('cuda'); seed_all(cfg['seed'])
    tokenizer=AutoTokenizer.from_pretrained(cfg['model'],revision=revision,use_fast=True)
    train=load_frame(folder/'train.csv'); dev=load_frame(folder/'dev.csv')
    train_ds=NewsDataset(train,tokenizer,cfg['max_length'],True); dev_ds=NewsDataset(dev,tokenizer,cfg['max_length'])
    collator=DataCollatorWithPadding(tokenizer)
    model=AutoModelForSequenceClassification.from_pretrained(cfg['model'],revision=revision,num_labels=2).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=cfg['lr_factor'], patience=cfg['lr_patience'], threshold=cfg.get('lr_threshold', 1e-4), threshold_mode='abs', min_lr=cfg['min_lr'])
    scaler=torch.amp.GradScaler('cuda',enabled=True)
    start_epoch=1; history=[]; best_loss=float("inf"); best_epoch=0; wait=0
    checkpoints=sorted(out.glob('epoch_*.pt'))
    if checkpoints:
        ck=torch.load(checkpoints[-1],map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler']); history=ck['history']; best_loss=ck['best_loss']; best_epoch=ck['best_epoch']; wait=ck['wait']; start_epoch=ck['epoch']+1
        torch.set_rng_state(ck['rng_cpu']); torch.cuda.set_rng_state_all(ck['rng_cuda']); random.setstate(ck['rng_python']); np.random.set_state(ck['rng_numpy']); del ck
        print(mode,'resuming at epoch',start_epoch)
    for epoch in range(start_epoch,cfg['epochs']+1):
        if wait>=cfg['patience']: break
        model.train(); total_loss=0.; total=0; correct=0; optimizer.zero_grad(set_to_none=True)
        current_lr=optimizer.param_groups[0]['lr']
        generator=torch.Generator().manual_seed(cfg['seed']+epoch)
        loader=DataLoader(train_ds,batch_size=batch_size,shuffle=True,collate_fn=collator,generator=generator)
        for batch in tqdm(loader,desc=f'{mode} epoch {epoch}'):
            batch={k:v.to(device) for k,v in batch.items()}; n=len(batch['labels'])
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                result=model(**batch); loss=result.loss
            if not torch.isfinite(loss): raise FloatingPointError('Non-finite training loss')
            correct+=int((result.logits.detach().argmax(dim=1)==batch['labels']).sum().item())
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad(set_to_none=True); total_loss+=loss.item()*n; total+=n
        pred=scores(model,dev_ds,collator,batch_size,device); y=dev.label.to_numpy(dtype=int)
        pred=pred.astype(np.float64); acc=float(np.mean((pred>0)==y)); val_loss=float(np.mean(np.logaddexp(0,np.where(y==1,-pred,pred))))
        if not np.isfinite(val_loss): raise FloatingPointError('Non-finite validation loss')
        improved=val_loss<best_loss-cfg['min_delta']
        if improved: best_loss=val_loss; best_epoch=epoch; wait=0
        else: wait+=1
        scheduler.step(val_loss)
        history.append(dict(epoch=epoch,train_loss=total_loss/total,train_accuracy=correct/total,validation_loss=val_loss,validation_accuracy=acc,validation_macro_f1=float(f1_score(y,pred>0,average='macro')),learning_rate=current_lr,next_learning_rate=optimizer.param_groups[0]['lr'],patience_counter=wait,best_epoch=best_epoch))
        print(history[-1])
        ck={'epoch':epoch,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'history':history,'best_loss':best_loss,'best_epoch':best_epoch,'wait':wait,'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_python':random.getstate(),'rng_numpy':np.random.get_state()}
        p=out/f'epoch_{epoch:03d}.pt'; tmp=p.with_suffix('.tmp'); torch.save(ck,tmp); tmp.replace(p); del ck
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        # Preserve the absolute observed minimum independently of min_delta.
        # Early stopping and its original selected checkpoint remain unchanged.
        observed_best_epoch = min(history, key=lambda row: (row['validation_loss'], row['epoch']))['epoch']
        keep={p.name,f'epoch_{best_epoch:03d}.pt',f'epoch_{observed_best_epoch:03d}.pt'}
        for old in out.glob('epoch_*.pt'):
            if old.name not in keep: old.unlink()
        if wait>=cfg['patience']:
            print('Early stopping:',mode,'epoch',epoch); break
    assert best_epoch>0
    ck=torch.load(out/f'epoch_{best_epoch:03d}.pt',map_location='cpu',weights_only=False); model.load_state_dict(ck['model']); del ck
    model.save_pretrained(out/'best_model'); tokenizer.save_pretrained(out/'best_model')
    for role in ('dev',):
        frame=load_frame(folder/f'{role}.csv'); score_frame(model,tokenizer,frame,cfg,device,batch_size).to_csv(out/f'{role}_scores.csv',index=False)
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    write_json(out/'done.json',{'best_epoch':best_epoch,'best_validation_loss':best_loss,'best_dev_accuracy':history[best_epoch-1]['validation_accuracy'],'epochs_completed':len(history),'stop_reason':'patience' if wait>=cfg['patience'] else 'max_epochs','revision':revision})
    del model,optimizer,scaler,scheduler; gc.collect(); torch.cuda.empty_cache()

def run_training(job_zip,drive_work,batch_size=None,modes=None):
    assert torch.cuda.is_available(), 'Enable a Colab GPU runtime.'
    job_zip=Path(job_zip); drive_work=Path(drive_work)
    with zipfile.ZipFile(job_zip) as z: manifest=json.loads(z.read('manifest.json'))
    root=drive_work/manifest['job_id']; safe_extract(job_zip,root)
    cfg=manifest['config']; batch_size=batch_size or cfg['batch_size']
    revision_path=root/'revision.json'
    if 'parent_job_id' in manifest:
        parent_revision=drive_work/manifest['parent_job_id']/'revision.json'
        assert parent_revision.is_file(), 'Keep the original Drive run in WORK; its model revision is required.'
        revision=read_json(parent_revision)['revision']
        if revision_path.exists(): assert read_json(revision_path)['revision']==revision, 'Model revision mismatch'
        else: write_json(revision_path,{'revision':revision})
    elif revision_path.exists(): revision=read_json(revision_path)['revision']
    else:
        revision=model_info(cfg['model']).sha; write_json(revision_path,{'revision':revision})
    print('GPU:',torch.cuda.get_device_name(0),'Job:',root,'Revision:',revision)
    for mode in (modes or manifest['modes']):
        assert mode in manifest['modes']; train_mode(root,mode,cfg,revision,batch_size)
    completed=[m for m in manifest['modes'] if (root/m/'training'/'done.json').exists()]
    print('Completed modes:',completed)
    if len(completed)!=len(manifest['modes']): return root,None
    output=root/'gpu_results.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('result_manifest.json',json.dumps({'job_id':manifest['job_id'],'kind':'validation','revision':revision,'modes':completed}))
        for mode in completed:
            for name in ('history.csv','done.json','setup.json','dev_scores.csv'):
                z.write(root/mode/'training'/name,f'{mode}/{name}')
    print('Download or sync:',output); return root,output

def run_final(final_zip,drive_work):
    assert torch.cuda.is_available(), 'Enable a Colab GPU runtime.'
    final_zip=Path(final_zip)
    with zipfile.ZipFile(final_zip) as z: selection=json.loads(z.read('selection.json'))
    root=Path(drive_work)/selection['job_id']; manifest=read_json(root/'manifest.json'); cfg=manifest['config']; mode=selection['mode']
    assert mode in manifest['modes']; assert selection['model']=='ensemble'
    request_hash=sha(final_zip); dest=root/'final'/request_hash[:16]; safe_extract(final_zip,dest)
    model_dir=root/mode/'training'/'best_model'; tokenizer=AutoTokenizer.from_pretrained(model_dir,use_fast=True); model=AutoModelForSequenceClassification.from_pretrained(model_dir).to('cuda')
    batch_size=read_json(root/mode/'training'/'setup.json')['effective_batch_size']
    output=dest/'gpu_final_results.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('result_manifest.json',json.dumps({'job_id':selection['job_id'],'kind':'final','mode':mode,'request_hash':request_hash}))
        for role in ('test','external'):
            frame=load_frame(dest/f'{role}.csv'); out=score_frame(model,tokenizer,frame,cfg,torch.device('cuda'),batch_size); z.writestr(f'{role}_scores.csv',out.to_csv(index=False))
    print('Download or sync:',output); return output
