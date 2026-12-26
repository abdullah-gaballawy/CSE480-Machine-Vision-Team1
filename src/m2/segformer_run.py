"""SegFormer training/evaluation from executed project notebook, adapted for local root paths. Use --train and/or --test explicitly."""
import argparse
import os, json, random, hashlib, time, shutil, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import OxfordIIITPet
from transformers import SegformerForSemanticSegmentation
from tqdm.auto import tqdm
parser=argparse.ArgumentParser(); parser.add_argument('--root',default='.'); parser.add_argument('--data-root',default='data_pets'); parser.add_argument('--train',action='store_true'); parser.add_argument('--test',action='store_true'); args=parser.parse_args()
ROOT=Path(args.root); PET_ROOT=Path(args.data_root); OUT=ROOT/'runs'/'segformer'; OUT.mkdir(parents=True,exist_ok=True)
SEED=42; SIZE=256; BATCH=16; EPOCHS=30; PATIENCE=5
MODEL='nvidia/mit-b0'; LRS=[6e-5, 1e-4]; WD=0.01
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP=DEVICE.type=='cuda'
LABELS=['pet','background','border']
MEAN=[.485,.456,.406]; STD=[.229,.224,.225]
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if AMP: torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
seed_all(SEED)
def save_json(p,d):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(d,indent=2,allow_nan=False)); tmp.replace(p)
def save_pt(p,d):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); torch.save(d,tmp); tmp.replace(p)
print(DEVICE, torch.cuda.get_device_name(0) if AMP else 'CPU')
EXPECTED={'train':'9ba73d64071a1a79641e66dddf014806578b5f1a377c7534f45868c6cf021276','val':'1282f25054dc45e10867de9ef071039d0cd752b97bd6f29fdcc681767c1e320e','test':'50d24f691d7d81fc28de3f23d8516840d108cd2480f5ccaad4166bd6d3ef40d5'}
COUNTS={'train':2944,'val':736,'test':3669}
splits={}
for k in COUNTS:
    p=ROOT/'splits'/f'{k}.csv'
    if not p.exists(): raise FileNotFoundError(f'Restore original MS1 CSV: {p}')
    df=pd.read_csv(p); assert len(df)==COUNTS[k] and df.name.is_unique
    assert set(df.label)==set(range(37))
    h=hashlib.sha256('\n'.join(f'{a},{b}' for a,b in zip(df.name,df.label)).encode()).hexdigest()
    assert h==EXPECTED[k], f'{k}: split fingerprint mismatch'
    splits[k]=df
assert sum(len(set(d.name)) for d in splits.values())==len(set().union(*(set(d.name) for d in splits.values())))
OxfordIIITPet(root=PET_ROOT,split='trainval',target_types='segmentation',download=True)
BASE=PET_ROOT/'oxford-iiit-pet'; ANN=BASE/'annotations'
def official(f):
    return {r.split()[0]:int(r.split()[1])-1 for r in (ANN/f).read_text().splitlines() if r.strip()}
tv=official('trainval.txt'); te=official('test.txt')
assert set(splits['train'].name)|set(splits['val'].name)==set(tv)
assert set(splits['test'].name)==set(te)
for k,d in splits.items():
    ref=te if k=='test' else tv
    for name,label in zip(d.name,d.label):
        assert ref[name]==label
        assert (BASE/'images'/f'{name}.jpg').is_file()
        assert (ANN/'trimaps'/f'{name}.png').is_file()
    print(k,len(d),'PASS')
save_json(OUT/'split_hashes.json',EXPECTED)
class Pets(Dataset):
    def __init__(self,k): self.k=k; self.names=splits[k].name.tolist()
    def __len__(self): return len(self.names)
    def __getitem__(self,i):
        name=self.names[i]
        with Image.open(BASE/'images'/f'{name}.jpg') as im: x=im.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BILINEAR)
        with Image.open(ANN/'trimaps'/f'{name}.png') as im: y=im.resize((SIZE,SIZE),Image.Resampling.NEAREST)
        if self.k=='train' and random.random()<.5:
            x=x.transpose(Image.Transpose.FLIP_LEFT_RIGHT); y=y.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        y=np.array(y,dtype=np.int64); assert set(np.unique(y)) <= {1,2,3}, name
        x=torch.from_numpy(np.array(x,dtype=np.float32)/255).permute(2,0,1)
        x=(x-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None]
        return x,torch.from_numpy(y-1),name
def loader(k,epoch=0):
    return DataLoader(Pets(k),batch_size=BATCH,shuffle=k=='train',num_workers=2,pin_memory=AMP,generator=torch.Generator().manual_seed(SEED+epoch))

def make_model():
    return SegformerForSemanticSegmentation.from_pretrained(MODEL,num_labels=3,id2label=dict(enumerate(LABELS)),label2id={v:i for i,v in enumerate(LABELS)},ignore_mismatched_sizes=True).to(DEVICE)
def logits(net,x):
    return F.interpolate(net(pixel_values=x).logits,size=x.shape[-2:],mode='bilinear',align_corners=False)

def evaluate(net,k,export=False):
    net.eval(); cm=torch.zeros(3,3,dtype=torch.int64); rows=[]; loss_sum=0.; pixels=0; elapsed=0.
    if export: (OUT/'test_masks').mkdir(exist_ok=True)
    with torch.inference_mode():
        for x,y,names in tqdm(loader(k),desc=k):
            x=x.to(DEVICE); y=y.to(DEVICE)
            if AMP: torch.cuda.synchronize()
            t=time.perf_counter(); z=logits(net,x)
            if AMP: torch.cuda.synchronize()
            elapsed+=time.perf_counter()-t
            loss_sum+=F.cross_entropy(z,y,reduction='sum').item(); pixels+=y.numel()
            p=z.argmax(1); cm+=torch.bincount((3*y+p).flatten(),minlength=9).reshape(3,3).cpu()
            if export:
                for name,a,b in zip(names,p.cpu().numpy(),y.cpu().numpy()):
                    inter=int(((a==0)&(b==0)).sum()); union=int(((a==0)|(b==0)).sum())
                    rows.append(dict(name=name,pet_intersection=inter,pet_union=union,pet_iou=inter/union if union else None))
                    Image.fromarray(a.astype(np.uint8)).save(OUT/'test_masks'/f'{name}.png')
    c=cm.numpy(); tp=c.diagonal(); union=c.sum(0)+c.sum(1)-tp; assert (union>0).all()
    iou=tp/union
    result=dict(loss=loss_sum/pixels,miou=float(iou.mean()),pixel_accuracy=float(tp.sum()/c.sum()),iou=dict(zip(LABELS,iou.tolist())),batch_inference_ms_per_image=1000*elapsed/len(splits[k]),confusion=c.tolist())
    if export: pd.DataFrame(rows).to_csv(OUT/'test_pet_iou.csv',index=False)
    return result
RUN_TRAINING=args.train # Set True after checking the preceding cells.
TEAM_SPLITS_CONFIRMED=True # Set True after confirming shared CSVs with team.
def fit(lr):
    folder=OUT/f'lr_{lr:g}'; folder.mkdir(exist_ok=True)
    cfg=dict(model=MODEL,lr=lr,wd=WD,batch=BATCH,epochs=EPOCHS,patience=PATIENCE,seed=SEED,size=SIZE,splits=EXPECTED,labels=LABELS)
    seed_all(SEED); net=make_model(); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=WD); scaler=torch.amp.GradScaler('cuda',enabled=AMP)
    history=[]; best=-1.; stale=0; start=0; total=0.
    last=folder/'last.pt'
    if last.exists():
        s=torch.load(last,map_location='cpu',weights_only=True); assert s['cfg']==cfg
        net.load_state_dict(s['model']); opt.load_state_dict(s['optimizer']); scaler.load_state_dict(s['scaler']); history=s['history']; best=s['best']; stale=s['stale']; start=s['epoch']+1; total=s['total']
    for epoch in range(start,EPOCHS):
        if stale>=PATIENCE: break
        seed_all(SEED+epoch); net.train(); t=time.perf_counter(); loss_sum=0.; count=0
        for x,y,_ in tqdm(loader('train',epoch),desc=f'epoch {epoch+1}'):
            x=x.to(DEVICE); y=y.to(DEVICE); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type,enabled=AMP): loss=F.cross_entropy(logits(net,x),y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); loss_sum+=loss.item()*len(x); count+=len(x)
        if AMP: torch.cuda.synchronize()
        total+=time.perf_counter()-t; v=evaluate(net,'val'); history.append(dict(epoch=epoch+1,train_loss=loss_sum/count,val_loss=v['loss'],val_miou=v['miou'],val_pixel_accuracy=v['pixel_accuracy']))
        if v['miou']>best:
            best=v['miou']; stale=0; save_pt(folder/'best.pt',dict(model=net.state_dict(),cfg=cfg,epoch=epoch+1)); save_json(folder/'best_val.json',v)
        else: stale+=1
        save_pt(last,dict(model=net.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),cfg=cfg,history=history,best=best,stale=stale,epoch=epoch,total=total))
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False); print(history[-1])
    save_json(folder/'summary.json',dict(lr=lr,best_val_miou=best,train_seconds=total,epochs=len(history)))
    del net,opt,scaler
    if AMP: torch.cuda.empty_cache()
if RUN_TRAINING:
    assert TEAM_SPLITS_CONFIRMED and AMP
    assert not (OUT/'final_lock.json').exists(), 'Final selection locked; no further tuning.'
    for lr in LRS: fit(lr)
else: print('Training disabled')
summaries=[]
for lr in LRS:
    folder=OUT/f'lr_{lr:g}'
    if (folder/'summary.json').exists():
        s=json.loads((folder/'summary.json').read_text()); summaries.append(s)
        h=pd.read_csv(folder/'history.csv'); plt.plot(h.epoch,h.val_miou,label=str(lr))
if summaries:
    plt.xlabel('Epoch'); plt.ylabel('VAL mIoU'); plt.legend(); plt.savefig(OUT/'val_curves.png'); plt.show()
    table=pd.DataFrame(summaries); print(table.to_string(index=False)); table.to_csv(OUT/'trials.csv',index=False)
WINNER=max(summaries,key=lambda s:s['best_val_miou']) if len(summaries)==len(LRS) else None
print('Winner:',WINNER)
RUN_FINAL_TEST=args.test
if RUN_FINAL_TEST:
    assert TEAM_SPLITS_CONFIRMED and WINNER is not None
    folder=OUT/f"lr_{WINNER['lr']:g}"; ck=folder/'best.pt'
    digest=hashlib.sha256(ck.read_bytes()).hexdigest(); lock=dict(lr=WINNER['lr'],sha256=digest,splits=EXPECTED)
    lp=OUT/'final_lock.json'
    if lp.exists(): assert json.loads(lp.read_text())==lock
    else: save_json(lp,lock)
    if not (OUT/'test_metrics.json').exists():
        state=torch.load(ck,map_location='cpu',weights_only=True); net=make_model(); net.load_state_dict(state['model'])
        test=evaluate(net,'test',export=True); save_json(OUT/'test_metrics.json',test)
        net.save_pretrained(OUT/'selected_model'); save_json(OUT/'selected_model'/'preprocessing.json',dict(size=SIZE,mean=MEAN,std=STD,labels=LABELS,mask_values=[0,1,2]))
    print(json.loads((OUT/'test_metrics.json').read_text()))
else: print('Final TEST disabled')
