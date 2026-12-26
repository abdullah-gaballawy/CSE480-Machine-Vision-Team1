"""Portable extraction from original images. This is a documented reconstruction;
use the committed caches as authoritative final evidence. No TEST selection."""
from pathlib import Path
import argparse, csv
import numpy as np
def rows(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def handcrafted(img):
    from .colour import extract_colour
    from .descriptors import prepare,to_gray,lbp_descriptor,glcm_descriptor,hog_from_scratch,hog_block_pooled
    g=to_gray(prepare(img))
    return dict(colour=extract_colour(img),lbp=lbp_descriptor(g),glcm=glcm_descriptor(g),
                hog=hog_from_scratch(g),pooled_hog=hog_block_pooled(g))
def vit_extractor():
    import torch
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    from torchvision import transforms
    model=vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
    model.heads=torch.nn.Identity();model.requires_grad_(False);model.eval()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
                           transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    return model.to(device),device,tf
def select_mrmr(train, y, k):
    import pandas as pd
    from mrmr import mrmr_classif
    cols=list(range(train.shape[1]))
    chosen=mrmr_classif(pd.DataFrame(train,columns=cols),pd.Series(y),K=k,
                       relevance='f',redundancy='c',denominator='mean',show_progress=False)
    return np.asarray(chosen,dtype=int)
def main(root,data,out,include_vit,refit_vocab,refit_mrmr):
    from PIL import Image
    from .bovw import sift_descriptors,bovw_histograms,kmeans,sample_train
    from .knn import neighbors
    root=Path(root);data=Path(data);out=Path(out)
    if out.resolve()==(root/'features').resolve():raise ValueError('Do not overwrite final evidence; use a separate output directory.')
    splits={s:rows(root/'splits'/f'{s}.csv') for s in ('train','val','test')}
    y={s:np.array([int(r['label']) for r in rs]) for s,rs in splits.items()}
    def save(f,s,x):
        d=out/f;d.mkdir(parents=True,exist_ok=True);np.save(d/f'X_{s}.npy',x)
    desc={}; all_h={}
    for s,rs in splits.items():
        features={};desc[s]=[]
        for r in rs:
            with Image.open(data/r['image']) as im:img=np.asarray(im.convert('RGB'))
            for f,v in handcrafted(img).items():features.setdefault(f,[]).append(v)
            desc[s].append(sift_descriptors(img))
        arr={f:np.asarray(v,dtype=np.float32) for f,v in features.items()}
        for f,v in arr.items():save(f,s,v)
        all_h[s]=np.concatenate(list(arr.values()),axis=1);save('all_handcrafted',s,all_h[s])
    C=np.load(root/'features/bovw/vocabulary.npy',allow_pickle=False)
    if refit_vocab:
        sample=sample_train(desc['train']); candidates=[]
        for k in (100,200,500):
            c,_,_=kmeans(sample,k)
            tr=bovw_histograms(desc['train'],c);va=bovw_histograms(desc['val'],c)
            acc=(neighbors(tr,y['train'],va,'euclidean',[1])[1]==y['val']).mean()
            candidates.append((acc,c));print('BoVW VAL',k,acc)
        C=max(candidates,key=lambda p:p[0])[1]
    bovw={s:bovw_histograms(desc[s],C) for s in splits}
    for s,x in bovw.items():save('bovw',s,x)
    np.save(out/'bovw/vocabulary.npy',C)
    if not include_vit and refit_mrmr:raise ValueError('--refit-mrmr requires --vit')
    if include_vit:
        import torch
        model,device,tf=vit_extractor()
        all_x={}
        for s,rs in splits.items():
            result=[]
            with torch.inference_mode():
                for start in range(0,len(rs),32):
                    batch=[]
                    for r in rs[start:start+32]:
                        with Image.open(data/r['image']) as im:batch.append(tf(im.convert('RGB')))
                    result.append(model(torch.stack(batch).to(device)).cpu().numpy())
            vit=np.concatenate(result);save('backbone',s,vit)
            all_x[s]=np.concatenate([all_h[s],vit,bovw[s]],axis=1);save('all',s,all_x[s])
        if refit_mrmr:
            for k in (20,50,100):
                idx=select_mrmr(all_x['train'],y['train'],k);(out/'mrmr').mkdir(exist_ok=True);np.save(out/'mrmr'/f'selected_k{k}.npy',idx)
                for s in splits:save(f'mrmr/k_{k}',s,all_x[s][:,idx])
    (out/'labels').mkdir(exist_ok=True)
    for s,rs in splits.items():
        np.save(out/'labels'/f'y_{s}.npy',y[s]);np.save(out/'labels'/f'ids_{s}.npy',[r['name'] for r in rs])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--data-root',required=True);p.add_argument('--out',default='runs/features_reconstruction');p.add_argument('--vit',action='store_true');p.add_argument('--refit-vocab',action='store_true');p.add_argument('--refit-mrmr',action='store_true');a=p.parse_args()
    main(a.root,a.data_root,a.out,a.vit,a.refit_vocab,a.refit_mrmr)
