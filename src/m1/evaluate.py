"""Reproduce MS1 tables from locked caches without fitting models on TEST."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(name,'4')
from pathlib import Path
import csv, argparse, json
import numpy as np
from .knn import neighbors,metrics
ROOT=Path(__file__).resolve().parents[2]
F=ROOT/'features'; T=ROOT/'results/m1/tables'; C=ROOT/'results/m1/confusion_matrices'
def rows(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def load(f,s):return np.load(F/f/f'X_{s}.npy',allow_pickle=False)
def near(a,b):return abs(float(a)-float(b))<1e-10
def checked_mrmr():
    labels={s:np.load(F/'labels'/f'y_{s}.npy',allow_pickle=False) for s in ('train','val','test')}
    result=[]
    for r in rows(T/'table_1_4_mrmr.csv'):
        k=int(r['mrmr_k']); nk=int(r['knn_k']); m=r['knn_metric']
        idx=np.load(F/'mrmr'/f'selected_k{k}.npy',allow_pickle=False)
        x={s:load(f'mrmr/k_{k}',s) for s in labels}
        for s in labels: assert np.array_equal(x[s],load('all',s)[:,idx])
        a,b,_=metrics(labels['val'],neighbors(x['train'],labels['train'],x['val'],m,[nk])[nk])
        c,d,cm=metrics(labels['test'],neighbors(x['train'],labels['train'],x['test'],m,[nk])[nk])
        actual=dict(mrmr_k=k,knn_k=nk,metric=m,val_accuracy=a,val_macro_f1=b,test_accuracy=c,test_macro_f1=d)
        assert all(near(actual[key],r[key]) for key in ['val_accuracy','val_macro_f1','test_accuracy','test_macro_f1'])
        assert np.array_equal(cm,np.load(C/f'cm_mrmr_k{k}_replay.npy',allow_pickle=False))
        result.append(actual)
    return result

def full_replay():
    y={s:np.load(F/'labels'/f'y_{s}.npy',allow_pickle=False) for s in ('train','val','test')}
    grid=rows(T/'table_1_3_knn_grid.csv')
    n_grid=n_metrics=n_cm=0
    for r in rows(T/'table_1_2_feature_sets.csv'):
        f=r['feature_set'];x={s:load(f,s) for s in y}
        val={m:neighbors(x['train'],y['train'],x['val'],m,[1,3,5,9,15] if m=='euclidean' else [3,5,9,15]) for m in ['euclidean','cosine']}
        for g in grid:
            if g['feature_set']!=f:continue
            a,b,_=metrics(y['val'],val[g['metric']][int(g['k'])]);assert near(a,g['val_accuracy']) and near(b,g['val_macro_f1']);n_grid+=1
        for label,k,m in [('1nn',1,'euclidean'),('knn',int(r['best_k']),r['best_metric'])]:
            a,b,_=metrics(y['val'],val[m][k]);c,d,cm=metrics(y['test'],neighbors(x['train'],y['train'],x['test'],m,[k])[k])
            assert all(near(v,r[label+'_'+k2]) for v,k2 in zip([a,b,c,d],['val_accuracy','val_macro_f1','test_accuracy','test_macro_f1']))
            assert np.array_equal(cm,np.load(C/f'cm_{f}_{label}_replay.npy',allow_pickle=False))
            n_metrics+=1;n_cm+=1
        print('PASS',f,flush=True)
    return dict(grid=n_grid,metrics=n_metrics,confusion_matrices=n_cm,mrmr=len(checked_mrmr()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');args=p.parse_args()
    print(json.dumps(full_replay() if args.full else checked_mrmr(),indent=2))
