"""Supplementary CPU timing for every MS1 VAL configuration.
Not a replacement for historical Table 1.5. Standardization and prediction included,
files already in memory, no TEST evaluation. One warmed measured run per setting."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import platform,time,json
from pathlib import Path
import numpy as np,pandas as pd
from .knn import neighbors,metrics
ROOT=Path(__file__).resolve().parents[2];F=ROOT/'features';T=ROOT/'results/m1/tables'
def main():
    grid=pd.read_csv(T/'table_1_3_knn_grid.csv')
    feat=pd.read_csv(T/'table_1_2_feature_sets.csv')
    mr=pd.read_csv(T/'table_1_4_mrmr.csv')
    configs=[dict(configuration=x.feature_set,setting=f'{x.k}-NN {x.metric}',val_accuracy=x.val_accuracy) for _,x in grid.iterrows()]
    configs += [dict(configuration=x.feature_set,setting='1-NN euclidean',val_accuracy=x['1nn_val_accuracy']) for _,x in feat.iterrows()]
    configs += [dict(configuration=f'mrmr_k{int(x.mrmr_k)}',setting=f'{int(x.knn_k)}-NN {x.knn_metric}',val_accuracy=x.val_accuracy) for _,x in mr.iterrows()]
    d=pd.DataFrame(configs);rows=[]
    y=np.load(F/'labels/y_train.npy');v=np.load(F/'labels/y_val.npy')
    for feature,group in d.groupby('configuration',sort=False):
        path=F/feature if not feature.startswith('mrmr_k') else F/'mrmr'/('k_'+feature[6:])
        a=np.load(path/'X_train.npy');b=np.load(path/'X_val.npy')
        for _,r in group.iterrows():
            k=int(r.setting.split('-')[0]);metric=r.setting.split()[-1]
            # Warm representative block; use full validation for measured setting.
            neighbors(a,y,b[:32],metric,[k])
            t=time.perf_counter();pred=neighbors(a,y,b,metric,[k])[k];elapsed=time.perf_counter()-t
            assert abs(metrics(v,pred)[0]-r.val_accuracy)<1e-12
            rows.append(dict(configuration=feature,setting=r.setting,val_accuracy=r.val_accuracy,
                val_cached_standardize_predict_wall_ms=1000*elapsed/len(b),cpu_threads=4,
                timing_scope='CPU wall time, TRAIN standardization + VAL KNN, cached arrays, no file I/O, one measured pass'))
        print('Timed',feature,flush=True)
    out=pd.DataFrame(rows);out.to_csv(T/'all_val_configuration_cpu_timing.csv',index=False)
    info={'platform':platform.platform(),'cpu_count':os.cpu_count(),'numpy':np.__version__,'threads':4,
    'cpu_model':next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown'),
    'note':'Supplementary new CPU wall-clock benchmark. Different hardware and scope from historical MS1 and MS2 timing; not an end-to-end matched comparison.'}
    (T/'cpu_val_timing_hardware.json').write_text(json.dumps(info,indent=2))
    print('PASS',len(out),'configuration timings',flush=True)
if __name__=='__main__':main()
