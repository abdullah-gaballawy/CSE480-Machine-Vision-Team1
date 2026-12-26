"""CPU-only final evidence validation, not fresh model inference."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from src.m1.knn import metrics
ROOT=Path(__file__).resolve().parents[2]
M=ROOT/'results/m2'
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def j(p):return json.loads(p.read_text())
def verify():
    E=M/'classifier_evidence'; sel=j(E/'selection_lock.json')
    out={}
    for key,r in sel['selected'].items():
        for split in ('val','test'):
            p=E/key/f'{split}_predictions.csv'; pred=rows(p); locked=rows(ROOT/'splits'/f'{split}.csv')
            assert [x['name'] for x in pred]==[x['name'] for x in locked]
            y=np.array([int(x['true_label']) for x in pred]); assert np.array_equal(y,[int(x['label']) for x in locked])
            a,f,cm=metrics(y,[int(x['pred_label']) for x in pred]); rec=j(E/key/'evaluation_receipt.json')
            assert hashlib.sha256(p.read_bytes()).hexdigest()==rec[f'{split}_predictions_sha256']
            assert np.array_equal(cm,np.load(E/key/f'{split}_confusion_matrix.npy',allow_pickle=False))
            assert abs(a-rec['result'][f'{split}_accuracy'])<1e-12 and abs(f-rec['result'][f'{split}_macro_f1'])<1e-12
            out[f'{key}_{split}']={'accuracy':a,'macro_f1':f,'n':len(y)}
    for split,p in [('val',M/'semantic/lr_0.0001/best_val.json'),('test',M/'semantic/test_metrics.json')]:
        d=j(p);cm=np.asarray(d['confusion']);diag=cm.diagonal();iou=diag/(cm.sum(0)+cm.sum(1)-diag)
        assert cm.sum()==len(rows(ROOT/'splits'/f'{split}.csv'))*256**2
        assert abs(iou.mean()-d['miou'])<1e-12 and abs(diag.sum()/cm.sum()-d['pixel_accuracy'])<1e-12
        assert np.allclose(iou,list(d['iou'].values()),atol=1e-12)
        out['segformer_'+split]={'miou':d['miou'],'pixel_accuracy':d['pixel_accuracy']}
    paired=rows(M/'paired_comparison/test_iou.csv');test=rows(ROOT/'splits/test.csv')
    assert [x['name'] for x in paired]==[x['name'] for x in test]
    out['paired_mean_iou']={k:float(np.mean([float(x[k]) for x in paired])) for k in ['Mask R-CNN','Semantic']}
    return out
if __name__=='__main__':print(json.dumps(verify(),indent=2))
