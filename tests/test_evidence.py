import unittest, hashlib, json, csv
from pathlib import Path
import numpy as np
from src.m1.knn import neighbors,standardize,metrics
ROOT=Path(__file__).resolve().parents[1]
class Evidence(unittest.TestCase):
    def test_knn(self):
        x=np.array([[0.,1.],[1.,0.],[3.,4.]],np.float32);y=np.array([0,1,2])
        for m in ['euclidean','cosine']:np.testing.assert_array_equal(neighbors(x,y,x,m,[1])[1],y)
        a,b=standardize(x,x);np.testing.assert_allclose(a.mean(0),0,atol=1e-6)
        self.assertEqual(metrics(np.arange(37),np.arange(37))[:2],(1.,1.))
    def test_splits_features(self):
        expected={'train':(2944,'b7993e5429897e817b3dd6cd0a04afc456d99742a36f6b0d80893f7133a4ac41'),'val':(736,'0791a95ed7b02c01a6b568475f90438464c1f245263443126f4e4667bfa15bc1'),'test':(3669,'e502e02d48cfbabdf6f47eeeefc49767bc63e0b7001b5b67c7c916febfa40a7e')}
        d=json.loads((ROOT/'features/feature_dictionary.json').read_text());self.assertEqual([x['index'] for x in d],list(range(4751)))
        sets=[]
        for s,(n,h) in expected.items():
            f=ROOT/'splits'/f'{s}.csv';self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(),h)
            with open(f,newline='') as fp:rows=list(csv.DictReader(fp))
            self.assertEqual(len(rows),n);ids=[r['name'] for r in rows];sets.append(set(ids))
            np.testing.assert_array_equal(np.load(ROOT/'features/labels'/f'y_{s}.npy'),[int(r['label']) for r in rows])
            np.testing.assert_array_equal(np.load(ROOT/'features/labels'/f'ids_{s}.npy'),ids)
            all_x=np.load(ROOT/'features/all'/f'X_{s}.npy',mmap_mode='r')
            self.assertEqual(all_x.shape,(n,4751));off=0
            for f,d in [('colour',156),('lbp',1003),('glcm',60),('hog',1764),('pooled_hog',900),('backbone',768),('bovw',100)]:
                x=np.load(ROOT/'features'/f/f'X_{s}.npy',mmap_mode='r')
                self.assertEqual(x.shape,(n,d));self.assertTrue(np.isfinite(x).all());np.testing.assert_array_equal(all_x[:,off:off+d],x);off+=d
            for k in (20,50,100):
                idx=np.load(ROOT/'features/mrmr'/f'selected_k{k}.npy')
                self.assertEqual(len(idx),k);np.testing.assert_array_equal(all_x[:,idx],np.load(ROOT/'features/mrmr'/f'k_{k}'/f'X_{s}.npy'))
        self.assertEqual(len(set.union(*sets)),7349)
    def test_mrmr_demo(self):
        from src.m1.evaluate import checked_mrmr
        self.assertEqual(len(checked_mrmr()),3)
    @unittest.skipUnless((ROOT/'results/m2/classifier_evidence/selection_lock.json').exists(),'MS2 evidence not present at m1-final')
    def test_ms2(self):
        from src.m2.verify import verify
        self.assertEqual(len(verify()),11)
if __name__=='__main__':unittest.main()
