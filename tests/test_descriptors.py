import unittest
import numpy as np
try:
    import cv2
except ImportError:cv2=None
@unittest.skipUnless(cv2 is not None,'Install opencv-python-headless for extraction tests')
class DescriptorTests(unittest.TestCase):
    def test_shapes_finite_deterministic(self):
        from src.m1.extract import handcrafted
        x=np.random.default_rng(42).integers(0,256,(72,91,3),dtype=np.uint8)
        a=handcrafted(x);b=handcrafted(x)
        for k,n in dict(colour=156,lbp=1003,glcm=60,hog=1764,pooled_hog=900).items():
            self.assertEqual(a[k].shape,(n,));self.assertTrue(np.isfinite(a[k]).all());np.testing.assert_array_equal(a[k],b[k])
    def test_preprocessing(self):
        from src.m1.preprocessing import mean_filter,gaussian_filter,median_filter,hist_equalize,contrast_stretch
        x=np.full((64,64),128,np.uint8)
        for f in (mean_filter,gaussian_filter,median_filter,contrast_stretch):np.testing.assert_array_equal(f(x),x)
        self.assertEqual(hist_equalize(x).shape,x.shape)
