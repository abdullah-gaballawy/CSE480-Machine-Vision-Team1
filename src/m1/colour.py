"""Final team color descriptor, adapted from final_notebook (1).ipynb cells 47,49,51.
Exact feature order matches the 156 column team dictionary.
Only OpenCV I/O, resize, color conversion and NumPy histograms/moments are used.
"""
import cv2
import numpy as np

SIZE = 64
CHANNELS = ("R", "G", "B", "H", "S", "V")
MOMENTS = ("mean", "std", "skewness", "kurtosis")

def prepare(img, size=SIZE):
    """Resize an RGB uint8 image to a square of side size."""
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Expected H×W×3 RGB uint8 image")
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

def color_moments(img, eps=1e-8):
    rgb = img.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsv[..., 0] /= 360.0
    x = np.concatenate([rgb, hsv], axis=2).reshape(-1, 6).astype(np.float64)
    mean = x.mean(0)
    std = x.std(0)
    flat = std < eps
    z = (x - mean) / np.where(flat, 1.0, std)
    z[:, flat] = 0.0
    skew = (z ** 3).mean(0)
    kurt = (z ** 4).mean(0)
    return np.concatenate([mean, std, skew, kurt]).astype(np.float32)

def rgb_histogram(img, bins=32):
    hists = [np.histogram(img[..., c], bins=bins, range=(0, 256))[0] for c in range(3)]
    return (np.stack(hists) / img[..., 0].size).ravel().astype(np.float32)

def hue_histogram(img, bins=36):
    rgb = img.astype(np.float32) / 255.0
    hue = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 0]
    h = np.histogram(hue, bins=bins, range=(0, 360))[0]
    return (h / hue.size).astype(np.float32)

def describe_color(img):
    """Apply to prepared 64x64 RGB image; 24 + 96 + 36 = 156."""
    return np.concatenate([color_moments(img), rgb_histogram(img), hue_histogram(img)])

def extract_colour(img):
    return describe_color(prepare(img))

def feature_names():
    return ([f"colour_{m}_{c}" for m in MOMENTS for c in CHANNELS]
        + [f"colour_rgb_hist_{c}_bin{i:02d}" for c in CHANNELS[:3] for i in range(32)]
        + [f"colour_hue_hist_bin{i:02d}" for i in range(36)])
