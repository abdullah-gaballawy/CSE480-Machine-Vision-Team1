"""Original team preprocessing and HOG source, except the explicit raw-intensity no-normalization baseline."""
import numpy as np
import cv2
from numpy.lib.stride_tricks import sliding_window_view

# ---------------- filters (NumPy only) ----------------
def _windows(g, k):
    p = k // 2
    gp = np.pad(g, p, mode="reflect")
    return sliding_window_view(gp, (k, k))            # shape (H, W, k, k)

def mean_filter(g, k=3):
    out = _windows(g.astype(np.float32), k).mean(axis=(-1, -2))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)

def gaussian_kernel(k, sigma):
    ax = np.arange(k) - (k - 1) / 2.0
    g1 = (np.exp(-(ax ** 2) / (2 * sigma ** 2)))/np.sqrt(2*np.pi*sigma**2)
    K = np.outer(g1, g1)
    return (K / K.sum()).astype(np.float32)

def gaussian_filter(g, k=5, sigma=1.0):
    K = gaussian_kernel(k, sigma)
    out = np.einsum("hwij,ij->hw", _windows(g.astype(np.float32), k), K)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)

def median_filter(g, k=3):
    w = _windows(g, k)
    H, W = g.shape
    return np.median(w.reshape(H, W, -1), axis=-1).astype(np.uint8)

# ---------------- contrast (own histogram code) ----------------
def hist_equalize(g, L=256):
    """Histogram equalisation with the lecture formula z = L*s - 1, where s is the image's CDF."""
    hist = np.bincount(g.ravel(), minlength=L)
    pmf = hist / g.size                         # p_r(r)
    s = np.cumsum(pmf)                          # s = P_r(r)  (CDF)
    s = s / s[-1]                               # last value exactly 1
    z = np.rint(L * s - 1).clip(0, L - 1).astype(np.uint8)       # z = L*s - 1  (slide), clipped to valid grey levels
    return z[g]

def contrast_stretch(g, s_low=0, s_high=255):
    """Linear stretch of [image min, image max] to [s_low, s_high]."""
    # map [image min, image max] -> [s_low, s_high]
    r_min, r_max = int(g.min()), int(g.max())
    if r_max <= r_min:                                  # constant image
        return g
    out = ((g.astype(np.float32) - r_min) / (r_max - r_min)) * (s_high - s_low) + s_low
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)

# ---------------- per-image normalisation ----------------
def normalise(g, mode):
    """Per-image normalisation: None (scale to 0-1), 'minmax' or 'zscore'."""
    x = g.astype(np.float32)
    if mode is None:
        return x / 255.0
    if mode == "minmax":
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo) if hi > lo else x * 0
    if mode == "zscore":
        s = x.std()
        return (x - x.mean()) / s if s > 0 else x * 0
    raise ValueError(mode)

# ---------------- the pipeline ----------------
# order: resize -> colour -> filter -> contrast -> normalise
def apply_filter(g, spec):
    if spec is None: return g
    name = spec[0]
    if name == "mean":     return mean_filter(g, spec[1])
    if name == "gaussian": return gaussian_filter(g, spec[1], spec[2])
    if name == "median":   return median_filter(g, spec[1])
    raise ValueError(spec)

def apply_contrast(g, mode):
    if mode is None: return g
    if mode == "heq":      return hist_equalize(g)
    if mode == "stretch":  return contrast_stretch(g)
    raise ValueError(mode)

def preprocess(img_rgb, cfg):
    """resize -> colour -> filter -> contrast -> normalise; returns a 2-D float array."""
    s = cfg["size"]
    x = cv2.resize(img_rgb, (s, s), interpolation=cv2.INTER_AREA)
    if cfg["colour"] == "gray":
        g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    elif cfg["colour"] == "hsv_v":                      # equalise/filter V, never RGB channels separately
        g = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)[..., 2]
    else:
        raise ValueError(cfg["colour"])
    g = apply_filter(g, cfg["filt"])
    g = apply_contrast(g, cfg["contrast"])
    return g if cfg["norm"] is None else normalise(g, cfg["norm"])

def hog_cell_histograms(g, cell=8, bins=9):
    """Per-cell orientation histograms, shape (ncy, ncx, bins)."""
    g = np.asarray(g, dtype=np.float32)
    H, W = g.shape
    H, W = H - H % cell, W - W % cell                    # crop to a multiple of the cell size
    g = g[:H, :W]

    # gradients with central differences
    kx = np.array([[-1, 0, 1]], dtype=np.float32)
    gx = cv2.filter2D(g, cv2.CV_32F, kx,   borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.filter2D(g, cv2.CV_32F, kx.T, borderType=cv2.BORDER_REFLECT_101)
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy.astype(np.float64), gx.astype(np.float64))) % 180.0

    # split each vote between the two nearest orientation bins
    pos = ang / (180.0 / bins) - 0.5
    o_lo = np.floor(pos).astype(np.int64)
    o_frac = pos - o_lo
    o_lo %= bins
    o_hi = (o_lo + 1) % bins

    # ... and between the four nearest cells
    ncy, ncx = H // cell, W // cell
    n = ncy * ncx * bins
    cyf = (np.arange(H) + 0.5) / cell - 0.5
    cxf = (np.arange(W) + 0.5) / cell - 0.5
    y0 = np.floor(cyf).astype(np.int64); fy = cyf - y0
    x0 = np.floor(cxf).astype(np.int64); fx = cxf - x0
    hist = np.zeros(n)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        yy = (y0 + dy)[:, None]
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xx = (x0 + dx)[None, :]
            valid = (yy >= 0) & (yy < ncy) & (xx >= 0) & (xx < ncx)    # drop votes outside the grid
            w_sp = mag * wy[:, None] * wx[None, :] * valid
            cid = np.clip(yy, 0, ncy - 1) * ncx + np.clip(xx, 0, ncx - 1)
            for ob, wo in ((o_lo, 1 - o_frac), (o_hi, o_frac)):
                hist += np.bincount((cid * bins + ob).ravel(), weights=(w_sp * wo).ravel(), minlength=n)
    return hist.reshape(ncy, ncx, bins)

def _l2_hys(v, clip=0.2, eps=1e-5):
    v = v / np.sqrt((v ** 2).sum(-1, keepdims=True) + eps ** 2)
    v = np.minimum(v, clip)
    return v / np.sqrt((v ** 2).sum(-1, keepdims=True) + eps ** 2)

def _hog_blocks(g, cell, block, bins, clip, eps):
    """Normalised blocks, shape (ny, nx, block*block*bins)."""
    hist = hog_cell_histograms(g, cell, bins)
    ncy, ncx = hist.shape[:2]
    w = sliding_window_view(hist, (block, block), axis=(0, 1))
    v = np.moveaxis(w, 2, -1).reshape(ncy - block + 1, ncx - block + 1, -1)
    return _l2_hys(v, clip, eps)

def hog_from_scratch(g, cell=8, block=2, bins=9, clip=0.2, eps=1e-5):
    return _hog_blocks(g, cell, block, bins, clip, eps).ravel().astype(np.float32)
