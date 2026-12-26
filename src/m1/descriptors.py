"""Final team descriptor functions from final_notebook (1).ipynb.
Original functions copied verbatim; cell numbers are zero-based.
"""
import numpy as np
import cv2
from numpy.lib.stride_tricks import sliding_window_view

# Original cell 17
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

# Original cell 19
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

# Original cell 21
def hog_from_scratch(g, cell=8, block=2, bins=9, clip=0.2, eps=1e-5):
    return _hog_blocks(g, cell, block, bins, clip, eps).ravel().astype(np.float32)

# Original cell 23
def hog_block_pooled(g, cell=8, block=2, bins=9, grid=(5, 5), clip=0.2, eps=1e-5):
    v = _hog_blocks(g, cell, block, bins, clip, eps)
    ey = np.linspace(0, v.shape[0], grid[0] + 1).astype(int)[:-1]    # region start rows
    ex = np.linspace(0, v.shape[1], grid[1] + 1).astype(int)[:-1]
    pooled = np.add.reduceat(np.add.reduceat(v, ey, axis=0), ex, axis=1)
    return _l2_hys(pooled, clip, eps).ravel().astype(np.float32)

# Original cell 47
SIZE = 64   # all images are resized to SIZE x SIZE, so descriptor lengths are fixed

def prepare(img, size=SIZE):
    """Resize an RGB uint8 image to a square of side `size`."""
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

def to_gray(img):
    """RGB uint8 -> grayscale uint8."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

# Original cell 53
def lbp_codes(g, P=8, R=1):
    """LBP code of every pixel that has a full neighbourhood."""
    g = g.astype(np.float64)
    m = int(np.ceil(R))
    H, W = g.shape
    yy, xx = np.mgrid[m:H - m, m:W - m]
    center = g[m:H - m, m:W - m]
    codes = np.zeros(center.shape, dtype=np.int64)
    for p in range(P):
        a = 2 * np.pi * p / P
        y = yy + np.round(-R * np.sin(a), 6)             # neighbour position on the circle
        x = xx + np.round(R * np.cos(a), 6)
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        y1, x1 = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
        fy, fx = y - y0, x - x0
        val = (g[y0, x0] * (1 - fy) * (1 - fx) + g[y0, x1] * (1 - fy) * fx +
               g[y1, x0] * fy * (1 - fx) + g[y1, x1] * fy * fx)      # bilinear interpolation
        codes |= (val >= center - 1e-7).astype(np.int64) << p
    return codes

def uniform_table(P=8):
    """Lookup table: raw code -> histogram bin."""
    codes = np.arange(2 ** P)
    bits = (codes[:, None] >> np.arange(P)) & 1
    uniform = (bits != np.roll(bits, 1, axis=1)).sum(1) <= 2
    table = np.full(2 ** P, uniform.sum())               # non-uniform codes share the last bin
    table[uniform] = np.arange(uniform.sum())
    return table

def lbp_descriptor(g, P=8, R=1, grid=(4, 4)):
    """Full-image histogram followed by one histogram per grid cell."""
    table = uniform_table(P)
    n_bins = table.max() + 1
    lab = table[lbp_codes(g, P, R)]

    def hist(a):
        return np.bincount(a.ravel(), minlength=n_bins) / a.size

    parts = [hist(lab)]
    for row in np.array_split(lab, grid[0], axis=0):
        parts += [hist(cell) for cell in np.array_split(row, grid[1], axis=1)]
    return np.concatenate(parts).astype(np.float32)      # (1 + 16) * 59 = 1003

# Original cell 55
def glcm(g, d, angle, levels=16):
    """Symmetric, normalised grey-level co-occurrence matrix of a uint8 image."""
    q = (g.astype(np.int64) * levels) // 256
    dy = int(round(-d * np.sin(np.radians(angle))))
    dx = int(round(d * np.cos(np.radians(angle))))
    H, W = q.shape
    a = q[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)]    # reference pixels
    b = q[max(0, dy):H - max(0, -dy), max(0, dx):W - max(0, -dx)]    # neighbours at (dy, dx)
    P = np.bincount((a * levels + b).ravel(), minlength=levels ** 2).reshape(levels, levels)
    P = P + P.T
    return P / P.sum()

def glcm_stats(P):
    i, j = np.indices(P.shape)
    contrast = (P * (i - j) ** 2).sum()
    homogeneity = (P / (1 + (i - j) ** 2)).sum()
    energy = np.sqrt((P ** 2).sum())
    mu_i, mu_j = (i * P).sum(), (j * P).sum()
    si = np.sqrt((P * (i - mu_i) ** 2).sum())
    sj = np.sqrt((P * (j - mu_j) ** 2).sum())
    corr = (P * (i - mu_i) * (j - mu_j)).sum() / (si * sj) if si * sj > 1e-12 else 1.0
    entropy = -(P[P > 0] * np.log2(P[P > 0])).sum()
    return [contrast, homogeneity, energy, corr, entropy]

def glcm_descriptor(g, distances=(1, 2, 4), angles=(0, 45, 90, 135), levels=16):
    feats = [glcm_stats(glcm(g, d, a, levels)) for d in distances for a in angles]
    return np.array(feats, dtype=np.float32).ravel()

def describe_texture(img):
    """Family B: 1003 + 60 = 1063 values."""
    g = to_gray(img)
    return np.concatenate([lbp_descriptor(g), glcm_descriptor(g)])

# Original cell 57
def describe_hog(img):
    return hog_from_scratch(to_gray(img))

def describe_hog_pooled(img):
    return hog_block_pooled(to_gray(img))
