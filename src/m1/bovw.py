"""SIFT and original NumPy k-means from supplied team notebook; use TRAIN for vocabulary fitting."""
import numpy as np
import cv2
from .descriptors import to_gray
SEED=42
BOVW_SIZE = 224
MAX_DESC_PER_IMAGE = 200                 # limit for building the vocabulary only
VOCAB_SIZES = [100, 200, 500]

def sift_descriptors(img):
    # RGB uint8 image -> (n_keypoints, 128) float32 array
    g = to_gray(cv2.resize(img, (BOVW_SIZE, BOVW_SIZE), interpolation=cv2.INTER_AREA))
    _, d = cv2.SIFT_create().detectAndCompute(g, None)
    return np.empty((0, 128), np.float32) if d is None else d.astype(np.float32)


def nearest_word(X, C, chunk=20000):
    # index of and squared distance to the nearest centre, for every row of X
    idx = np.empty(len(X), np.int64)
    dist = np.empty(len(X), np.float32)
    c2 = (C ** 2).sum(1)
    for s in range(0, len(X), chunk):
        x = X[s:s + chunk]
        d = (x ** 2).sum(1)[:, None] - 2.0 * x @ C.T + c2[None, :]
        j = d.argmin(1)
        idx[s:s + chunk] = j
        dist[s:s + chunk] = np.maximum(d[np.arange(len(x)), j], 0)
    return idx, dist

def kmeans_pp_init(X, k, rng, n_init_points=20000):
    S = X[rng.choice(len(X), min(len(X), max(n_init_points, k)), replace=False)]
    s2 = (S ** 2).sum(1)
    C = np.empty((k, X.shape[1]), np.float32)
    best = np.full(len(S), np.inf)
    i = rng.integers(len(S))
    for c in range(k):
        C[c] = S[i]
        best = np.minimum(best, np.maximum(s2 - 2.0 * S @ C[c] + C[c] @ C[c], 0))
        p = best.astype(np.float64)
        i = rng.choice(len(S), p=p / p.sum()) if p.sum() > 0 else rng.integers(len(S))
    return C

def kmeans(X, k, seed=SEED, max_iter=30, tol=1e-4):
    rng = np.random.default_rng(seed)
    C = kmeans_pp_init(X, k, rng)
    previous = np.inf
    for it in range(max_iter):
        idx, dist = nearest_word(X, C)                     # assign
        J = float(dist.sum(dtype=np.float64))
        counts = np.bincount(idx, minlength=k)
        sums = np.stack([np.bincount(idx, weights=X[:, j], minlength=k)
                         for j in range(X.shape[1])], axis=1)
        filled = counts > 0
        C[filled] = (sums[filled] / counts[filled, None]).astype(np.float32)   # update
        n_empty = int((~filled).sum())
        if n_empty:
            C[~filled] = X[np.argsort(dist)[-n_empty:]]
        elif it > 0 and previous - J <= tol * previous:
            break
        previous = J
    return C, J, it + 1
def bovw_histograms(desc_list, C):
    k = len(C)
    H = np.zeros((len(desc_list), k), np.float32)
    for i, d in enumerate(desc_list):
        if len(d):
            counts = np.bincount(nearest_word(d, C)[0], minlength=k)
            H[i] = counts / counts.sum()                  # L1 normalisation
    return H

def sample_train(desc_list, seed=42):
    rng=np.random.default_rng(seed)
    return np.vstack([d if len(d)<=MAX_DESC_PER_IMAGE else d[rng.choice(len(d),MAX_DESC_PER_IMAGE,replace=False)] for d in desc_list])
