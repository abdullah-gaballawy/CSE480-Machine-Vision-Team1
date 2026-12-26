# CSE480 — Ahmed's MS1 descriptor visualization completion
## Final handover, 26 December 2026

This package completes report-ready texture and gradient visualizations from the final **team** descriptor implementation. It is a reproducible evidence replay, not a new training run, not a new feature definition, and not a claim that Ahmed personally generated these supplementary figures. Ahmed should review the outputs and be able to explain the feature implementation and results.

## Quick start
1. Unzip, then enter `CSE480_Ahmed_Descriptor_Completion`.
2. Install dependencies: `python -m pip install -r requirements.txt`.
3. Open `CSE480_Ahmed_MS1_Visualizations_Final.ipynb` in Jupyter with the unpacked folder as working directory. Its saved outputs show the actual verification and figures.
4. CLI alternative: `python run_visualizations.py`. This self-contained replay uses the included six actual JPEGs and six cached rows per feature family.
5. Optional direct verification against the full original team archive: `python run_visualizations.py --raw-zip /path/to/Youssef_M1_All_Raw_Features_NPY.zip`. The archive itself is not duplicated in this package; its SHA-256 and provenance are recorded.

## Final feature contract

| Descriptor | Final definition | Dimensions |
|---|---|---:|
| Uniform LBP | 59-bin full-image histogram and 16 spatial cell histograms (4 × 4 grid); each L1-normalized | 1003 |
| GLCM | 16 grey levels; distances 1, 2, 4; angles 0, 45, 90, 135 degrees; contrast, homogeneity, energy, correlation, entropy | 60 |
| HOG | 64 × 64 input; 8 × 8-pixel cells; 9 unsigned bins; 2 × 2 cell blocks, L2-Hys normalization | 1764 |
| Pooled HOG | 5 × 5 pooled spatial regions, each preserving a 36-value block descriptor | 900 |

All four use the final 64 × 64 team preprocessing. The original functions were copied from `final_notebook (1).ipynb`, zero-based cells 17, 19, 21, 23, 47, 53, 55, 57. The dictionary preserves the final global indices. Older individual notebook settings are not substituted for the final code.

## Actual verification
- Six prespecified breeds; the first locked TRAIN image for each: Abyssinian_100, Bengal_100, Persian_100, beagle_100, pug_102, samoyed_100.
- All six samples × four descriptor families = 24/24 bitwise-exact comparisons.
- All 22,362 feature values match the original raw feature cache, maximum absolute error = 0.
- Direct comparison was made to rows of Youssef's full raw feature ZIP by exact locked TRAIN ID/row and split hash.
- Shape, finite values, normalized LBP, deterministic descriptors, flat GLCM and flat/vertical-edge HOG checks pass.
- This is sample-level extraction verification, not a replay of all 7,349 images or a new classifier training run.

## Report figures and numerical evidence
- `outputs/LBP_visualizations.png`: six actual images, uniform LBP maps, full-image histograms, spatial histograms.
- `outputs/GLCM_statistics.png`: six actual matrices for distance 1 and angle 0°, their five numerical statistics, and mean of the same statistics across all 12 configurations. The full configuration-level values are in CSV.
- `outputs/HOG_visualizations.png`: raw 8 × 8 cell-orientation votes, pooled HOG orientation visualization (sum of four block-cell contributions per pooled region), and normalized distribution of raw cell votes. The orientation glyphs are illustrative aggregates, not a replacement for the exact block-normalized/pooled feature vectors.
- Six separate per-image descriptor evidence PNGs.
- CSV files contain actual descriptor values with global indices, all LBP region histograms, all GLCM configurations, HOG raw cell votes and exact-match checks. `recomputed_vectors.npz` contains the exact regenerated feature vectors.
- `evidence/` holds the sample manifest, locked TRAIN CSV, source provenance, original team sample vector cache and the original feature-set and KNN-grid tables. Keep historical results and run timing separate from this visual replay.

## Dataset attribution
Oxford-IIIT Pet Dataset, O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, *Cats and Dogs*, CVPR 2012. Official project: https://www.robots.ox.ac.uk/~vgg/data/pets/. Dataset available under Creative Commons Attribution-ShareAlike 4.0 International (https://creativecommons.org/licenses/by-sa/4.0/); individual image copyrights remain with their respective owners. Included JPEG examples preserve original source bytes; retain dataset attribution and applicable license when redistributing derived plots.
