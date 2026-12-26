# CSE480 — Hossam MS1 preprocessing completion
## Corrected TRAIN/VAL experiment and report evidence (26 December 2026)

This supplement closes the preprocessing evidence gap. Colour statistics and histograms are in the separate previously completed `CSE480_Hossam_Colour_Completion.zip`. ResNet-50 and other MS2 runs are unchanged. The new experiment is a team-data evidence replay/extension, not a claim that Hossam personally performed the rerun.

### Key results
- Actual Oxford-IIIT Pet official JPEGs: 2,944 TRAIN and 736 VAL across 37 breeds; exact locked CSV hashes. No TEST images decoded or TEST labels used. Source archive SHA-256 recorded. Two decoder warnings occurred but all 3,680 images decoded and were processed.
- 19 Table 1.1 rows (15 distinct one-variable configurations plus 2 combined configurations = 17 total distinct configurations). The baseline appears in each relevant ablation group. All use fixed custom HOG parameters (8×8 cells, 2×2 blocks, 9 bins), vectorized Euclidean 1-NN and TRAIN-only feature standardization. When optional intensity normalization is absent, leave raw intensities unchanged (matching the actual final HOG extraction); this is an explicitly corrected baseline compared with the older notebook's division by 255.
- The operational 64×64 grayscale HOG TRAIN and VAL matrices match Youssef's full original caches bit-for-bit: 6,491,520 values, maximum absolute error 0. The original ALL matrix, mRMR ranking, classifiers, and official historical timings remain unchanged.
- 128×128 baseline: 41/736 (5.57%), 8,100 values, 3.042 process CPU ms/image.
- 96×96 resize: 55/736 (7.47%), 4,356 values, 2.241 CPU ms/image.
- 64×64 resize only: 70/736 (9.51%), 1,764 values, 1.638 CPU ms/image.
- Strict VAL winner among 17 tested configurations: historical combination (64×64, HSV-V, Gaussian 5×5 sigma 2, histogram equalization, no intensity normalization), 73/736 (9.92%), 1,764 values, 2.070 CPU ms/image.
- Combining independently winning one-variable options achieved 55/736 (7.47%), illustrating interactions.
- Retain the locked 64×64 pipeline as an accuracy/cost tradeoff: 3 fewer correct predictions (0.408 percentage points), 20.9% less process CPU time on the full TRAIN/VAL run. Independent single-process serial wall-clock timing on 148 prespecified TRAIN images corroborates the direction (1.444 vs 1.919 ms/image, 24.8% less). Exploratory paired comparison: winner-only 34, retained-only 31; exact McNemar p=0.804, not independent confirmatory inference because configurations were selected on VAL. We do NOT claim the retained pipeline maximized VAL accuracy or that equivalence was proven.
- Actual deployed preprocessing differs by descriptor family: RGB/HSV colour retains colour; grayscale texture/HOG uses grayscale; frozen ViT and BoVW use their 224×224 input pipeline. No forced grayscale conversion on colour descriptors.

### Usage
Extract the ZIP and work in the unpacked directory. Open `CSE480_Hossam_Preprocessing_Final.ipynb` for saved executed outputs. The lightweight notebook audit is reproducible without downloading the dataset; install dependencies with `python -m pip install -r requirements.txt`. To rerun full extraction:
1. Download the official image archive from https://thor.robots.ox.ac.uk/pets/images.tar.gz (approximately 792 MB), filename `images.tar.gz`.
2. Run `python run_preprocessing.py --archive /path/to/images.tar.gz --cache /tmp/cse480_preprocessing_cache --workers 8`. Add `--raw-zip /path/to/Youssef_M1_All_Raw_Features_NPY.zip` to independently check the exact operational HOG matrices.
3. Run `python timing_and_decision.py --images-dir /tmp/cse480_preprocessing_cache/trainval_jpegs`.
4. Run `python make_figures.py`.
The notebook contains optional full rerun commands with the same stages. Intermediate matrices can consume approximately 1.8 GB disk. Rerun timing varies by hardware. The official raw team archive and full image dataset are intentionally not duplicated.

### Evidence
- `outputs/table_1_1_preprocessing.csv`: all variants, VAL accuracy, number of features, actual process CPU and independent serial sample wall-clock extraction timings.
- `outputs/all_configurations.json`, `selection_comparison.csv`, `final_preprocessing_decision.json`, `final_preprocessing_config.json`: individual and combined settings, exact winner and retained operational configuration.
- `outputs/val_predictions.csv`: actual locked VAL IDs, labels and predictions for every one of the 17 configurations; allows checking every reported accuracy without rerunning the 3,680 images.
- Five before/after and histogram figures (two locked TRAIN examples per family), plus VAL accuracy, selection comparison, and accuracy vs cost.
- `outputs/run_provenance.json`, `run_log.txt`, `serial_wall_clock_timing.csv`, `serial_timing_sample_manifest.csv`, and `timing_log.txt`: hardware, timing definitions, dataset verification and run logs. CPU timing excludes JPEG decoding and disk I/O; the serial wall-clock timing is a separate 148-image TRAIN benchmark (first four TRAIN rows per breed).
- `evidence/`: source notebook provenance, historic notebook outputs, and TRAIN/VAL CSV files. Do not combine old accuracy/timing rows with the new Table 1.1.

### Dataset attribution
Oxford-IIIT Pet Dataset, O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, *Cats and Dogs*, CVPR 2012. Official project: https://www.robots.ox.ac.uk/~vgg/data/pets/. CC BY-SA 4.0; retain attribution and applicable license when redistributing derived example images.
