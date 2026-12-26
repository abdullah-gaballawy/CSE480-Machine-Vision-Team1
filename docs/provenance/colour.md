# CSE480 — Colour Statistics and Histograms (Hossam's assigned task)
## Final handover, 26 December 2026

This package implements, executes and independently verifies the final team's 156-dimensional colour family. It uses the existing team descriptor implementation (not a new competing feature definition), the official Oxford-IIIT Pet JPEG archive and the exact locked split manifests. It does **not** claim that Hossam personally ran the earlier team training or authored all implementation decisions. Hossam should review and be able to explain this completed contribution and its provenance.

## Quick start
- Unzip and enter the CSE480_Hossam_Colour_Completion directory.
- Open CSE480_Hossam_Colour_Statistics_Final.ipynb in Jupyter/Colab. Saved outputs show actual results and sample figures. Run its cells with the unpacked package as the working folder. Dependencies: requirements.txt.
- CLI: python -m pip install -r requirements.txt; python run_colour.py --replay
- To reproduce actual extraction from scratch, download https://thor.robots.ox.ac.uk/pets/images.tar.gz (official, ~792 MB) and run python run_colour.py --archive /path/to/images.tar.gz. Alternatively use --images-dir /path/to/images. The full raw archive is intentionally not packaged. The exact archive SHA-256 and byte count used here are in outputs/extraction_provenance.json.
- The current cached features, all six real source JPEGs and their 64×64 inputs are included. Re-running does not require a GPU or new deep classifier training.

## Feature contract
64×64 INTER_AREA resize, RGB/HSV; RGB and HSV scaled to [0,1] for moments, population std, standardized skewness and plain kurtosis, flat channels set to zero. RGB histograms use 32 bins/channel with [0,256] range, hue uses 36 bins on [0,360] degrees. Each histogram separately L1-normalized. Feature order follows the actual global dictionary indices 0–155 exactly. The original hue mean is a linear statistic, not circular; the original full-image pipeline includes background.

## Results
- 7,349/7,349 real images, no missing IDs; train 2,944 / val 736 / test 3,669. All split hashes match the final team CSVs.
- X_train_colour.npy (2944,156), X_val_colour.npy (736,156), X_test_colour.npy (3669,156); each paired with labels and image IDs.
- All 8 VAL grid configurations match team-recorded accuracy and macro-F1. The selected setting K=3, cosine, is chosen on VAL.
- 1-NN Euclidean: VAL 12.3641%, TEST 4.8242%; K-NN: VAL 13.0435%, TEST 5.2875%.
- Both classifiers reproduce the original VAL/TEST accuracy, macro-F1 and TEST confusion matrices exactly. This is a historical replay, not additional tuning on TEST.
- Local CPU resize+extraction time ~5.8624 ms/image; do not replace the team's recorded 1.4197 ms/image, which came from a different environment/timing run.
- Decoder emitted two JPEG warnings, but returned valid images for all 7,349 locked IDs; no images were skipped.
- Sample visualizations use six predeclared breeds, first TRAIN ID per breed (Abyssinian, Bengal, Persian, beagle, pug, samoyed), not examples selected on TEST.

## Key outputs
outputs/colour_examples_histograms.png and six separate report-ready figures; colour_channel_statistics.png and colour_skewness_kurtosis.png;
example_colour_moments.csv (all 24 moments per example), example_histogram_bins.csv (all 132 histogram values per example), train_breed_colour_moments.csv (train-only aggregation), image_manifest.csv, colour_knn_replay.csv, colour_knn_grid_replay.csv, confusion matrices, extraction timing and provenance.
evidence/colour_feature_dictionary.json is the exact first 156 columns of the team dictionary. evidence/table_1_2_feature_sets.csv and table_1_3_knn_grid.csv preserve the original relevant team rows. The source module is derived from final_notebook (1).ipynb cells 47,49,51. The old team results are retained separately from regenerated outputs.

## Dataset attribution
Oxford-IIIT Pet Dataset, O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, *Cats and Dogs*, CVPR 2012. Official project: https://www.robots.ox.ac.uk/~vgg/data/pets/. Dataset available under Creative Commons Attribution-ShareAlike 4.0 International (https://creativecommons.org/licenses/by-sa/4.0/); individual image copyrights remain with their respective owners. Included JPEG examples preserve original source bytes, and plots derive from these images for academic analysis. Any redistribution of the image-derived figures should retain dataset attribution and the applicable license.

## Exclusions
This is the residual colour-statistics work, not the final course report, repository, shared ResNet training or a replacement for ALL matrices. Shared ResNet-50 results remain in Youssef's existing official MS2 evidence. No new deep model training was performed.
