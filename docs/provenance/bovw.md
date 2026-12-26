# CSE480 — Abdulrahman final team-aligned SIFT / BoVW visualization supplement
26 December 2026 | Oxford-IIIT Pet

Abdulrahman's newly supplied `final_notebook_figures.ipynb` already contains executed SIFT keypoints, vocabulary comparison, sample histograms, and mean histograms by breed. Its individual experiment selected vocabulary size 200 and used unstandardized 1-NN. The final integrated team cache instead uses vocabulary size 100 and standardized 1-NN. These are separate experiment runs, not interchangeable. This supplement preserves the individual results and generates the final team-aligned figures directly from the actual final vocabulary and cached matrices. No vocabulary refitting, classifier training, or TEST evaluation was performed.

## Official vs individual vocabulary-selection results
| K | Team VAL 1-NN | Individual VAL 1-NN (reported rounded) |
|---:|---:|---:|
| 100 | 7.88% | 7.34% |
| 200 | 7.34% | 8.97% |
| 500 | 5.84% | 6.25% |

The final team vocabulary is a 100×128 matrix. Recomputed all six selected TRAIN-image histograms using 224×224 INTER_AREA resize, grayscale, default OpenCV SIFT, nearest squared-Euclidean visual word assignment, and L1-normalized counts. All 600 values match the cached TRAIN rows exactly; maximum absolute error = 0. The 100-word standardized 1-NN VAL result is independently reproduced from the actual 2,944 TRAIN and 736 VAL matrices: 58/736 (7.8804%). The recorded team results for vocabulary sizes 200 and 500 were not independently re-fit; preserve them as historical evidence. No assertion is made that the high-dimensional K=200 individual run is wrong, only that it differs from the official locked configuration.

## Use in final report
- `outputs/sift_keypoints.png`: six actual locked TRAIN images with SIFT keypoint scale/orientation.
- `outputs/bovw_team_vocabulary_comparison.png`: official team vocabulary selection chart for final report.
- `outputs/bovw_histogram_examples.png`: six verified 100-bin examples.
- `outputs/bovw_mean_histograms_by_breed.png`: actual full TRAIN breed means, no VAL/TEST in means.
- `outputs/bovw_vocabulary_comparison.png`: explicit comparison of two runs, optional in discussion; not an apples-to-apples causal comparison.
- CSV exports and verification include exact sample IDs, all histogram values and the selected vocabulary's VAL predictions. Provenance and original recorded timings are preserved without substituting new timings.

## Reproduce
Unpack entire ZIP, enter package folder, install `python -m pip install -r requirements.txt`, and run `python run_bovw.py` or open `CSE480_Abdo_BoVW_Final.ipynb`. The actual final vocabulary, locked TRAIN/VAL matrices, labels, splits and six JPEGs are included for self-contained replay. The original raw ZIP is not duplicated. The historical individual results are included in evidence and are not treated as official results. The original notebook remains unchanged. This is a team-aligned visualization/evidence supplement, not a claim Abdulrahman personally performed this supplemental replay.

Oxford-IIIT Pet Dataset, Parkhi et al., *Cats and Dogs*, CVPR 2012. Official project: https://www.robots.ox.ac.uk/~vgg/data/pets/. CC BY-SA 4.0; retain attribution and applicable license for derived figures.
