# CSE480 Team 1 — submission coverage

Course reference: Project Description, Fall 2026, pages 1–5.

| Requirement | Evidence / status |
|---|---|
| Fixed stratified TRAIN/VAL and official TEST | splits/*.csv, id/label vectors and tests; independently verified |
| Filters, contrast, normalization, resizing | src/m1/preprocessing.py; Table 1.1; before/after figures and actual VAL predictions; retained 64x64 accuracy/cost trade-off documented |
| Colour, LBP, GLCM, HOG and pooled HOG from scratch | src/m1/colour.py, descriptors.py; sample evidence and figures; exact sample/cache checks |
| Frozen transformer | src/m1/extract.py; backbone cache and metadata; ViT architecture diagram |
| SIFT and TRAIN visual vocabulary | src/m1/bovw.py; vocabulary.npy; K=100/200/500 VAL table; selected encoding verified; alternate fits historical |
| Features and dictionary | features/; all groups, ALL, labels/IDs, mRMR indices and selected values; complete 4,751 entries |
| mRMR k=20/50/100 | metadata, source, Table 1.4; 3/3 selected feature evaluations replayed; original fit not independently repeated |
| NumPy 1-NN, K-NN, 72 VAL settings | src/m1/knn.py/evaluate.py, Tables 1.2,1.3; 72/72 grid rows, 18/18 metrics and confusion matrices replayed |
| MS1 cost | 48 historical rows in Table 1.5, timing provenance and all 84 configurations newly timed on CPU VAL |
| Three classifier baselines using same rules | src/m2/shared_classifier_run.py, executed notebook, protocol lock and 6 trial records |
| Best classifier random search | Table 2.4, all 30 trials and histories, seven hyperparameters; VAL winner trial 30 |
| Classifier results and examples | Table 2.1, four selected prediction files for VAL/TEST, matrices, histories, plots; hash/metrics verified |
| Semantic segmentation | src/m2/segformer_run.py, Table 2.2, histories, model, 3,669 saved TEST masks; pixel confusion recomputed |
| Mask R-CNN | src/m2/maskrcnn_run.py, Table 2.3, executed notebook, trials and figures; original AP evidence, raw COCO detector predictions and full selected checkpoint not locally available for re-evaluation |
| Matched TEST mask IoU | paired_comparison/test_iou.csv, packed Mask R-CNN union masks, examples; 3,669 IDs/means verified; renamed SegFormer comparison checkpoint identity not independently byte-bound to native export |
| Network architectures | all six diagrams, parameter counts/input/output/freeze status in PDFs; Mask R-CNN parameter count is derived, not measured from a loaded checkpoint |
| Accuracy versus cost | 120 classifier configurations in all_configuration_accuracy_cost.csv, 84 new MS1 CPU VAL timings, 36 MS2 train+VAL times; measured scopes separated; no TEST or latency invented for unselected MS2 runs |
| Repository and reports | required src/, tests/, features/, results/, notebooks/, report/; both polished PDF reports on main (44 and 49 pages); original milestone experiment snapshots retained by annotated tags |
| Per-breed error analysis | results/m1/tables/class_top_errors.csv and class_worst_recall.csv; equivalent results/m2/tables files; full-size ViT and mRMR-100 confusion matrices |
| Supplemental semantic figures | results/m2/figures/segformer_native_predictions.png and segformer_train_trimap.png; stored native TEST predictions, original photos and merged binary truth; original three-class TEST trimaps are not part of the retained export |
| Cross-milestone analysis | results/m2/tables/cross_milestone_accuracy.csv and figures/cross_milestone_accuracy.png, derived from the saved TEST confusion matrices |
| Short demo | notebooks/00_Demonstration_M1_Table_1_4.ipynb reruns three actual mRMR rows on CPU |
| External weights | models/README.md; four shared checkpoint SHA-256 values; some >100 MiB, preserved in original evidence archive; Mask R-CNN best.pt should be retained from team Drive |

## Release rules
The synchronized classification run, validation-selected trial 30 and final tables are the canonical results. Historical notebook outputs are retained for provenance. Contributions reflect the final responsibility allocation. Local CPU checks verify the stored evidence; the descriptor tests require OpenCV. GPU source ports were syntax-checked and the executed notebooks retain training evidence.
