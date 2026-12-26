# CSE480 — Youssef completion / release audit
26 December 2026 | Oxford-IIIT Pet

## MS1 — verified
Independent NumPy from-scratch reconstruction of the frozen final classifier evaluation, using the original Youssef raw ZIP (not included because it is already delivered). All 7,349 labels/split memberships and the actual 4,751-column concatenated matrix were validated. All 72 VAL grid rows (accuracy + macro-F1), all 18 1-NN/tuned K-NN evaluation rows, all 18 TEST confusion matrices and all three mRMR evaluations match the historical TeamSynced results. No new TEST-based selection, vocabulary refit or mRMR refit. Original raw extraction code and selector fit source are still not supplied; replay code here is a new independent reconstruction, not falsely identified as Youssef's original source.

Command: `python replay_ms1.py --raw-zip /path/to/Youssef_M1_All_Raw_Features_NPY.zip` (NumPy required). The completed CSV and verification are already included. `python report_evidence.py` builds plots with matplotlib. Both are CPU-only.

## Timing
The TeamSynced results archive and newer raw archive contain different extraction and mRMR fit timings. The original timing table remains untouched. table_1_5_timing_reconciled.csv carries both sources, measured ViT T4 log (11.323 ms/image), and distinctly identified arithmetic estimates. The newer RAW component sum ALL is 24.973 ms/image, not a jointly measured inference latency. Source hardware for newer raw CPU operation logs was not independently verified. Local replay time includes TRAIN scaling and VAL/TEST distance work as marked in the output; do not report as original team runtime.

## MS2 — BLOCKED: internal evidence mismatch
The original shared protocol source, random search (30 rows, seven hyperparameters), baseline trials, architecture metadata, and reported Table 2.1 and 2.4 are preserved. Trial 15 is recorded as the VAL-selected winner. However every supplied TEST confusion matrix disagrees with its corresponding Table 2.1 accuracy and macro-F1, despite containing 3,669 examples. The four history files also disagree with the claimed maximum VAL accuracy. This is not a rounding issue. Do not substitute matrix-derived scores for table scores or present either as final until the authoritative run is confirmed. The discrepancy evidence is in ms2_cm_verification.csv and ms2_history_verification.csv. MS2 figures and the mixed MS1/MS2 cost plot are explicitly PROVISIONAL; use only for review. The genuine prediction-vs-ground-truth figures cannot be recovered from confusion matrices alone.

Ask Youssef for the original run directory with:
- four exact selected checkpoints (ResNet-50, Swin-Tiny, baseline ConvNeXt-Tiny, tuned ConvNeXt-Tiny trial 15), or the per-image TEST prediction CSV for each with image ID, ground-truth breed, predicted breed, ideally confidence;
- validation-selected epoch/config and corresponding training history, exact original TEST metrics/confusion matrices, and timing log from the same run (including batch size, GPU, precision and boundary);
- original MS1 source/test directory used for extraction and mRMR, if required to reproduce from raw images.

Using the original matching checkpoints, rerun only inference/evaluation and generate authentic prediction examples; no 30-trial retraining is necessary if all checkpoints exist. Never choose checkpoints using TEST. If the records are genuinely unrecoverable, explicitly rerun a new shared-protocol experiment and label the new results as new, not a fabricated match.

The MS2 source and original tests are copied as supplied, not executed here. No deep neural model weights were loaded. The final shared classifiers' architectures and actual prediction examples remain a separate integration/documentation item.
