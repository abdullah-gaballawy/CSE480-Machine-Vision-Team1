# CSE480 — Abdullah final completion package
26 December 2026 | Oxford-IIIT Pet | Milestones 1 and 2

This package closes the available Abdullah-specific integration and documentation tasks without retraining any neural network. It is a new copy of the two notebooks; the original files have not been overwritten.

## Start here
1. Extract the ZIP and open the Abdullah_Final_Completion folder.
2. For Milestone 1, open **CSE480_Abdullah_ViT_mRMR_Final.ipynb**, jump to **Chapter 13**, and run its two code cells only. The original chapters are preserved as historical GPU/teaching evidence.
3. For Milestone 2, open **CSE480_MS2_Swin_Classification_Final.ipynb**, jump to **Section 14** and run its single code cell. Do not run the original training or locked TEST switches simply to reproduce the report tables.
4. If using Colab, upload/extract the ZIP, launch the notebook and set ROOT in the final section to the extracted directory if the current working directory differs.
5. Alternatively, run locally from the package folder:

    python -m pip install -r requirements.txt
    python verify_abdullah.py --export-features

A CPU suffices. The expected results are already embedded in both notebooks and saved in outputs/. Model weights, raw images and external services are not needed for this cache-based replay.

## Deliverables
- Two updated notebooks, with original code cells and historical outputs preserved.
- verify_abdullah.py: ID/label/hash checks; real ViT and mRMR replay using NumPy k-NN; report table generation.
- evidence/: copied real ViT feature caches, locked split CSVs, global feature dictionary, team mRMR indices/metadata, original M1 and M2 tables.
- outputs/abdullah_verified_mrmr.csv: exact reproduction of reported VAL/TEST accuracy and macro-F1 for four configurations.
- outputs/verified_mrmr_accuracy.png and TEST confusion matrices.
- outputs/generated_features/: real aligned X_train/val/test, labels, IDs and selected subsets for k=20,50,100.
- outputs/table_1_5_cost_completed.csv and extraction_times_completed.json: extraction costs with explicit measured/estimated status and hardware provenance.
- outputs/table_2_1_classifiers_official.csv: official shared-run classifier results (including tuned Trial 15).
- outputs/swin_individual_vs_shared.csv: distinct original individual and official team results; timing boundaries are not interchangeable.
- outputs/table_2_4_selected_trial.csv and verification_log.txt.
- MANIFEST.sha256: content digests.

## Verification results
- All 7,349 cached examples, IDs, labels, split SHA-256 hashes and disjoint membership checked.
- All mRMR ranking columns map to the original ViT dimensions using the actual 4,751-column dictionary.
- The four reported VAL/TEST accuracies and macro-F1 scores reproduced within 1e-10. The ViT and k=100 TEST confusion matrices match the team arrays exactly.
- The official classifier table has three baseline models, the MS1 K-NN reference and tuned ConvNeXt; six baseline trials and 30 random trials are checked. The winner among the three baseline models is ConvNeXt-Tiny, selected on VAL. Trial 15 is the random-search winner and only trial carrying TEST metrics.
- All 48 cost-table rows contain extraction values. The original measured fields are preserved.

## Scope and remaining dependencies
- The original mRMR ranking is from the supplied team metadata and saved indices; its reported fit times and TRAIN-only protocol were not independently re-fit or verified on ALL. Full ALL matrices (and the exact team MS1 implementation) remain outstanding from Youssef.
- ViT's 11.32335 ms/image is the weighted average from original T4 logs, not a new GPU measurement. ALL's 22.85005 ms/image is an arithmetic sum of component measurements from different runtimes/hardware, not an end-to-end measurement. mRMR rows conservatively include full ALL extraction; the alternative ViT-only estimate is separately identified because every selected feature is from ViT.
- No new Swin TEST inference, classifier training, or SegFormer training was performed. The official Swin results belong to the distinct team shared-protocol run. The original individual Swin run was validation only. The already completed SegFormer notebook and weights are unchanged, and are not duplicated here.
- Team submission/repository, final milestone PDFs, architecture diagrams, and other members' missing evidence are outside this personal completion package.

The source tables and caches are copied from the user-provided project artifacts; the new output tables and verification code explicitly separate new replay evidence from previously reported measurements.
