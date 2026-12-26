# CSE480 Machine Vision — Team 1

**Oxford-IIIT Pet | Fall 2026 | Ain Shams University, Faculty of Engineering**

Final integrated release for Milestone 1 (feature engineering and nearest-neighbour classification) and Milestone 2 (advanced classification, semantic and instance segmentation).

## Results

| Model | VAL accuracy | TEST accuracy | TEST macro-F1 |
|---|---:|---:|---:|
| MS1 frozen ViT-B/16 + cosine 9-NN | 91.03% | 89.70% | 89.47% |
| MS2 ResNet-50 | 95.24% | 91.44% | 91.35% |
| MS2 ConvNeXt-Tiny | 96.33% | 93.51% | 93.36% |
| MS2 Swin-Tiny | 94.29% | 91.33% | 91.20% |
| Tuned ConvNeXt-Tiny (trial 30) | 97.15% | 94.22% | 94.12% |

SegFormer TEST mIoU 81.03%, pixel accuracy 93.52%. Mask R-CNN TEST box AP 79.86%, mask AP 82.80% (0.5:0.95). Paired mean image foreground IoU: semantic 91.41%, Mask R-CNN 89.95% (native resolution, merged border).

## Layout

- **src/**: custom preprocessing and features, SIFT/BoVW, ViT/mRMR, NumPy NN, shared training and semantic/instance code, CPU evidence verifier.
- **tests/**: split, feature, replay, and optional OpenCV extraction tests.
- **features/**: all original cached matrices; 4,751-column feature dictionary, labels/IDs, selected mRMR matrices and indices.
- **splits/**: fixed CSVs (2,944 TRAIN, 736 VAL, 3,669 TEST).
- **results/**: all report CSVs, figures, confusion matrices, histories, per-image evidence.
- **notebooks/**: actual short CPU demo and original/supplemental executed notebooks; historical path-dependent notebooks are retained as evidence, not a canonical Run All sequence.
- **report/**: two separate final milestone PDFs.
- **models/**: SegFormer export and external weights manifest.
- **docs/**: [requirements](docs/REQUIREMENTS.md), [contributions](docs/CONTRIBUTIONS.md), historical provenance.

## Quick CPU demonstration

From repository root, install NumPy (or all dependencies from requirements.txt):

    python -m pip install numpy
    python -m src.m1.evaluate
    python -m src.m2.verify
    python -m unittest discover -s tests -v

Open [Demonstration Notebook](notebooks/00_Demonstration_M1_Table_1_4.ipynb). It reproduces all three Table 1.4 rows from real cached features without downloading data or a GPU. Full replay: python -m src.m1.evaluate --full. Replays freeze recorded settings; no TEST-based choices.

## Optional original-image / GPU run

Download the official Oxford-IIIT Pet dataset into data_pets/oxford-iiit-pet/{images,annotations}; do not regenerate the split CSVs. For feature extraction, install requirements.txt and run:

    python -m src.m1.extract --data-root data_pets --out runs/features_reconstruction --vit

Optional --refit-vocab --refit-mrmr fits on TRAIN and selects vocabulary on VAL; this is a separate reconstruction, not a replacement for final caches.

For classification, use the final executed Kaggle notebook notebooks/m2/01_shared_classifier_executed.ipynb or run python -m src.m2.shared_classifier_run from the root on CUDA. It embeds exact CSV bytes and saves/resumes epoch checkpoints. Enable internet for official data and ImageNet weights. It is the canonical synchronized classifier run.

For local segmentation source ports with a matching torch/torchvision CUDA environment and requirements-gpu.txt, run explicitly:

    python -m src.m2.segformer_run --root . --data-root data_pets --train --test
    python -m src.m2.maskrcnn_run --root . --data-root data_pets --train --test

Original executed GPU notebooks retain the actual evidence; local ports are syntax-checked and not GPU-retrained. [Model artifact instructions](models/README.md).

## Evidence and limitations

Final classification replaces contradictory earlier shared tables and Trial 15. Only the new locked Trial 30 and synchronized baselines are canonical. See docs/REQUIREMENTS.md. Different timing boundaries/hardware are labeled; no invented TEST scores/costs for unselected configurations. Original Mask R-CNN AP is recorded executed evidence; raw COCO detections/selected full checkpoint were not locally available for independent AP rerun. The paired comparison uses a renamed SegFormer checkpoint whose identity is not byte-confirmed against native export. Historical completion notes remain for provenance.

Oxford-IIIT Pet: Parkhi, Vedaldi, Zisserman and Jawahar, Cats and Dogs, CVPR 2012. https://www.robots.ox.ac.uk/~vgg/data/pets/. Preserve CC BY-SA 4.0 attribution and applicable licensing for dataset images and derived plots; original image copyrights remain with their respective owners. Full raw images not committed.

## Git tags
- m1-final: MS1 code, split/cache, results, demo and PDF.
- m2-final: integrated final M1 + M2 release, both PDFs and synchronized classifier evidence.

Student IDs are included as provided by Team 1. Prefer a private repository unless course rules specify public visibility.
