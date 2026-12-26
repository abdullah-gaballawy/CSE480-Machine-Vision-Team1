# Model artifacts

SegFormer config, preprocessing metadata, safetensors and best checkpoint are stored here. Four final shared-classifier checkpoints are stored externally in the original CSE480_Youssef_MS2_Final_Evidence.zip (419.5 MiB) at final_report/<selection>/checkpoint.pt; some exceed GitHub's 100 MiB per-file limit. Exact SHA-256 values are in classifier_checkpoint_manifest.json. Extract to models/classifiers/<selection>/checkpoint.pt if performing independent inference.

Mask R-CNN final LR 0.005 epoch 10 best.pt is referenced in the executed notebook and historical Drive run directory but not present in this local source set. Retain it separately in models/maskrcnn/best.pt. The AP table, histories, per-image IoU, packed union masks and figures are committed.

No weights are needed for CPU evidence checks or the demo. Use an authorized private external artifact store or Git LFS for large model checkpoints if required.
