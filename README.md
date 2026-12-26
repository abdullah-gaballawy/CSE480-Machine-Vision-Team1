# CSE480 Machine Vision — Team 1

**Oxford-IIIT Pet | Fall 2026 | Ain Shams University, Faculty of Engineering**

Milestone 1 final release: feature engineering and nearest-neighbour classification.

## Final result

Frozen ViT-B/16 + cosine 9-NN: VAL accuracy 91.03%; TEST accuracy 89.70%; TEST macro-F1 89.47%.

See report/CSE480_Team1_Milestone1_Final_Report.pdf for the complete methods, evaluation, tables and figures.

## CPU demo
    python -m pip install numpy
    python -m src.m1.evaluate
    python -m src.m1.evaluate --full
    python -m unittest discover -s tests -v

Open notebooks/00_Demonstration_M1_Table_1_4.ipynb for the three Table 1.4 rows.

The repository contains locked splits, complete original cached features, feature dictionary, source modules, tests, results, and executed notebooks. Original image feature extraction requires the Oxford-IIIT Pet dataset, requirements.txt and the documented pretrained ViT model. See the full report and source module help.

Oxford-IIIT Pet: Parkhi, Vedaldi, Zisserman and Jawahar, Cats and Dogs, CVPR 2012. https://www.robots.ox.ac.uk/~vgg/data/pets/.
