# Data

The dataset is **not** committed to this repository. It is 61 MB and it is redistributed by
its own authors under their terms, so the project downloads it instead.

## Get it

```bash
python scripts/download_data.py
```

The script fetches the official UCI archive and unpacks it to `data/UCI HAR Dataset/`, keeping the
directory layout the code expects:

```
data/UCI HAR Dataset/
├── train/
│   ├── X_train.txt          # 7352 x 561 published features
│   ├── y_train.txt          # activity id 1..6
│   ├── subject_train.txt    # volunteer id
│   └── Inertial Signals/    # the 9 raw 128-sample channels
├── test/
│   ├── X_test.txt           # 2947 x 561
│   ├── y_test.txt
│   ├── subject_test.txt
│   └── Inertial Signals/
├── features.txt             # names of the 561 columns
└── activity_labels.txt      # id -> activity name
```

If the download is blocked, get the archive yourself from the UCI page and unpack it to the same
path. `src/data_loader.py` reads `X_train.txt` (or `X_train.txt.gz` if that is what you have) and
validates the split before anything else runs: it refuses to continue if a volunteer appears in
both sides.

## Source and citation

- UCI Machine Learning Repository, dataset 240, *Human Activity Recognition Using Smartphones*.
  https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
- Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra, Jorge L. Reyes-Ortiz.
  *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* ESANN 2013.

## Facts checked by the code, not assumed

- 7352 training windows from 21 volunteers, 2947 test windows from 9 different volunteers, no overlap.
- 128 samples per window, 2.56 s at 50 Hz with 50% overlap.
- No missing or infinite values. 21 of the 561 columns are exact duplicates of another column.
- 6 activities: walking, walking upstairs, walking downstairs, sitting, standing, laying.
