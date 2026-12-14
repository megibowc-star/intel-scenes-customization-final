# Data

This project uses the **Intel Image Classification** dataset (6 classes: buildings, forest, glacier, mountain, sea, street).

- Source: https://www.kaggle.com/datasets/puneet6060/intel-image-classification/data
- The images are not stored in this repo.

**On Kaggle:** click **Add Input**, search for "Intel Image Classification" and add it. The notebook finds the folders under `/kaggle/input` on its own.

**On your own computer:** download and unzip the dataset into this folder, so the class folders sit at `data/seg_train/<class>/` and `data/seg_test/<class>/`. The notebook ignores `seg_pred`.
