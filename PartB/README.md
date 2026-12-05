# Part B — Classical Machine Learning for Flower Recognition

This module implements an end-to-end **Classical Machine Learning** pipeline for 5-class flower image classification, comparing supervised classifiers (**Logistic Regression** and **K-Nearest Neighbors**), unsupervised clustering (**K-Means**), and a **NumPy-only Softmax Logistic Regression** implementation from scratch (Bonus), along with saved artifacts for the interactive **Streamlit GUI**.

---

## 1. Dataset Overview

- **Source:** [Flowers Recognition on Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)
- **Classes (5):** `daisy`, `dandelion`, `rose`, `sunflower`, `tulip`
- **Data Cleaning:**
  - Initial images: **4,317**
  - Corrupted images removed (`PIL.Image.verify`): **0**
  - Exact byte-identical duplicates removed (`SHA-256`): **6**
  - Final unique images: **4,311**

| Class | Unique Images | Proportion |
| :--- | :---: | :---: |
| `daisy` | 764 | 17.7% |
| `dandelion` | 1,052 | 24.4% |
| `rose` | 784 | 18.2% |
| `sunflower` | 731 | 17.0% |
| `tulip` | 980 | 22.7% |
| **Total** | **4,311** | **100.0%** |

- **Class Balance:** Mild imbalance (`max / min = 1.44`), handled via stratified splitting and evaluated using **Macro F1-score** alongside accuracy.

---

## 2. Pipeline & Methodology

1. **Preprocessing:**
   - Convert images to `RGB`.
   - **Center-square crop** to preserve petal aspect ratio across varying original dimensions and reduce background clutter.
   - Resize to **`128 × 128`** using Lanczos resampling and normalize pixel values to **`[0, 1]`**.
2. **Stratified Split (`70 / 15 / 15`):**
   - **Train:** `3,017` images → expanded to **`6,034`** via **train-only horizontal flip augmentation** (no data leakage).
   - **Validation:** `647` images (used for feature selection and hyperparameter tuning).
   - **Test:** `647` images (strictly held-out for final evaluation once).
3. **Feature Engineering & Selection (Validation Set):**
   - Compared 8 representations: `Raw pixels + PCA(95%)`, `Color hist`, `Spatial color hist`, `HOG`, `Spatial color + HOG` (with/without PCA), and `Spatial color + LBP + HOG` (with/without PCA).
   - **Best Feature Set:** **Spatial Color + LBP + HOG (`2,252` features)**:
     - **Spatial HSV Color Histograms (`432` dims):** Hellinger-transformed ($\sqrt{\cdot}$) 3D HSV histograms over the full image, four quadrants, and center crop (weight `1.5×`).
     - **Multi-Scale Uniform LBP (`56` dims):** Local Binary Pattern texture histograms at `(R=1, P=8)` and `(R=2, P=16)` over the full image and center crop (weight `1.0×`).
     - **HOG (`1,764` dims):** Grayscale Histogram of Oriented Gradients with `pixels_per_cell=(16, 16)`, `cells_per_block=(2, 2)`, `L2-Hys` normalization (weight `1.0×`).
   - Each feature block is **L2-normalized** before concatenation so high-dimensional HOG does not dominate color and texture cues, followed by `StandardScaler` fit on the training set only.

---

## 3. Model Results (Held-Out Test Set — 647 Images)

| Model | Tuned Hyperparameters (Val) | Val Accuracy | Test Accuracy | Macro F1 (Test) |
| :--- | :--- | :---: | :---: | :---: |
| **Logistic Regression (scikit-learn)** | `C = 0.001`, `max_iter = 3000` | **71.87%** | **70.02%** | **0.6959** |
| **NumPy Softmax LR (Bonus, Batch GD)** | `C = 0.001`, `lr = 0.1` | 71.72% | **70.02%** | 0.6955 |
| **KNN Classifier** | `k = 9`, `metric = cosine`, `weights = uniform` | 66.46% | 62.29% | 0.6108 |
| **K-Means (Mapped)** | `n_clusters = 20`, `init = k-means++` | 41.58% *(47.45% tuning)* | 42.19% | 0.4069 |

### Key Takeaways
- **Best Performer:** Regularized **Logistic Regression (`C = 0.001`)** achieved **70.02%** test accuracy and **0.6959** Macro F1, generalizing cleanly from validation (`71.87%`).
- **Bonus Verification:** The NumPy-only Softmax Logistic Regression converged in `585` iterations (`final_loss = 0.7242`), matching scikit-learn's exact test accuracy (**70.02%**) with **99.69% prediction agreement** (`645 / 647` test images).
- **KNN Metric Impact:** **Cosine distance** outperformed Manhattan (`55.02%`) and Euclidean (`51.31%`) by over 11 percentage points on validation due to the high-dimensional, block L2-normalized feature space.
- **K-Means (Unsupervised):** Mapping `K = 20` clusters to majority training labels covered all `5 / 5` classes and reached `42.19%` test accuracy (`Silhouette = -0.0333`), illustrating the gap between unsupervised geometric grouping and supervised decision boundaries.
- **Error Analysis:** `sunflower` was the easiest class (`F1 = 0.789` in LR), while `daisy → dandelion` was the most frequent confusion across all models (`27` images in LR, `36` in KNN, `42` in K-Means).

---

## 4. Folder Structure

```text
PartB/
├── PartB_Classical_ML_Flowers.ipynb   # Full training, tuning, evaluation & bonus notebook
├── README.md                          # Module documentation
└── models/                            # Saved compressed joblib artifacts for GUI inference
    ├── part_b_preprocess.joblib       # Scaler, classes, img_size, feature config
    ├── part_b_lr.joblib               # Trained Logistic Regression model
    ├── part_b_knn.joblib              # Trained KNN model (compressed)
    └── part_b_kmeans.joblib           # Trained K-Means model + cluster_to_label mapping
```

---

## 5. How to Run

### Training Notebook (Google Colab / Jupyter)
1. Upload the Kaggle dataset zip (`flowers-recognition`) to the working directory (or Colab Files panel).
2. Run `PartB_Classical_ML_Flowers.ipynb` top-to-bottom.
3. Section 10 exports all four `.joblib` artifacts into `models/` and packages `part_b_models.zip`.

### Streamlit GUI
Ensure the four `.joblib` files are placed inside the `models/` directory next to the Streamlit app, then run:

```bash
pip install streamlit joblib numpy pandas pillow scikit-learn scikit-image
streamlit run app.py
```