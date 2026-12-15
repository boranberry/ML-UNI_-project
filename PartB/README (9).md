# Machine Learning Course Project

A classical machine learning project with three parts, each on a different type of data, plus a Streamlit GUI to try the trained models:

| Part | Task | Data | Best model |
| --- | --- | --- | --- |
| **A** | Regression: car price prediction | Tabular | KNN Regressor |
| **B** | Multi-class image classification: flower type | Images | Logistic Regression |
| **C** | Multi-class text classification: Arabic news category | Arabic text | Linear SVM |

---

## Run the app

```bash
streamlit run app.py
```

---

## Datasets

| Part | Dataset | Link |
| --- | --- | --- |
| A | Car Price Prediction Challenge | https://www.kaggle.com/datasets/deepcontractor/car-price-prediction-challenge |
| B | Flowers Recognition | https://www.kaggle.com/datasets/alxmamaev/flowers-recognition |
| C | SANAD (Arabic news articles) | https://huggingface.co/datasets/Mouwiya/SANAD |

---

## Part A: Car Price Prediction (Regression)

**Data.** 19,237 raw rows and 18 columns. After removing duplicates and outliers, 14,381 cars remain. Split 60 / 20 / 20 (train / validation / test) with `random_state=42`.

**Preprocessing.**
- Dropped the ID column and duplicate rows.
- Converted `Levy` and `Mileage` to numbers, and created a binary `Turbo` feature from the engine volume.
- Replaced production year with `Age`.
- Filtered unrealistic prices, mileage, age and engine volume.
- Grouped rare manufacturers as `OTHER` and one-hot encoded the categorical columns.
- Filled missing values with training-set medians and scaled numeric columns with `StandardScaler` (fitted on the training set only).
- **Final feature dimension: 68.**

**Models.** Linear Regression (also with a log-transformed target), KNN Regressor (k and weights tuned on the validation set: `k=7`, `weights=distance`), and a Voting ensemble.

**Test results.**

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| Linear Regression | 8,445.59 | 12,083.34 | 0.4329 |
| Linear Regression (log target) | 7,965.39 | 12,519.66 | 0.3912 |
| **KNN (k=7, distance)** | **5,666.97** | **9,772.14** | **0.6291** |

KNN is clearly better, likely because price does not depend linearly on the features. The largest errors are on expensive cars, where there are few training examples.

---

## Part B: Flower Image Classification

**Data.** 4,317 images in 5 classes (daisy, dandelion, rose, sunflower, tulip). After removing duplicates and conflicting images, 4,311 remain. Stratified split 70 / 15 / 15 with `random_state=42`.

**Preprocessing.** Center-crop to a square, resize to 128 × 128, normalize to [0, 1], and augment the training set only with a horizontal flip.

**Feature extraction.** Four feature sets were compared (raw pixels + PCA, spatial color histogram, HOG, and a combination). The best was **Spatial color + LBP + HOG** with **2,252 features**.

**Models.**
- Logistic Regression (`C=0.001`)
- KNN (`k=9`, cosine distance)
- K-Means (unsupervised, `K=50` clusters on 50 PCA components, clusters mapped to labels by majority vote)
- Bonus: Softmax Logistic Regression implemented from scratch with NumPy

**Test results.**

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| **Logistic Regression** | **0.7002** | **0.6959** |
| KNN | 0.6229 | 0.6108 |
| K-Means | 0.4853 | 0.4773 |

The most common mistake for all models is daisy predicted as dandelion. K-Means has the weakest result because it never sees the labels.

---

## Part C: Arabic News Text Classification

**Data.** SANAD, 45,500 articles in 7 balanced classes (Culture, Finance, Medical, Politics, Religion, Sports, Tech). After removing duplicates, 45,485 remain. Stratified split 70 / 15 / 15 with `random_state=42`.

**Preprocessing.** Arabic-specific cleaning: removing URLs, emails, HTML, diacritics, tatweel, digits, Latin letters and punctuation; normalizing alef and alef maqsura; removing stopwords; and optional Snowball stemming. Three variants were compared (with stopwords, without stemming, with stemming).

**Feature extraction.** TF-IDF on word unigrams and bigrams (`max_features=50,000`, `min_df=3`, `sublinear_tf=True`).

**Models.** Logistic Regression and Linear SVM. The regularization strength `C` was chosen with 5-fold stratified cross-validation on the training portion (macro-F1), and the validation set was kept as an independent check.

**Final model.** Linear SVM with stemming, `C=1`, retrained on train + validation.

| Metric | Test value |
| --- | --- |
| Accuracy | **0.9843** |
| Macro F1 | **0.9843** |

The most frequent confusion is between Culture and Religion, which share a lot of vocabulary. Sports is the easiest class.

---

## Notes and limitations

- Part A: model name and car condition are not used, which probably limits R². The price cap and rare-manufacturer grouping were computed before splitting, a small source of information leakage.
- Part B: the test set is small (647 images), so accuracy is uncertain by about ±3.5 points. Only exact duplicate images were removed, and the features are hand-crafted rather than learned.
- Part C: the articles come from a limited set of news sources, so the model may not generalize to other writing styles.
