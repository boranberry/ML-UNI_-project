# Machine Learning Projects

Three end-to-end projects covering regression, image classification and text classification.

| Project | Task | Best model | Test result |
|---|---|---|---|
| [Car Price Prediction](#1-car-price-prediction) | Regression | KNN Regressor | R² ≈ 0.63 |
| [Flower Recognition](#2-flower-recognition) | 5-class image classification | Logistic Regression | 70.02% accuracy |
| [Arabic News Classification](#3-arabic-news-classification) | 7-class text classification | Linear SVM + TF-IDF | 98.43% accuracy |

## Repository structure

```
.
├── CarPrice.ipynb
├── PartB_Classical_ML_Flowers.ipynb
├── Arabic_News_Classification(TextC).ipynb
├── app.py
├── requirements.txt
├── project_Report_final.docx
└── README.md
```

## GUI

The project includes a [Streamlit](https://streamlit.io) app in `app.py` that uses the trained models.

1. Run the notebooks first to generate the saved `.joblib` model files.
2. Install the dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser, by default at `http://localhost:8501`.

---

## 1. Car Price Prediction

Predicts used car prices from attributes such as manufacturer, category, mileage, engine volume and age.

**Data:** `car_price_prediction.csv` (19,237 rows). Place it next to the notebook.

**Pipeline**
1. Drop the ID column and duplicate rows.
2. Parse `Levy`, `Mileage`, `Engine volume` and `Doors`; add `Turbo` and `Age`.
3. Filter outliers (14,381 rows remain).
4. Group rare manufacturers and one-hot encode categorical features (68 features).
5. 60/20/20 split, median imputation and standard scaling.
6. Train Linear Regression (with and without a log target) and a KNN Regressor tuned on the validation set.

**Test results (60% training data)**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 8,446 | 12,083 | 0.433 |
| Linear Regression (log target) | 7,965 | 12,520 | 0.391 |
| Tuned KNN Regressor | **5,667** | **9,772** | **0.629** |

**Bonus: Voting ensemble comparison (80/20 split)**

| Model | MAE | RMSE | R² | Negative predictions |
|---|---|---|---|---|
| Linear Regression | 8,418 | 12,076 | 0.434 | 99 |
| KNN | **5,560** | **9,718** | **0.633** | 0 |
| Voting (LR + KNN) | 6,357 | 9,951 | 0.615 | 25 |

KNN alone beat the voting ensemble. The log target removed negative predictions and lowered MAE, but RMSE and R² got worse.

---

## 2. Flower Recognition

Recognizes **daisy, dandelion, rose, sunflower and tulip** using hand-crafted image features.

**Data:** [Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition), downloaded by the notebook through `kagglehub`. 4,311 images remain after deduplication.

**Pipeline**
1. Check for corrupted files and remove duplicates using SHA-256.
2. Center-crop, resize to 128×128 and normalize.
3. Stratified 70/15/15 split.
4. Augment the training set with horizontal flips.
5. Compare raw pixels + PCA, spatial color histograms, HOG, and combined color + LBP + HOG features.
6. Tune each model on the validation set.

**Test results**

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | **70.02%** | **0.696** |
| KNN (k=9, cosine) | 62.29% | 0.611 |
| K-Means (K=50, PCA=50) | 48.53% | 0.477 |


**Bonus:** Softmax Logistic Regression written from scratch in NumPy and compared with scikit-learn.

---

## 3. Arabic News Classification

Classifies Arabic news articles into **Culture, Finance, Medical, Politics, Religion, Sports and Tech**.

**Data:** [SANAD](https://huggingface.co/datasets/Mouwiya/SANAD), 45,500 articles, 6,500 per class. Place `train-00000-of-00001.parquet` next to the notebook.

**Pipeline**
1. Remove 15 duplicate rows before splitting.
2. Clean the Arabic text: remove URLs, HTML and diacritics, normalize letters, and more.
3. Stratified 70/15/15 split.
4. TF-IDF with unigrams and bigrams (up to 50,000 terms).
5. Tune `C` with 5-fold stratified cross-validation, scored by macro F1.
6. Compare three preprocessing variants: with stemming, without stemming, and keeping stopwords.

**Results**

The best setup was Linear SVM (`C=1`) on stemmed text, with 98.36% validation accuracy. Retrained on train + validation (38,662 articles), it reached on the test set (6,823 articles):

| Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|
| 98.43% | 98.43% | 98.43% | 98.43% |


