# Part B — Flower Recognition Streamlit App

A Streamlit interface for the Flowers Recognition classical ML project.

## Included trained models

The four trained artifacts are included in `models/`:

- `part_b_preprocess.joblib`
- `part_b_lr.joblib`
- `part_b_knn.joblib`
- `part_b_kmeans.joblib`

The app uses the saved preprocessing pipeline and trained models from the notebook. It does not retrain models when a user uploads an image.

## Models

- Logistic Regression
- K-Nearest Neighbors
- K-Means clustering with a training-set cluster-to-label mapping

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Upload the complete project folder to a GitHub repository.
2. Create a new app in Streamlit Community Cloud.
3. Select the GitHub repository, branch, and `app.py` as the main file.
4. Deploy the app.

Keep the `models/` folder in the repository. The app requires all four `.joblib` files.

## Notes

- Inference uses the same 64 × 64 RGB image size, spatial HSV color histogram feature extraction, fitted StandardScaler, and saved models from the notebook.
- Logistic Regression and KNN display their `predict_proba` outputs.
- K-Means does not provide class probabilities. Its displayed class is derived from the saved cluster-to-label mapping.
- Scikit-learn is pinned to version 1.6.1 to match the version used to save the model artifacts.
