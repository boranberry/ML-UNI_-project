# Run this cell in the same Google Colab session after notebook Cell 32.
# It packages the model files already created by the notebook; it does not retrain them.

import os
import shutil
from google.colab import files

required = [
    "part_b_preprocess.joblib",
    "part_b_lr.joblib",
    "part_b_knn.joblib",
    "part_b_kmeans.joblib",
]

missing = [name for name in required if not os.path.isfile(os.path.join("models", name))]
if missing:
    raise FileNotFoundError(
        "Missing files in models/: " + ", ".join(missing) +
        ". Run notebook Cell 32 first."
    )

shutil.make_archive("part_b_models", "zip", "models")
files.download("part_b_models.zip")
