import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import joblib

DATASET_DIR = "dataset"
MODEL_DIR = "model"
MODEL_FILE = os.path.join(MODEL_DIR, "gesture_model.pkl")

if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

X = []
y = []
for filename in os.listdir(DATASET_DIR):
    if filename.endswith(".csv"):
        label = filename.replace(".csv", "")
        file_path = os.path.join(DATASET_DIR, filename)

        data = pd.read_csv(file_path, header=None)
        for row in data.values:
            X.append(row)
            y.append(label)

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

accuracy = knn.score(X_test, y_test)
print(f"\n Model trained with accuracy: {accuracy * 100:.2f}%")

joblib.dump(knn, MODEL_FILE)
print(f" Model saved as {MODEL_FILE}")
