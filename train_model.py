import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = os.path.join("datasets", "titanic", "train.csv")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {DATA_PATH}\n"
        "Simpan file train.csv ke folder datasets/titanic/."
    )

df = pd.read_csv(DATA_PATH)

fitur = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X = df[fitur]
y = df["Survived"]

prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"),
     ["Pclass", "Age", "SibSp", "Parch", "Fare"]),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore"))
    ]), ["Sex", "Embarked"])
])

model = Pipeline([
    ("prep", prep),
    ("rf", RandomForestClassifier(
        n_estimators=300, max_depth=6, random_state=42
    ))
])

akurasi = cross_val_score(model, X, y, cv=5).mean()
print("Akurasi CV 5-fold:", round(akurasi, 3))

model.fit(X, y)
joblib.dump(model, "model_titanic.joblib")
print("Model berhasil disimpan sebagai model_titanic.joblib")

contoh = pd.DataFrame([
    {"Pclass": 1, "Sex": "female", "Age": 29, "SibSp": 0,
     "Parch": 0, "Fare": 80.0, "Embarked": "C"},
    {"Pclass": 3, "Sex": "male", "Age": 25, "SibSp": 0,
     "Parch": 0, "Fare": 7.25, "Embarked": "S"}
])
print("Peluang selamat:", model.predict_proba(contoh)[:, 1].round(3))
