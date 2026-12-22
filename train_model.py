
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


# 1. Project paths
DATA_PATH = Path("data/StudentPerformanceFactors.csv")
MODEL_PATH = Path("model/student_model.pkl")

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# 2. Load dataset
print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# 3. Select target and features
TARGET = "Exam_Score"

if TARGET not in df.columns:
    raise ValueError("Exam_Score column not found!")

df = df.dropna(subset=[TARGET])

X = df.drop(columns=[TARGET])
y = pd.to_numeric(df[TARGET], errors="coerce")

valid_rows = y.notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows]


# 4. Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["int64", "float64"]
).columns.tolist()

print("Numerical features:", numeric_features)
print("Categorical features:", categorical_features)


# 5. Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# 6. Create Machine Learning model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1
    ))
])


# 7. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# 8. Train model
print("\nTraining Machine Learning model...")

model.fit(X_train, y_train)

print("Model training completed!")


# 9. Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = mean_squared_error(
    y_test, predictions
) ** 0.5

r2 = r2_score(y_test, predictions)

print("\n----- MODEL EVALUATION -----")

print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))


# 10. Save trained model
model_data = {
    "pipeline": model,
    "features": X.columns.tolist(),
    "target": TARGET
}

joblib.dump(model_data, MODEL_PATH)

print("\nModel saved successfully!")
print("Location:", MODEL_PATH)

print("\nPROJECT TRAINING COMPLETED!")
