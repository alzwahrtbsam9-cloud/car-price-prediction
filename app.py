import datetime
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor


# ============================================================
# 1. Load Data
# ============================================================

df = pd.read_csv("cars_data_clean.csv")

cols = [
    "myear",
    "km",
    "body",
    "transmission",
    "fuel",
    "oem",
    "model",
    "listed_price"
]

df = df[cols].copy()


# ============================================================
# 2. Basic Data Cleaning
# ============================================================

df = df.dropna()

# Remove unrealistic values
df = df[
    (df["listed_price"] >= 50000) &
    (df["listed_price"] <= 3000000)
]

df = df[
    (df["km"] > 1000) &
    (df["km"] <= 250000)
]


# ============================================================
# 3. Feature Engineering
# ============================================================

current_year = datetime.datetime.now().year

df["car_age"] = current_year - df["myear"]

df["km_per_year"] = df["km"] / (df["car_age"] + 1)

df = df.drop("myear", axis=1)


# ============================================================
# 4. Target Transformation
# ============================================================

INR_TO_USD = 0.012

df["price_usd"] = df["listed_price"] * INR_TO_USD

df["price_log"] = np.log1p(df["price_usd"])

df = df.drop(
    ["listed_price", "price_usd"],
    axis=1
)


# ============================================================
# 5. Features & Target
# ============================================================

X = df.drop("price_log", axis=1)

y = df["price_log"]


# ============================================================
# 6. Train / Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ============================================================
# 7. Define Feature Types
# ============================================================

numeric_features = [
    "km",
    "car_age",
    "km_per_year"
]

categorical_features = [
    "body",
    "transmission",
    "fuel",
    "oem",
    "model"
]


# ============================================================
# 8. Preprocessing Pipeline
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================================
# 9. XGBoost Model
# ============================================================

model = XGBRegressor(
    n_estimators=400,
    learning_rate=0.03,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    objective="reg:squarederror"
)


# ============================================================
# 10. Complete ML Pipeline
# ============================================================

pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            model
        )
    ]
)


# ============================================================
# 11. Cross Validation
# ============================================================

cv_results = cross_validate(
    pipeline,
    X_train,
    y_train,
    cv=5,
    scoring={
        "r2": "r2",
        "mae": "neg_mean_absolute_error"
    },
    return_train_score=False
)


cv_r2_mean = cv_results["test_r2"].mean()
cv_r2_std = cv_results["test_r2"].std()

cv_mae_mean = -cv_results["test_mae"].mean()


print("\n--- CROSS VALIDATION RESULTS ---")

print(
    f"CV R2 Mean: {cv_r2_mean:.4f}"
)

print(
    f"CV R2 Std: {cv_r2_std:.4f}"
)

print(
    f"CV MAE: {cv_mae_mean:.4f}"
)


# ============================================================
# 12. Train Final Model
# ============================================================

pipeline.fit(
    X_train,
    y_train
)


# ============================================================
# 13. Test Set Evaluation
# ============================================================

y_pred_log = pipeline.predict(X_test)


# Convert predictions back from log scale
y_pred_usd = np.expm1(y_pred_log)

y_test_usd = np.expm1(y_test)


r2 = r2_score(
    y_test_usd,
    y_pred_usd
)

mae = mean_absolute_error(
    y_test_usd,
    y_pred_usd
)


print("\n--- FINAL TEST RESULTS ---")

print(
    f"R2 Score: {r2:.4f}"
)

print(
    f"Mean Absolute Error: ${mae:,.2f}"
)


# ============================================================
# 14. Save Complete Pipeline
# ============================================================

joblib.dump(
    pipeline,
    "car_price_model.pkl"
)

print(
    "\nModel saved as: car_price_model.pkl"
)


# ============================================================
# 15. Sample Prediction
# ============================================================

sample_car = pd.DataFrame(
    [{
        "km": 50000,
        "car_age": current_year - 2018,
        "km_per_year": 50000 / (
            (current_year - 2018) + 1
        ),
        "body": "sedan",
        "transmission": "manual",
        "fuel": "petrol",
        "oem": "toyota",
        "model": "corolla"
    }]
)


predicted_log = pipeline.predict(
    sample_car
)[0]


predicted_usd = np.expm1(
    predicted_log
)


print("\n--- NEW CAR PREDICTION ---")

print(
    f"Predicted Price: ${predicted_usd:,.2f} USD"
)
