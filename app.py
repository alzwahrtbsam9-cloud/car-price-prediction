import pandas as pd
import numpy as np
import datetime
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load data
df = pd.read_csv('cars_data_clean.csv')
cols = ['myear', 'km', 'body', 'transmission', 'fuel', 'oem', 'model', 'listed_price']
df = df[cols].dropna()

# 2. Filter Outliers
df = df[(df['listed_price'] >= 50000) & (df['listed_price'] <= 3000000)]
df = df[(df['km'] > 1000) & (df['km'] <= 250000)]

# 3. Convert Price to USD & apply Log Transformation
INR_TO_USD = 0.012
df['price_usd'] = df['listed_price'] * INR_TO_USD
df['price_log'] = np.log1p(df['price_usd'])
df = df.drop(['listed_price', 'price_usd'], axis=1)

# 4. Feature Engineering
current_year = datetime.datetime.now().year
df['car_age'] = current_year - df['myear']
df['km_per_year'] = df['km'] / (df['car_age'] + 1)
df = df.drop('myear', axis=1)

# Group rare models into 'Other' to keep feature space manageable
top_models = df['model'].value_counts().nlargest(50).index
df['model'] = df['model'].apply(lambda x: x if x in top_models else 'Other')

# 5. One-Hot Encoding
df_encoded = pd.get_dummies(df, drop_first=True)

# 6. Features & Target
X = df_encoded.drop('price_log', axis=1)
y = df_encoded['price_log']

# 7. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 8. Train Optimized XGBoost Model
model = XGBRegressor(
    n_estimators=400,
    learning_rate=0.03,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train)

# 9. Evaluation (Reverse log scale back to original USD for accurate MAE)
y_pred_log = model.predict(X_test)
y_pred_usd = np.expm1(y_pred_log)
y_test_usd = np.expm1(y_test)

print("--- FINAL OPTIMIZED MODEL RESULTS (USD) ---")
print("R2 Score (Accuracy):", round(r2_score(y_test_usd, y_pred_usd), 4))
print("Mean Absolute Error (MAE):", round(mean_absolute_error(y_test_usd, y_pred_usd), 2), "USD")

# 10. Sample Prediction
sample_car = pd.DataFrame([{
    'km': 50000,
    'car_age': current_year - 2018,
    'km_per_year': 50000 / ((current_year - 2018) + 1),
    'body_sedan': True,
    'transmission_manual': False,
    'fuel_petrol': True,
    'oem_toyota': True
}])

sample_car = sample_car.reindex(columns=X.columns, fill_value=False)
predicted_log = model.predict(sample_car)[0]
predicted_usd = np.expm1(predicted_log)

print("\n--- NEW CAR PREDICTION ---")
print(f"Predicted Price: ${predicted_usd:,.2f} USD")