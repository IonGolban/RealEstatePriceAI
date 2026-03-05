import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split as tts
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import numpy as np

path_csv = "../scrapper/storia_cleaned_dataset.csv"
df = pd.read_csv(path_csv)

df_columns = df[['Pret', 'Suprafata', 'Nr_camere', 'Etaj', 'Incalzire', 'Tip_proprietate', 'Tip_vanzator', 'Judet_code']].dropna()

y = df_columns['Pret']

X = df_columns.drop(columns=['Pret'])

X_train, X_test, y_train, y_test = tts(X, y, test_size=0.1, random_state=42)

model = lgb.LGBMRegressor(
    n_estimators=6000,
    learning_rate=0.25,
    num_leaves=30,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f} EUR")
print(f"MSE: {mse:.2f}")
print(f"R2 Score: {r2:.4f}")

plt.figure(figsize=(10, 6))
lgb.plot_importance(model, max_num_features=10, importance_type='split', ax=plt.gca())
plt.title("Feature Importance (Number of splits based on each column)")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()

plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_pred, color='teal')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Correlation between Actual and Predicted Prices")
plt.show()
