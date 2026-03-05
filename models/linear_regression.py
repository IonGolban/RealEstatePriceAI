import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv('../scrapper/storia_cleaned_dataset.csv')

df_columns = df[['Pret', 'Suprafata', 'Nr_camere', 'Etaj', 'Incalzire',
                  'Tip_proprietate', 'Tip_vanzator', 'Judet_code']].copy()

y = df_columns['Pret']
X = df_columns.drop(columns=['Pret'])

print(f"Total samples: {len(df_columns)}")
print(f"\nFeatures ({len(X.columns)}): {list(X.columns)}")
print(f"\nTarget (Pret) statistics:")
print(y.describe())
print(f"\nFeature types:\n{X.dtypes}")


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTrain set size: {len(X_train)}")
print(f"Test set size:  {len(X_test)}")


model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)


print("\nModel evaluation:")

train_mae = mean_absolute_error(y_train, y_train_pred)
train_mse = mean_squared_error(y_train, y_train_pred)
train_rmse = np.sqrt(train_mse)
train_r2 = r2_score(y_train, y_train_pred)

test_mae = mean_absolute_error(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
test_rmse = np.sqrt(test_mse)
test_r2 = r2_score(y_test, y_test_pred)

metrics_df = pd.DataFrame({
    'Metric': ['MAE (€)', 'MSE (€²)', 'RMSE (€)', 'R² Score'],
    'Train': [f'{train_mae:,.2f}', f'{train_mse:,.2f}', f'{train_rmse:,.2f}', f'{train_r2:.4f}'],
    'Test':  [f'{test_mae:,.2f}', f'{test_mse:,.2f}', f'{test_rmse:,.2f}', f'{test_r2:.4f}']
})
print(metrics_df.to_string(index=False))


print("\nModel coefficients (scaled features):")
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
}).sort_values(by='Coefficient', key=abs, ascending=False)
print(coef_df.to_string(index=False))
print(f"\nIntercept: {model.intercept_:,.2f}")


results_df = pd.DataFrame({
    'Model': ['Linear Regression (improved)'],
    'MAE': [test_mae], 'MSE': [test_mse], 'RMSE': [test_rmse],
    'R2': [test_r2], 'Train_R2': [train_r2], 'Test_R2': [test_r2]
})
results_df.to_csv(os.path.join(script_dir, 'model_results.csv'), index=False)
print(f"\nResults saved to model_results.csv")


graphs_dir = os.path.join(script_dir, 'graphs')
os.makedirs(graphs_dir, exist_ok=True)
sns.set_style("whitegrid")
plt.rcParams.update({'font.size': 12, 'figure.dpi': 150})

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].scatter(y_train, y_train_pred, alpha=0.4, s=15, color='#2196F3', label='Train')
axes[0].plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect prediction')
axes[0].set_xlabel('Actual Price (€)')
axes[0].set_ylabel('Predicted Price (€)')
axes[0].set_title(f'Train Set: Actual vs Predicted\nR² = {train_r2:.4f}')
axes[0].legend()

axes[1].scatter(y_test, y_test_pred, alpha=0.4, s=15, color='#FF9800', label='Test')
axes[1].plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect prediction')
axes[1].set_xlabel('Actual Price (€)')
axes[1].set_ylabel('Predicted Price (€)')
axes[1].set_title(f'Test Set: Actual vs Predicted\nR² = {test_r2:.4f}')
axes[1].legend()

plt.suptitle('Linear Regression — Actual vs Predicted Prices', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(graphs_dir, '1_actual_vs_predicted.png'), bbox_inches='tight')
plt.close()
print("\nSaved: graphs/1_actual_vs_predicted.png")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
residuals_train = y_train - y_train_pred
residuals_test = y_test - y_test_pred

axes[0].hist(residuals_train, bins=50, color='#2196F3', alpha=0.7, edgecolor='black')
axes[0].axvline(x=0, color='red', linestyle='--', lw=2)
axes[0].set_xlabel('Residual (€)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Train Residual Distribution')

axes[1].hist(residuals_test, bins=50, color='#FF9800', alpha=0.7, edgecolor='black')
axes[1].axvline(x=0, color='red', linestyle='--', lw=2)
axes[1].set_xlabel('Residual (€)')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Test Residual Distribution')

plt.suptitle('Linear Regression — Residual Distribution', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(graphs_dir, '2_residuals_distribution.png'), bbox_inches='tight')
plt.close()
print("Saved: graphs/2_residuals_distribution.png")

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y_test_pred, residuals_test, alpha=0.4, s=15, color='#4CAF50')
ax.axhline(y=0, color='red', linestyle='--', lw=2)
ax.set_xlabel('Predicted Price (€)')
ax.set_ylabel('Residual (€)')
ax.set_title('Linear Regression — Residuals vs Predicted (Test Set)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(graphs_dir, '3_residuals_vs_predicted.png'), bbox_inches='tight')
plt.close()
print("Saved: graphs/3_residuals_vs_predicted.png")

fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#4CAF50' if c > 0 else '#F44336' for c in coef_df['Coefficient']]
ax.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors, edgecolor='black')
ax.set_xlabel('Coefficient Value')
ax.set_title('Linear Regression — Feature Coefficients (Scaled)', fontsize=14, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='-', lw=0.8)
plt.tight_layout()
plt.savefig(os.path.join(graphs_dir, '4_feature_coefficients.png'), bbox_inches='tight')
plt.close()
print("Saved: graphs/4_feature_coefficients.png")

fig, ax = plt.subplots(figsize=(14, 6))
comparison_df = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_test_pred
}).sort_values(by='Actual').reset_index(drop=True)

ax.plot(comparison_df.index, comparison_df['Actual'], label='Actual Price', color='#2196F3', alpha=0.8, lw=1.5)
ax.plot(comparison_df.index, comparison_df['Predicted'], label='Predicted Price', color='#F44336', alpha=0.8, lw=1.5)
ax.fill_between(comparison_df.index,
                comparison_df['Actual'], comparison_df['Predicted'],
                alpha=0.15, color='gray', label='Error')
ax.set_xlabel('Sample Index (sorted by actual price)')
ax.set_ylabel('Price (€)')
ax.set_title('Linear Regression — Predicted vs Actual (Sorted)', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(graphs_dir, '5_predicted_vs_actual_sorted.png'), bbox_inches='tight')
plt.close()
print("Saved: graphs/5_predicted_vs_actual_sorted.png")

print("\nDone. Graphs saved in graphs/")
