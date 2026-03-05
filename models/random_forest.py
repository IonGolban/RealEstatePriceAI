from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
import os
from sklearn.model_selection import train_test_split as tts

path_dataset = '../scrapper/storia_cleaned_dataset.csv'
df = pd.read_csv(path_dataset)
#print(df)
df_columns = df[['Pret', 'Suprafata', 'Nr_camere', 'Etaj', 'Incalzire', 'Tip_proprietate', 'Tip_vanzator', 'Judet_code']]

y = df_columns['Pret']
X = df_columns.drop(columns=['Pret'])

percent_train_val, percent_test = 0.9, 0.1
from sklearn.model_selection import train_test_split as tts
print(len(X))

def separate_samples(samples, labels, percent_train_val, percent_test):
  X_train_val, X_test, y_train_val, y_test = tts(samples, labels, test_size=percent_test, random_state=42)
  return X_train_val, y_train_val, X_test, y_test

X_train_val, y_train_val, X_test, y_test = separate_samples(X, y, percent_train_val, percent_test)
print(len(X_train_val))
print(len(X_test))

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error as MAE, mean_squared_error as MSE, r2_score as R2
from sklearn.model_selection import GridSearchCV
import numpy as np
model_random_forest = RandomForestRegressor(random_state=42)

params_for_tuning = {'n_estimators': [500, 600, 700],
                     'max_depth': [None, 20, 30, 50],
                     'min_samples_split': [2, 3, 4, 6, 8],
                      'min_samples_leaf': [1, 2, 3],
                     'max_features':[None, 2, 3]}

# params_for_tuning = {'n_estimators': [600],
#                      'max_depth': [None],
#                      'min_samples_split': [2],
#                       'min_samples_leaf': [1],
#                      'max_features':[2]}

grid = GridSearchCV(model_random_forest, params_for_tuning, cv=5, scoring='neg_mean_absolute_error', verbose=1, n_jobs=-1)
grid.fit(X_train_val, y_train_val)
print("Best result is obstain for the following parameter values:", grid.best_params_)

chosen_model = grid.best_estimator_

test_results = chosen_model.predict(X_test)
print("Test MAE:", MAE(y_test, test_results))
print("Test RMSE:", np.sqrt(MSE(y_test, test_results)))
print("Test R²:", R2(y_test, test_results))

import matplotlib.pyplot as plt

plt.figure()
plt.scatter(y_test, test_results)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()])
plt.xlabel("Actual Price (10^6 €)")
plt.ylabel("Predicted Price (10^6 €)")
plt.title("Random Forest: Prediction vs Ground Truth")
# plt.ticklabel_format(style='plain', axis='both')
plt.show()

import pandas as pd

importances = chosen_model.feature_importances_
features = X_train_val.columns

plt.figure()
plt.barh(features, importances)
plt.xlabel("Importance")
plt.title("Feature Importance - Random Forest")
plt.show()

from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

tree = chosen_model.estimators_[0]

plt.figure(figsize=(12,8))
plot_tree(tree, filled=True, feature_names=X.columns)
plt.show()
