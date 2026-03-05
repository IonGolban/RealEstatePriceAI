import numpy as np
import pandas as pd 
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications import MobileNetV2, ResNet152, ResNet101, ResNet50, VGG19
from keras.applications import MobileNetV3Large
from tensorflow.keras import layers, models
import numpy as np
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import root_mean_squared_error

file_path = '../scrapper/storia_cleaned_dataset.csv'
df = pd.read_csv(file_path)

print(df.dtypes)

df['Price'] = (
    df['Price']
    .astype(str)
    .str.replace(r'[^\d.]', '', regex=True)
)

df['Price'] = pd.to_numeric(df['Price'], errors='coerce')

df['Suprafata utila'] = (
    df['Suprafață utilă']
    .astype(str)
    .str.replace(r'[^\d.]', '', regex=True)
)
df['Suprafata utila'] = pd.to_numeric(df['Suprafata utila'], errors='coerce')

print(f"Rows with Price errors: {df['Price'].isna().sum()}")

print(df[df['Price'].isna()])

df = df.dropna(subset=['Price'])
print(f"Rows with Price errors: {df['Price'].isna().sum()}")

df['Etaj_Curat'] = df['Etaj'].astype(str).str.extract(r'(\d+)').astype(float)

df.loc[df['Etaj'].astype(str).str.contains('parter', case=False, na=False), 'Etaj_Curat'] = 0

df['Etaj_Curat'] = df['Etaj_Curat'].fillna(2).astype(int)

print(df[['Etaj', 'Etaj_Curat']].head(15))

print(df['Etaj_Curat'].isna().sum())

df['Incalzire_Flag'] = np.where(df['Încălzire'] == 'fără informații', 0, 1)

df['Incalzire_Flag'] = np.where(df['Încălzire'].isna(), 0, df['Incalzire_Flag'])

print(df[['Încălzire', 'Incalzire_Flag']].head(10))

df['Tip_Proprietate_Binary'] = np.where(df['Tip proprietate'] == 'locuință nouă', 0, 1)

df['Tip_Vanzator_Binary'] = np.where(df['Tip vânzător'] == 'privat', 0, 1)

print(df[['Tip proprietate', 'Tip_Proprietate_Binary', 'Tip vânzător', 'Tip_Vanzator_Binary']].head(10))

df['Judet'] = df['Location'].str.split(',').str[-1].str.strip()

print(df['Judet'].unique())

df['Judet'] = df['Location'].str.split(',').str[-1].str.strip()

df['Judet_Code'] = df['Judet'].astype('category').cat.codes

mapping = dict(enumerate(df['Judet'].astype('category').cat.categories))
print(f"Mapping: {mapping}")

df['Numarul de camere'] = df['Numărul de camere']
df.drop(columns = ['Numărul de camere'])
print(df.head(3))

df.to_csv('storia_cleaned_data.csv', index=False)

features = ['Suprafata utila', 'Numarul de camere', 'Etaj_Curat',
            'Incalzire_Flag', 'Tip_Proprietate_Binary',
            'Tip_Vanzator_Binary', 'Judet_Code']

X = df[features]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

model_xgb = xgb.XGBRegressor(
    n_estimators=20000,
    learning_rate=0.005,
    max_depth=6,
    early_stopping_rounds=5000,
    random_state=42
)

model_xgb.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=0
)

y_pred = model_xgb.predict(X_test)

print(f"XGBoost MAE: {mean_absolute_error(y_test, y_pred):.2f} EUR")
print(f"XGBoost R2 Score: {r2_score(y_test, y_pred):.2f}")

plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', lw=2)
plt.xlabel('Actual Price (EUR)')
plt.ylabel('Predicted Price (EUR)')
plt.title('XGBoost: Actual vs Predicted Property Prices')
plt.show()

xgb.plot_importance(model_xgb)

def preprocess_image(image_path):
    try:
        img = load_img(image_path, target_size=(224, 224))
        img = img_to_array(img) / 255.0
        return img
    except:
        return np.zeros((224, 224, 3))

features_with_paths = ['Suprafata utila', 'Numarul de camere', 'Etaj_Curat',
                       'Incalzire_Flag', 'Tip_Proprietate_Binary',
                       'Tip_Vanzator_Binary', 'Judet_Code', 'Image_Path_Local']

X = df[features_with_paths]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

class ImageGenerator(tf.keras.utils.Sequence):
    def __init__(self, paths, labels, batch_size=32):
        self.paths = paths
        self.labels = labels
        self.batch_size = batch_size

    def __len__(self):
        return len(self.paths) // self.batch_size

    def __getitem__(self, idx):
        batch_paths = self.paths[idx * self.batch_size : (idx + 1) * self.batch_size]
        batch_labels = self.labels[idx * self.batch_size : (idx + 1) * self.batch_size]

        x = np.array([preprocess_image(p) for p in batch_paths])
        y = np.array(batch_labels)
        return x, y

base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False

model_b = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1, activation='linear')
])

model_b.compile(optimizer='adam', loss='mae')

base_model2 = MobileNetV3Large(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model2.trainable = False

model_b2 = models.Sequential([
    base_model2,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1, activation='linear')
])

model_b2.compile(optimizer='adam', loss='mae')

train_gen = ImageGenerator(X_train['Image_Path_Local'], y_train, batch_size=32)
val_gen = ImageGenerator(X_test['Image_Path_Local'], y_test, batch_size=32)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    'best_model.keras',
    monitor='val_loss',
    save_best_only=True
)

history = model_b2.fit(
    train_gen,
    validation_data=val_gen,
    epochs=1000,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

train_gen = ImageGenerator(X_train['Image_Path_Local'], y_train, batch_size=32)
val_gen = ImageGenerator(X_test['Image_Path_Local'], y_test, batch_size=32)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    'best_model.keras',
    monitor='val_loss',
    save_best_only=True
)

history = model_b.fit(
    train_gen,
    validation_data=val_gen,
    epochs=1000,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

xgb_val_preds = model_xgb.predict(X_test.drop(columns=['Image_Path_Local']))

cnn_val_preds = model_b2.predict(val_gen).flatten()

n_samples = len(cnn_val_preds)
y_meta = y_test[:n_samples]
xgb_meta = xgb_val_preds[:n_samples]

X_meta = np.column_stack((xgb_meta, cnn_val_preds))
y_meta = y_test[:len(cnn_val_preds)]

model_c_xgb = xgb.XGBRegressor(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

model_c_xgb.fit(X_meta, y_meta)

final_preds_xgb = model_c_xgb.predict(X_meta)

print(f"XGBoost Decider MAE: {mean_absolute_error(y_meta, final_preds_xgb):.2f} EUR")

final_preds_xgb = model_c_xgb.predict(X_meta)

print("--- Final Performance Report (XGBoost Stacked Ensemble) ---")
print(f"Model A (XGBoost - Table) MAE: {mean_absolute_error(y_meta, xgb_meta):.2f} EUR")
print(f"Model B (CNN - Images) MAE:    {mean_absolute_error(y_meta, cnn_val_preds):.2f} EUR")
print("-" * 30)
print(f"FINAL COMBINED MAE (Model C):  {mean_absolute_error(y_meta, final_preds_xgb):.2f} EUR")
print(f"Final R2 Score:                {r2_score(y_meta, final_preds_xgb):.2f}")

stats = {
    'Model': ['XGBoost (Table)', 'CNN (Images)', 'Decider (Combined)'],
    'MAE': [mean_absolute_error(y_meta, xgb_meta), mean_absolute_error(y_meta, cnn_val_preds), mean_absolute_error(y_meta, final_preds_xgb)],
    'R2': [r2_score(y_meta, xgb_meta), r2_score(y_meta, cnn_val_preds), r2_score(y_meta, final_preds_xgb)],
    'RMSE': [root_mean_squared_error(y_meta, xgb_meta), root_mean_squared_error(y_meta, cnn_val_preds), root_mean_squared_error(y_meta, final_preds_xgb)]
}
stats_df = pd.DataFrame(stats)

plt.figure(figsize=(10, 5))
sns.barplot(x='Model', y='MAE', data=stats_df, palette='viridis')
plt.title('Error Comparison (Lower is Better)')
plt.ylabel('Mean Absolute Error (EUR)')


plt.figure(figsize=(10, 5))
sns.barplot(x='Model', y='R2', data=stats_df, palette='magma')
plt.title('Model Score (Higher is Better)')
plt.ylabel('R2 Score')

plt.figure(figsize=(10, 5))
sns.barplot(x='Model', y='RMSE', data=stats_df, palette='magma')
plt.title('Error Comparison (Lower is Better)')
plt.ylabel('RMSE')

importances = model_c_xgb.feature_importances_
feature_names = ['XGBoost (Table Info)', 'CNN (Visual Info)']

plt.figure(figsize=(8, 5))
plt.pie(importances, labels=feature_names, autopct='%1.1f%%', startangle=140, colors=['skyblue', 'lightgreen'])
plt.title('How the Decider Weights the Experts')
plt.savefig('decider_weights.png')

plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_meta, y=final_preds_xgb, alpha=0.4)
plt.plot([y_meta.min(), y_meta.max()], [y_meta.min(), y_meta.max()], color='red', lw=2)
plt.xlabel('Actual Price (EUR)')
plt.ylabel('Combined Predicted Price (EUR)')
plt.title('Final Model: Actual vs Predicted')
plt.savefig('final_regression_fit.png')

model_xgb.save_model('model_a_xgb.json')

model_b.save('model_b_cnn.h5')

model_c_xgb.save_model('model_c_decider_xgb.json')

print("All 3 models saved successfully!")

xgb.plot_importance(model_c_xgb)
plt.title("Importance: Table Expert vs. Image Expert")
plt.show()

