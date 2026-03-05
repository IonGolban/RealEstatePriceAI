# Technologies and Libraries
[cite_start]The project was implemented in Python using Google Colab with CUDA-enabled GPU acceleration[cite: 32]. [cite_start]Memory usage was kept under 3 GB RAM[cite: 35].

* [cite_start]**Data Collection:** `selenium`, `requests`, `csv`, `time`, `random`[cite: 38, 39, 40, 41, 42].
* [cite_start]**Data Processing & Visualization:** `pandas`, `numpy`, `os`, `matplotlib`, `seaborn`[cite: 47, 48, 49, 50, 51].
* [cite_start]**Machine Learning:** `scikit-learn`, `xgboost`, `lightgbm`, `tensorflow.keras` (MobileNetV2, MobileNetV3Large)[cite: 53, 60, 63, 66, 68].

---

## Data Collection and Preprocessing
* [cite_start]Data was collected by scraping apartment listings from the real estate website Storia using Selenium[cite: 80].
* [cite_start]Scraping was done responsibly by implementing delays of 8 to 12 seconds between requests to avoid overloading the server[cite: 88, 93].
* [cite_start]A page scrolling mechanism was implemented to handle lazy-loaded elements on the website[cite: 90, 91, 92].
* [cite_start]Data cleaning included removing currency symbols, dropping incomplete price formats, standardizing floor numbers, and encoding categorical variables like property types and counties[cite: 98].

---

## Exploratory Data Analysis (EDA) Highlights
* [cite_start]**Top Locations:** The highest number of listings originated from Bucharest, Cluj, Ilfov, Iasi, and Timis, aligning with major university and economic hubs[cite: 106, 107].
* [cite_start]**Price Drivers:** Surface area, the number of rooms, location, and floor number are the most influential features regarding property price[cite: 482].
* [cite_start]**Highest Cost per Square Meter:** Cluj leads the market for the highest average price per square meter, followed closely by Bucharest[cite: 147].
* [cite_start]**Market Composition:** The vast majority of sellers are agencies (96.2%), with private sellers making up only 3.8% of the dataset[cite: 384, 386, 387, 388].

---

## Machine Learning Models Evaluated
[cite_start]The dataset was split using 90% of the data for training and 10% for testing[cite: 530, 782]. The following models were evaluated:

* [cite_start]**Random Forest Regression:** An ensemble of Decision Trees that captures nonlinear relationships well and is robust to noise, though it struggles slightly to reduce bias compared to boosting methods[cite: 425, 799, 801].
* [cite_start]**KNN Regressor:** An instance-based learning method that achieved the lowest MAE but is highly sensitive to feature scaling and the "Curse of Dimensionality"[cite: 506, 524, 792, 793].
* [cite_start]**Linear Regression:** Served as a baseline but suffered from significant underfitting due to its inability to capture complex, nonlinear interactions between features[cite: 551, 784, 785].
* [cite_start]**LightGBM:** A gradient boosting framework that uses leaf-wise tree growth for faster convergence and higher accuracy, achieving strong results[cite: 651, 656, 657].
* [cite_start]**XGBoost:** A sequential ensemble model that minimizes a regularized objective function[cite: 725, 726, 729]. [cite_start]An experimental ensemble was also attempted using a MobileNet V3 feature extractor for property images alongside XGBoost[cite: 737, 738, 739]. [cite_start]This multimodal approach was discarded because the dataset of ~20,000 images was insufficient for the convolutional network to generalize properly[cite: 741, 743].

---

## Results
[cite_start]The XGBoost model achieved the best overall bias-variance trade-off and performance among all evaluated algorithms[cite: 818, 819].

| Model | MAE (€) | MSE / RMSE (€) | R² |
| :--- | :--- | :--- | :--- |
| **XGBoost** | 12,622 | 41,019 | 0.930 |
| **LightGBM** | 11,995 | 49,079 | 0.903 |
| **Random Forest** | 13,683 | 54,245 | 0.881 |
| **KNN Regression** | 10,903 | 54,766 | 0.879 |
| **Linear Regression** | 56,559 | 109,469 | 0.517 |

[cite_start]*(Data derived from Table 1: Results for Evaluation Metrics)* [cite: 780, 781]

---

## Limitations
* [cite_start]**Missing Features:** Important real estate factors such as building age, renovation status, and proximity to public transit were not available in the dataset, limiting the models' predictive ceilings[cite: 823, 824].
* [cite_start]**Insufficient Image Data:** The multimodal approach failed because 20,000 images are not enough data to train robust visual representations using CNNs[cite: 829, 830].
* [cite_start]**Outliers:** The presence of extreme luxury properties creates an uneven data distribution that affects model stability[cite: 831].
