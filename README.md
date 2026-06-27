# ❤️ Heart Disease Prediction

A binary classification project that predicts a patient's risk of **heart disease** from clinical attributes (age, blood pressure, cholesterol, ECG results, etc.), using a **K-Nearest Neighbors** classifier — deployed as an interactive **Streamlit** web app.

---

## 📌 Project Overview

This project builds an end-to-end pipeline that:

1. Cleans and explores the heart disease dataset (EDA)
2. Handles invalid/placeholder values in clinical measurements
3. Encodes categorical features and scales numeric ones
4. Trains and compares multiple classification models
5. Saves the best-performing model, scaler, and feature columns
6. Serves real-time predictions through a Streamlit app

---

## 🗂️ Repository Structure

```
.
├── heart_disease_prediction_project.ipynb   # Full pipeline: EDA, preprocessing, model comparison, saving artifacts
├── app.py                                   # Streamlit app for live predictions
├── heart.csv                                # Dataset: 918 patient records, 11 clinical features + target
├── KNN_heart.pkl                            # Trained KNN classifier (final model)
├── scaler.pkl                               # Fitted StandardScaler for numeric features
├── columns.pkl                              # Expected column order/names after encoding
└── README.md
```

---

## 🧹 Data Cleaning & Preprocessing

- Dataset: **918 rows × 12 columns**, no duplicate rows, no missing values
- Target variable `HeartDisease` is fairly balanced: 508 positive cases vs. 410 negative
- `Cholesterol` and `RestingBP` contained `0` values, which aren't physiologically valid — these were treated as missing and replaced with the **mean of the non-zero values** for that column
- Categorical columns (`Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`) were one-hot encoded with `pd.get_dummies(drop_first=True)`
- Final feature set after encoding:
  ```
  Age, RestingBP, Cholesterol, FastingBS, MaxHR, Oldpeak,
  Sex_M, ChestPainType_ATA, ChestPainType_NAP, ChestPainType_TA,
  RestingECG_Normal, RestingECG_ST, ExerciseAngina_Y,
  ST_Slope_Flat, ST_Slope_Up
  ```
- Numeric features were standardized with `StandardScaler` (fit on training data only)

## 📊 Exploratory Data Analysis

- Distribution plots (histograms + KDE) for `Age`, `RestingBP`, `Cholesterol`, `MaxHR` — before and after fixing the zero-value issue
- Count plots of `Sex`, `ChestPainType`, and `FastingBS` against `HeartDisease`
- Boxplot of `Cholesterol` by `HeartDisease`
- Violin plot of `Age` by `HeartDisease`
- Correlation heatmap across numeric features

---

## 🤖 Model Selection

Several classifiers were trained on the scaled features and compared on a held-out 20% test split (stratified):

| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | 0.8750 | 0.8878 |
| **KNN** | **0.8859** | **0.8986** |
| Naive Bayes | 0.8696 | 0.8788 |
| Decision Tree | 0.7554 | 0.7716 |
| SVM (RBF Kernel) | 0.8641 | 0.8804 |

**KNN** gave the best accuracy and F1 score and was chosen as the final model, saved along with the fitted scaler and the expected column order so new inputs can be transformed consistently at inference time.

---

## 🖥️ Streamlit App

`app.py` provides a simple UI for live predictions:

- Collects patient details through sliders/dropdowns (age, sex, chest pain type, resting BP, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise-induced angina, oldpeak, ST slope)
- Builds a raw input dictionary and one-hot encodes it in the same way as training
- Fills in any missing expected columns with `0` and reorders columns to match `columns.pkl`
- Scales the input using the saved `scaler.pkl`
- Predicts with `KNN_heart.pkl` and displays:
  - **High Risk of Heart Disease** if `prediction == 1`
  - **Low Risk of Heart Disease** otherwise

### Run it locally

```bash
streamlit run app.py
```

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
seaborn
matplotlib
joblib
streamlit
```

Install with:
```bash
pip install pandas numpy scikit-learn seaborn matplotlib joblib streamlit
```

---

## 🔮 Possible Improvements

- Tune KNN's hyperparameters (`n_neighbors`, distance metric) via `GridSearchCV`/`RandomizedSearchCV` instead of using default settings
- Try ensemble methods (Random Forest, XGBoost) for potentially stronger performance
- Add cross-validation to get a more robust estimate of model performance than a single train/test split
- Add input validation/error handling in the Streamlit app for edge-case inputs
- Include feature importance or SHAP explanations in the app so predictions are more interpretable

---

## ⚠️ Disclaimer

This project is for **educational purposes only** and is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider for any health concerns.
