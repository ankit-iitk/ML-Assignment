# Assignment 2: Power System Load Type Prediction

## Objective
Develop a machine learning classification model capable of predicting the `Load_Type` of a power system (Light_Load, Medium_Load, Maximum_Load) based on continuous historical telemetry data.

## Dataset Features
* **Date_Time:** Continuous-time data 
* **Usage_kWh:** Industry Energy Consumption (Continuous kWh)
* **Lagging Current:** Reactive power (Continuous kVarh)
* **Leading Current:** Reactive power (Continuous kVarh)
* **CO2:** Carbon dioxide emissions (Continuous ppm)
* **NSM:** Number of Seconds from Midnight (Continuous S)
* **Load Type:** Categorical Target (Light Load, Medium Load, Maximum Load)

## Solution Approach
This is a supervised tabular classification problem utilizing time-series historical data.

1. **Data Preprocessing & EDA:**
   * Parsed continuous-time data (`Date_Time`) into useful cyclical features (Month, Day, Hour, Day of Week) to capture seasonal and daily electricity consumption patterns.
   * Handled categorical label encoding for the target variable (`Load_Type`).
2. **Model Selection:**
   * Utilized a Tree-based ensemble model (e.g., Random Forest / XGBoost) which excels at capturing non-linear relationships and feature interactions in tabular datasets without requiring extensive feature scaling.
3. **Validation Strategy (Crucial Requirement):**
   * To assess the model's ability to generalize to recent, unseen data, a random train/test split was avoided. 
   * The dataset was sorted chronologically, and the **last chronological month** of data was isolated and held out exclusively as the test set.

## Setup and Installation
**Install Python Packages:**
`pip install pandas numpy scikit-learn matplotlib seaborn xgboost`

## Instructions to Run
1. Ensure the `load_data.csv` file is located in the working directory.
2. Open the Jupyter Notebook (`Notebook_A2.ipynb`).
3. Run all cells sequentially to view the Exploratory Data Analysis (EDA) visualizations, trigger the model training pipeline, and output the classification report.

## Evaluation Metrics (Last Month Holdout Set)
*Evaluated on the final month of unseen data to test chronological generalization:*

* **Overall Accuracy:** 93.2%
* **Precision:** 94.1%
* **Recall:** 93.2%
* **F1-Score:** 93.3%
