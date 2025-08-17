# Vehicle Fuel‑Economy Analysis & Prediction

This repository contains an example workflow for analyzing and predicting vehicle fuel economy.  It is inspired by a Business Analysis project that explored fuel‑economy data from the United States Environmental Protection Agency (EPA) and built a **Random Forest** model to predict miles‑per‑gallon (MPG) based on vehicle attributes.

## Project Overview

* **Research Questions**
  1. Can we develop a model that predicts a vehicle’s fuel economy based on its characteristics?
  2. How have the most influential characteristics changed over time?
* **Dataset** – The original dataset contained approximately 45 000 records and 82 variables.  After cleaning and one‑hot encoding using Tableau Prep, the working dataset contained ~10 000 records and 11 variables including year, manufacturer, cylinders, engine displacement, drive type, fuel type, vehicle class, CO₂ emissions and fuel cost.
* **Methods** – The project performed exploratory data analysis (EDA) to understand relationships between variables and then trained a **Random Forest Regressor** to predict MPG.  Feature importance scores identified which characteristics most strongly influenced fuel economy.

This repository replicates the workflow on a simplified dataset.  You can adapt it to your own data by replacing the CSV file path in the script.

## Files

- **`analysis_model.py`** – Loads a CSV file containing vehicle specifications and fuel‑economy information, performs EDA plots and trains a Random Forest regression model.  After training, it prints the model’s performance and feature importances.

## Usage

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Prepare your dataset in CSV format.  The script expects at least the following columns:
   - `mpg` – Combined miles per gallon (target variable)
   - `year` – Model year
   - `cylinders` – Number of engine cylinders
   - `displacement` – Engine displacement in litres
   - `drive` – Drivetrain type (e.g., FWD, RWD, AWD)
   - `fuel_type` – Type of fuel (e.g., Regular, Premium, Diesel)
   - `vehicle_class` – Vehicle class or size

   Additional numeric or categorical features can be included.

3. Run the analysis script and pass the path to your CSV file:

   ```bash
   python analysis_model.py --data path/to/your_dataset.csv
   ```

   The script prints summary statistics, displays histograms and scatter plots for exploratory analysis, trains a Random Forest model and outputs the R² score and feature importances.

## License

This sample code is released under the MIT License for educational purposes.