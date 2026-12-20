# SkySense AI

> **Understand the sky. Predict tomorrow.**

A beginner-friendly weather intelligence and experimental machine learning dashboard built with Python, Streamlit, Plotly, Scikit-learn, and the official Open-Meteo APIs.

---

## Features

SkySense AI is organized into **5 interactive tabs**:

1. **Overview *(Selected City)*** — Live current weather (temperature, feels like, humidity, wind speed, condition, and local update time), dynamic weather-dependent visual accents, city search with location disambiguation, and **rule-based Smart Weather Insights** (umbrella guidance, 24-hour temperature swing, wind/comfort, and 7-day snapshot).
2. **Forecast *(Selected City)*** — Next 24-hour forecast strip, interactive Plotly hourly temperature & precipitation probability charts, and 7-day forecast cards showing daily max rain probability (`precipitation_probability_max`) and temperature range bars.
3. **Historical Analytics *(Nashik Only, 2016–2025)*** — Cached 10-year daily ERA5 reanalysis dataset (`3,653` days, `0` missing values) with year filtering, temperature range chart, monthly rainfall totals, annual trends, expandable data quality audit, and CSV download.
4. **AI Prediction *(Experimental · Nashik Only)*** —
   - **Forecast-Assisted Live AI Outlook:** Runs the locally trained `LogisticRegression` pipeline using today's full-day Open-Meteo forecast estimates (`forecast_days=1`) for tomorrow in Nashik.
   - **Held-Out 2025 Historical Demo:** Pick any completed input day (`2024-12-31` → `2025-12-30`) to predict the next calendar day and optionally compare against the recorded outcome.
5. **Model Lab *(Nashik Only)*** — Read-only comparison of **Logistic Regression**, **Random Forest**, **Gradient Boosting**, **Majority-Class Baseline**, and **Persistence Baseline** across training (`2016–2023`), validation (`2024`), and held-out test (`2025`) splits, with interactive confusion matrices, ROC curves, feature importances, and validation tuning logs.

---

## Project Structure

```text
SkySense-AI/
├── app.py                              # 5-tab Streamlit dashboard UI
├── weather_api.py                      # Open-Meteo geocoding, live weather & forecasts
├── weather_insights.py                 # Rule-based Smart Weather Insights helper
├── historical_data.py                  # Nashik 2016–2025 ERA5 loader & validator
├── train_rain_model.py                 # Leak-free chronological LogisticRegression trainer
├── rain_predictor.py                   # Saved model loader & single-day inference helper
├── live_rain_outlook.py                # Nashik-only forecast-assisted tomorrow outlook
├── train_model_lab.py                  # Reproducible Model Lab trainer & evaluator
├── requirements.txt                    # Pinned Python dependencies
├── .streamlit/config.toml              # Dark midnight-navy/cyan Streamlit theme
├── data/
│   ├── nashik_daily_weather_2016_2025.csv
│   └── nashik_daily_weather_metadata.json
└── models/
    ├── nashik_rain_logreg.joblib       # Active live outlook model
    ├── nashik_rain_model_metadata.json
    ├── nashik_rain_random_forest.joblib
    ├── nashik_rain_gradient_boosting.joblib
    └── model_lab_results.json
```

---

## Quick Start (Windows PowerShell)

1. **Clone the repository and enter the folder:**
   ```powershell
   git clone https://github.com/purvabhokare17-prog/Skysense-ai.git
   cd Skysense-ai
   ```

2. **Create and activate a virtual environment (Python 3.14 recommended):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. **Run SkySense AI:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
   Open **http://localhost:8501** in your browser. Press `Ctrl + C` in the terminal to stop.

### Optional: Re-running Training Scripts

The pre-trained `.joblib` models and saved Nashik dataset are already included, so retraining is not required to run the app:

```powershell
# Retrain the Stage 4A Logistic Regression baseline
.\.venv\Scripts\python.exe train_rain_model.py

# Re-run the Model Comparison Lab (Random Forest & Gradient Boosting)
.\.venv\Scripts\python.exe train_model_lab.py
```

---

## Machine Learning Summary (Nashik, Next-Day Rain ≥ 1.0 mm)

Chronological splits by target date (never shuffled): **Train** `2016–2023` (`2,921` rows) · **Validation** `2024` (`366` rows, selection split) · **Held-Out Test** `2025` (`365` rows, retrospective evaluation only).

| Model | Val (2024) F1 | Test (2025) Acc | Test (2025) F1 | Test ROC-AUC | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Majority-Class Baseline | `0.00%` | `57.26%` | `0.00%` | `0.5000` | Always predicts no rain |
| Persistence Baseline | `90.62%` | `92.33%` | `91.03%` | `N/A` | Tomorrow = today ≥ 1 mm |
| **Logistic Regression** | `92.31%` | **`93.42%`** | **`92.26%`** | `0.9846` | **Active live outlook model** |
| **Random Forest** | **`93.44%`** | **`93.42%`** | `92.11%` | **`0.9860`** | Best val F1 (train F1: `97.06%`, mild overfitting) |
| Gradient Boosting | `93.02%` | `92.88%` | `91.67%` | `0.9850` | Minimal overfitting |

### Scientific Transparency

- **Official API forecasts** (`Forecast` tab) and **rule-based Smart Weather Insights** (`Overview` tab) are clearly separated from the **experimental Nashik ML models** (`AI Prediction` and `Model Lab` tabs).
- The ML models were trained on **completed-day ERA5 reanalysis** (`2016–2023`), while the live outlook feeds **Open-Meteo forecast estimates for today's full day** (`forecast_days=1` — tomorrow's weather is never passed to the model).
- Historical `2025` ERA5 evaluation metrics are **not** validated live forecast accuracy. Nashik's strongly seasonal monsoon climate means simple persistence already achieves `92.33%` accuracy on `2025`.

---

## Weather Data Attribution & License

Weather observations, geocoding, forecasts, and historical ERA5 reanalysis data are provided by **[Open-Meteo](https://open-meteo.com/)**.

- Historical weather dataset (`data/nashik_daily_weather_2016_2025.csv`) is sourced from the **Open-Meteo Historical Weather API** (`https://archive-api.open-meteo.com/v1/archive`, `era5` model, `Asia/Kolkata`, `2016-01-01` to `2025-12-31`).
- Open-Meteo weather data is licensed under **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)**. Free Open-Meteo API usage is intended for non-commercial projects.
