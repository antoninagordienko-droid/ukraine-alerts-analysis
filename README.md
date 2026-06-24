# Air Raid Alerts Seasonality Analysis in Ukraine

This Python script performs a high-performance vectorized analysis of air raid alerts data in Ukraine using `pandas`, `seaborn`, and `matplotlib`.

## Features
- **Vectorized Execution:** Seamlessly processes 270k+ rows of operational data in seconds.
- **Cross-Midnight Splitting:** Accurately cuts long multi-day alerts at midnight to ensure correct hourly and weekly distribution.
- **Visualizations:** Generates diurnal (hourly) and weekly threat exposure profiles.

## How to Run
1. Place your data file named `official_data_en.csv` in the project directory.
2. Run the script:
   ```bash
   python alert_analysis.py

## Analysis Results ### Weekly Threat Exposure Profile ![Weekly Profile](weekly_seasonality.png)
