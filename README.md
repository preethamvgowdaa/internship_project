# Medailockr Internship - Data Analyst Projects (Healthcare Platform Analytics)
## Installation Guide
1. Install Python 3.9+ (https://python.org)
2. In this folder run: `pip install -r requirements.txt`
## Run
- Project 1 (Business Analytics Dashboard):  `python project1_dashboard.py`  -> open `output_dashboard/dashboard.html`
- Project 2 (Appointment No-Show Prediction): `python project2_predictive.py` -> open `output_predictive/final_report.html`
Both generate sample data automatically. To use your own CSV: `python project1_dashboard.py mydata.csv`
(Project 1 needs columns: booking_id, booking_date, user_id, city, service, category, quantity, unit_price, unit_cost, discount. Project 2 needs a 0/1 `no_show` column.)
## Project 1 steps: cleaning -> transformation -> KPIs -> trend analysis -> dashboard -> documentation.md
## Project 2 steps: EDA -> feature engineering -> 3 models -> evaluation -> visualization -> final report
