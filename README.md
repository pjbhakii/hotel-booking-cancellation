# Hotel Booking Cancellation Prediction

Case study: data cleaning, synthetic guest and booking data, clustering, cancellation prediction models and a Streamlit app for hotel reservation managers.

## Contents

| File | Description |
|---|---|
| `Untitled10 (1).ipynb` | Colab notebook with all code and outputs |
| `Hotel_Booking_Cancellation_Report.docx` | Report: data cleaning, synthetic data evaluation, clustering, model comparison |
| `app.py` | Streamlit application |
| `model_info.json` | Selected model name, metrics and feature list |

The data files (cleaned data, Faker guest profiles, SDV synthetic bookings and the dashboard data) are not included; the notebook creates them from `hotel_bookings.csv`. All guest names, emails, cities and phone numbers are synthetic (Faker) and labelled `Data_Source = "Synthetic (Faker)"`.

## Results

| Model | Training data | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| Random Forest | Original | 0.835 | 0.662 | 0.897 |
| AdaBoost | Original | 0.795 | 0.529 | 0.844 |
| Random Forest | Synthetic | 0.749 | 0.562 | 0.790 |
| AdaBoost | Synthetic | 0.783 | 0.457 | 0.786 |

SDMetrics Quality Score: 88.4%. Diagnostic Score: 100%.

## Running the app

`best_model.pkl` (325 MB) and `dashboard_data.csv` are not in this repository. Run the notebook to recreate them, then:

```
streamlit run app.py
```
