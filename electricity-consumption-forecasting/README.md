# Hourly Electricity Consumption Forecasting: LSTM vs. GRU

A time-series regression project that forecasts the next hour of electricity demand using the previous 168 hours of load history and calendar features. The project compares two recurrent neural network architectures—LSTM and GRU—against simple forecasting baselines.

## Project overview

- **Problem:** One-step-ahead hourly electricity load forecasting.
- **Dataset:** PJM East (`PJME_hourly.csv`) from Kaggle's *Hourly Energy Consumption* dataset.
- **Period:** 2002-01-01 01:00 to 2018-08-03 00:00 in the raw dataset.
- **Target:** Hourly electricity consumption (`PJME_MW`), measured in megawatts (MW).
- **Input window:** Previous 168 hours (one week).
- **Models:** LSTM and GRU, implemented with TensorFlow/Keras.
- **Evaluation:** MAE, MSE, RMSE, R² and MAPE, compared with two naïve baselines.

## Dataset

The notebook downloads the dataset with `kagglehub`:

[Kaggle — Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)

The project uses the `PJME_hourly.csv` file, representing hourly electricity demand for the PJM East region. The dataset is not included in this repository; it is downloaded when the notebook is run.

## Methodology

1. **Data quality checks:** Inspect ordering, missing values, duplicate timestamps and gaps in the hourly timeline.
2. **Cleaning:** Sort timestamps, average duplicate timestamps, create an hourly index and interpolate missing hourly values.
3. **Exploratory data analysis:** Examine long-term demand, daily/weekly/seasonal patterns, distributions and autocorrelation.
4. **Calendar features:** Encode hour, day of week and month cyclically using sine/cosine transformations; add a weekend indicator.
5. **Chronological split:** Training data through 2015, validation data from 2016, and test data from 2017 onward.
6. **Scaling and windowing:** Fit `MinMaxScaler` on training load values only. Use a 168-hour lookback window to predict the next hour.
7. **Model training:** Train LSTM and GRU networks using the same general architecture, Adam optimizer, early stopping and learning-rate reduction.
8. **Evaluation:** Compare model predictions with the actual test set and two baseline methods.

## Model architecture

Both recurrent models use the following structure:

`Input (168 × 8) → RNN(64, return_sequences=True) → Dropout(0.2) → RNN(32) → Dropout(0.2) → Dense(16, ReLU) → Dense(1)`

The recurrent layer is LSTM or GRU, respectively.

## Results

The following values are transcribed from the notebook's reported test-set results and rounded as shown.

| Model | MAE (MW) | RMSE (MW) | R² | MAPE |
|---|---:|---:|---:|---:|
| Last-hour baseline | 1,032 | 1,321 | 0.953 | 3.36% |
| Same hour previous day baseline | 2,300 | 3,134 | 0.738 | 7.32% |
| LSTM | 660 | 889 | 0.979 | 2.03% |
| **GRU** | **446** | **585** | **0.991** | **1.41%** |

In this experiment, GRU achieved the lowest reported test errors among the compared methods. It used 24,161 parameters, compared with 31,649 for LSTM. These are the results from this notebook run; they should not be interpreted as a guarantee of performance on other regions or periods.

See [`results/metrics.csv`](results/metrics.csv) for the machine-readable metrics and [`results/figures/`](results/figures/) for plots exported from the notebook.

## Repository structure

```text
electricity-consumption-forecasting/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── electricity_consumption_forecasting.ipynb
├── results/
│   ├── metrics.csv
│   └── figures/
└── reports/
    └── technical_report.pdf
```

## Run the notebook

The notebook was originally developed in Google Colab with a T4 GPU runtime. A GPU is helpful for training speed, but availability depends on the environment.

1. Open the notebook in Google Colab or Jupyter.
2. Install the dependencies listed in `requirements.txt`.
3. Run the cells from top to bottom.
4. The notebook downloads the PJM East dataset through `kagglehub` and generates the analysis and model results.

```bash
pip install -r requirements.txt
```

If KaggleHub requests authentication in your environment, follow the [KaggleHub authentication instructions](https://github.com/Kaggle/kagglehub#authentication).

## Limitations and future improvements

This repository preserves the project's current baseline implementation. Potential future work includes:

- Selecting the final model using validation metrics, then evaluating the selected model once on the test set.
- Providing calendar features for the forecast target timestamp explicitly.
- Repeating experiments with multiple random seeds and reporting mean and standard deviation.
- Incorporating weather and public-holiday features.
- Examining daylight-saving-time handling and the effect of interpolated timestamps.
- Evaluating additional lookback windows and multi-step forecasting.

## Reproducibility note

The notebook records the dataset acquisition, preprocessing, model definitions, training and evaluation workflow. Exact results may vary with library versions, hardware and runtime conditions. The notebook's original outputs are retained for transparency.

## Author

**[Your Name]**  
Electrical and Electronics Engineering | Deep Learning | Time-Series Forecasting

Add your preferred GitHub/LinkedIn profile links here.
