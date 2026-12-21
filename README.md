# Supply Chain Demand Forecasting & Inventory Optimization

Portfolio project for demand forecasting, inventory planning, and supply-chain analytics using synthetic, non-confidential data.

## Highlights
- Network-level demand forecasting from SKU and distribution-center data
- Baseline, SARIMA, and gradient boosting models
- MAE, RMSE, and MAPE evaluation
- Safety stock and reorder points for each SKU and distribution center
- Python, Pandas, scikit-learn, statsmodels, Matplotlib

## Results
Total daily demand for 8 SKUs across 6 distribution centers, forecast over the last 20% of one synthetic year:

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| 7-day average baseline | 267.0 | 323.0 | 8.1% |
| SARIMA | 177.6 | 206.0 | 5.4% |
| Gradient boosting | 150.5 | 182.1 | 4.6% |

Every model forecasts the whole test period without seeing its actual demand. For per-SKU model selection and supply simulation, see [supply-forecast-pipeline](https://github.com/Manasvi7712/supply-forecast-pipeline).

## Run
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/forecast.py
python src/inventory.py
```

## Note
This project uses synthetic data for portfolio demonstration and contains no confidential employer or customer information.
