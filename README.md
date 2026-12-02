# Model D Dashboard Starter

## Install into the existing repository
Copy `app.py` and `requirements-dashboard.txt` into the root of `F:\Projects\Model_D_Production_Package`.

In the activated `.venv`, run:

```powershell
python -m pip install -r requirements-dashboard.txt
python -m streamlit run app.py
```

By default, the dashboard reads:
`data\processed\model_d\model_d_test_predictions_calibrated_master.csv`

You can change the CSV path or upload a CSV in the sidebar.

## Included
- Overview KPIs, latest risk-tier distribution, weekly activity
- Country, date, risk-tier and alert-mode filters
- Region-level historical probabilities and country threshold
- Strict pointwise precision, recall, F1, ROC-AUC, PR-AUC and confusion matrix
- CSV exports and data-quality checks

## Important limitations
- This starter is in **stored-results mode**. It does not run fresh HGT-GRU inference.
- No geographic map is included yet: the current CSV has opaque region IDs and no verified coordinates/boundaries. A trusted region geometry lookup must be added before mapping.
- ±1/±2-week tolerance metrics are not presented as pointwise forecasting metrics.
- Dashboard metrics change with the filters; use a fixed, predeclared test split for formal reporting.
- This is a research decision-support tool, not an automated diagnosis or intervention system.
