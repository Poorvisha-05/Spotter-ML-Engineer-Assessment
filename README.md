# Freight Rate Prediction Assessment

This project predicts the posted freight rate for each load and produces a December forecast chart for the fixed Lexington-to-Fort-Wayne lane.

## Files

- `train-test.csv`: 48,000 labeled development rows (January 1–October 31, 2025).
- `validation.csv`: 12,000 unlabeled prediction rows (November–December 2025).
- `validation-predictions-template.csv`: required prediction ID/order template.
- `december-chart-inputs.csv`: 31 daily records for the fixed December route.
- `solution.py`: feature engineering, temporal validation helpers, training, and inference.
- `score.py`: command-line entry point to create the deliverables.
- `assessment_report.pdf`: validation results, methodology, limitations, and the forecast chart.

## Setup and run

Use Python 3.11 or newer. From this directory:

```bash
python -m pip install -r requirements.txt
python score.py
```

The command writes `validation_predictions.csv` with exactly `load_id,predicted_rate` and `december_rate_forecast.png`. Predictions are clipped at zero and formatted to cents. `solution.py` also supports `--model extra_trees` for the model comparison baseline; the default final model is histogram gradient boosting with absolute-error loss.

To reproduce the expanding-window comparison and save fold-level metrics, run `python validate_model.py`.
After `python score.py`, run `python build_report.py` to rebuild `assessment_report.pdf`.

## Validation design

Model selection used expanding-window date splits: train on all dates before August, September, and October 2025, then validate on the corresponding full month. This preserves temporal order and better reflects the later November–December prediction period than a random split. Validation metrics and the December chart are documented in `assessment_report.pdf`.

## Data handling

Nonpositive weights are treated as missing. Numeric missing values are imputed inside the scikit-learn pipeline using the training fold median; unseen categories are ignored by the encoder. City coordinates omitted from the December inputs are filled from the city coordinate lookup in the training data. The fixed December inputs omit market index and quote signal; those are median-imputed by the same training-fitted pipeline. No validation labels are used.
