# FinSentinel

[![tests](https://github.com/AbdulQadeer-55/finsentinel/actions/workflows/tests.yml/badge.svg)](https://github.com/AbdulQadeer-55/finsentinel/actions/workflows/tests.yml)

Scores card transactions for fraud and serves the result through an API.

It compares logistic regression with XGBoost, picks the better one on validation data, and chooses the alert threshold there too. The newest 20% of transactions are kept for the final test, because a fraud model always has to work on data from after its training period.

## Quick start

You need Python 3.11 or newer.

```bash
git clone https://github.com/AbdulQadeer-55/finsentinel.git
cd finsentinel
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m finsentinel.train
```

## Results

Measured on the newest 8,000 of 40,000 **synthetic** transactions, about 1.5% of them fraud:

| Model | Precision | Recall | F1 | ROC AUC | PR AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.58 | 0.44 | 0.50 | 0.944 | 0.475 |
| **XGBoost** | 0.80 | 0.72 | 0.76 | 0.964 | 0.770 |

PR AUC is the number to watch: with so little fraud, ROC AUC looks good even for a weak model.

## API

```bash
uvicorn finsentinel.api:app
```

Open http://127.0.0.1:8000/docs to try it in the browser. A Dockerfile is included.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '[{"timestamp": "2026-05-01T02:00:00", "amount": 400, "typical_amount": 30, "distance_km": 600, "transactions_last_hour": 0, "category": "online"}]'
```

## Code

In `src/finsentinel/`:

| File | Purpose |
| --- | --- |
| `data.py` | Synthetic transactions with three overlapping fraud patterns |
| `features.py` | Features shared by training and the API |
| `train.py` | Training, threshold choice and evaluation |
| `api.py` | Prediction API |

Run the tests with `pytest`.

## Limits

The data is generated, so these scores say nothing about performance on real payments. To train on your own data, pass `--csv` with the same columns as `data.py` produces.

## License

[MIT](LICENSE)
