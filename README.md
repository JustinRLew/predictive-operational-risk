# Review Lab | Predictive Operational Risk Engine

**If a risk team can review only 20 of 100 controls each month, does machine learning find more failures than a simple rule?**

In this synthetic backtest, the answer was **no**. Logistic regression and the rule each identified 74 of 142 failures. Each also found 10 failures that the other missed. I built Review Lab to inspect those disagreements and test how the conclusion changes with review capacity.

[**Open the live dashboard**](https://justinrlew.github.io/predictive-operational-risk/) · [Watch the 36-second walkthrough](https://justinrlew.github.io/predictive-operational-risk/walkthrough.mp4) · [Model card and architecture](MODEL_CARD.md)

[![Review Lab showing 74 identified failures and 68 misses at 20 reviews per month](https://justinrlew.github.io/predictive-operational-risk/overview.png)](https://justinrlew.github.io/predictive-operational-risk/)

## 2025 holdout results

I generated 4,800 monthly observations across 100 fictional financial services controls. The comparison reserves all 12 months of 2025 for testing. Each strategy receives the same 240 review slots.

| Method | Failures identified | Missed | False alarms | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simple rule | 74 | 68 | 166 | 52.1% | 30.8% |
| Logistic regression | 74 | 68 | 166 | 52.1% | 30.8% |
| XGBoost | 71 | 71 | 169 | 50.0% | 29.6% |

**Recommendation for this exercise.** Keep the rule as the baseline. Investigate the model-only cases in a shadow review before spending more review time or changing the process. The observed results come from a simulation and do not establish production performance.

## Walk through the decision

1. Set **Monthly review capacity** to 30. The rule now catches 99 failures and logistic regression catches 96.
2. Reset to 20. Under **Inspect individual decisions**, switch between **Model only**, **Rule only** and **Missed by both**. Inspect the month, rank and observed outcome for each disagreement.
3. Open **January 2026 queue**. Select a control to see the features that raised or lowered its estimated risk. Export the queue as CSV. This is a simulated forward forecast with unknown outcomes.
4. Open **Model monitoring**. Compare ranking metrics, calibration and changes in the input distribution.

![Forward queue with control-level feature contributions and an anomaly flag](https://justinrlew.github.io/predictive-operational-risk/explanation.png)

## Run locally

Use Python 3.12 in a fresh virtual environment. The training pipeline runs on CPU and does not need model credentials.

```bash
git clone https://github.com/JustinRLew/predictive-operational-risk.git
cd predictive-operational-risk
python -m pip install -r requirements.txt
python engine.py
python -m unittest -v
```

The engine writes three files in the output directory. The same synthetic artifacts are available from the public demo.

- [synthetic.csv](https://justinrlew.github.io/predictive-operational-risk/synthetic.csv) contains the monthly history.
- [predictions.csv](https://justinrlew.github.io/predictive-operational-risk/predictions.csv) contains holdout scores and outcomes.
- [report.json](https://justinrlew.github.io/predictive-operational-risk/report.json) contains the metrics, prediction traces, drift checks and forward queue.

To record a local MLflow experiment, install the optional dependency and rerun with tracking enabled.

```bash
python -m pip install mlflow-skinny==3.10.1
python engine.py --track
```

This saves run parameters, metrics and the report in the local output/mlruns directory. It does not require a hosted tracking server.

## Engineering guide

- [Synthetic data and feature engineering](data.py) builds lagged histories separately for each control.
- [Training and backtesting](engine.py) compares a fixed rule, logistic regression and XGBoost. It also runs Isolation Forest and checks prediction explanations.
- [Model card](MODEL_CARD.md) documents time splits, baseline selection, calibration, drift and limits.
- [Tests](test_engine.py) and [browser checks](demo.py) verify the evaluator, capacity slider, exported ranking and mobile layout.
- [GitHub Actions](https://github.com/JustinRLew/predictive-operational-risk/actions) rebuilds the synthetic study and publishes the dashboard and walkthrough.
