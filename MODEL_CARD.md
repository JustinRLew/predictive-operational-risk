# Model card and validation design

## Intended decision

A team has 100 recurring controls and a fixed monthly review budget. At the end of month t, rank those controls by the estimated chance of at least one failure during t+1. The simulated outcome is observable for every control, including those outside the queue.

This is an offline prioritization exercise. It cannot estimate loss, prove control effectiveness or show that a review would have prevented a failure. The same control can fail in several months. Counts refer to control-months.

## Pipeline

```mermaid
flowchart TD
  P["Seeded monthly panel"] --> T["History and next-month labels"]
  T --> D["Chronological development window"]
  D --> L["Standardized logistic regression"]
  D --> X["Gradient-boosted trees"]
  L --> V["Capacity-based validation"]
  X --> V
  V --> F["Refit through December 2024"]
  F --> H["2025 holdout"]
  T --> R["Fixed scoring rule"]
  R --> H
  H --> E["Errors, calibration and drift"]
  H --> Q["Refit for January 2026"]
  Q --> A["Ranked queue and explanations"]
```

[Data generation](data.py) uses NumPy seed 731. Each control has a persistent risk component and a changing operational pressure variable. Increasing backlogs, incidents and exceptions raise the simulated failure probability. High change volume combined with low test coverage adds a nonlinear term. From September 2025 the generator raises change volume and overdue counts and lowers expected coverage. The generator's pressure variable, true probability and control ID are excluded from the predictors.

| Forecast months | Observations | Use |
| --- | ---: | --- |
| July 2022–June 2024 | 2,400 | Initial fitting, after six months of history become available |
| July–December 2024 | 600 | Compare ML candidates at 20 reviews per month |
| January–December 2025 | 1,200 | One fixed-model holdout with monthly ranking |
| January 2026 | 100 | Illustrative forward queue with unknown outcomes |

For a January forecast, the latest input is December. The eight predictors are the prior month's incidents, overdue actions, open exceptions, system changes and test coverage, plus a three-month incident sum, six-month failure count and one-month change in overdue actions. Each rolling window is grouped by control. The simulation assumes end-of-month labels are immediately available. Reporting delays would require additional lags.

## Methods and selection

- **Rule.** Two points per overdue action, three per incident and one per exception. Points establish order only.
- **Logistic regression.** Standardize inputs on training observations inside a scikit-learn pipeline. The fitted coefficients give additive contributions to log-odds.
- **XGBoost.** Fit 85 depth-three trees with learning rate 0.055, minimum child weight 8 and L2 penalty 3. Native TreeSHAP contributions are computed through the booster and tested on the raw margin.
- **Isolation Forest.** Fit 100 trees on labeled history for the forward queue, with a 5% training contamination setting. Flags indicate unusual feature combinations. They have no effect on the order.

The two ML candidates each captured 43 of 74 validation failures. The predefined tie break favors logistic regression. The rule captured 44 and remains the operational benchmark. The candidate is selected only among the two ML approaches. The dashboard does not replace the rule automatically.

Both models are refitted on 3,000 development observations through December 2024. Parameters remain fixed during 2025. Features update monthly using earlier observed outcomes. The 2026 queue uses a separate fit on all 4,200 labeled rows. January outcomes are unavailable and excluded from evaluation.

## Validation

The top k controls are selected separately each month. Equal scores are ordered by control ID. Changing k in the dashboard replays stored rankings without fitting another model. The primary comparison uses k = 20. Other capacities are exploratory.

| Measure | Definition |
| --- | --- |
| Identified | A selected control failed in the following month |
| False alarm | A selected control had no observed failure that month |
| Missed | An unselected control failed |
| Precision | Identified failures divided by reviews |
| Recall | Identified failures divided by total failures |
| ROC AUC | Pooled ranking discrimination across the holdout |
| Average precision | Pooled precision weighted by recall increments |
| Brier loss | Average squared probability error, lower is better |

The 2025 base failure rate is 142/1,200, or 11.8%. At 20 monthly reviews, the rule and logistic model each catch 74 failures. They have 64 in common, 10 unique to each and 58 missed by both. The logistic model has slightly higher pooled ROC AUC, yet this does not produce additional hits at the review cutoff. At 30 slots the rule catches 99, logistic regression 96 and XGBoost 87.

**Decision.** Keep the rule for this simulated workload and investigate model-only cases in a shadow review. Neither incremental business value nor statistical superiority has been established. A fair trial would give the shadow process its own budget and track review burden and downstream impact.

## Explainability and monitoring

For each displayed prediction, the engine checks that applying the logistic function to the intercept plus feature contributions reconstructs the model estimate within numerical tolerance. The dashboard displays the selected model's signed contributions. Correlated predictors can redistribute credit between features. An individual estimate is neither a causal claim nor a guarantee.

Calibration groups the chosen model's estimates by upper bounds of 5%, 10%, 20%, 40% and 100%. Empty bins are omitted. Inspect the number of observations before interpreting high-risk bins.

Drift compares the mean of each predictor in the final three holdout forecast months to the development mean, divided by the development sample standard deviation. The illustrative alert threshold is an absolute shift of 0.5. Change volume and test coverage cross that threshold. Investigate source quality, operating changes and calibration before considering a refit.

## Reproducibility and limits

The [engine](engine.py) writes synthetic observations, per-control holdout scores, a JSON report and an optional local MLflow run. Tests check calendar alignment, invariance to future edits, pairing of errors, capacity limits and both contribution methods. The public site reads only static outputs.

The panel represents recurring controls, not previously unseen organizations. Repeated observations are correlated. There are no real loss data, randomized interventions, confidence bounds or validated production thresholds. Real deployment would need point-in-time source snapshots, delayed-label handling, controls for selective observation, independent validation, ongoing monitoring and accountable human review.
