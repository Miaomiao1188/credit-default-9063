# Fairness analysis of the selected model

The selected model is XGBoost with class weighting, selected by the highest training cross-validation PR-AUC (average precision). The fixed OOF-selected threshold is recorded in analysis_manifest.json. No models were retrained and no test-based threshold tuning was performed. All 6,000 test predictions were checked against the saved split, original labels and demographics.

- Sex: TPR is 57.83% for female clients and 59.71% for male clients, a gap of 1.88 percentage points. FPR is 14.62% and 18.79%, respectively, a gap of 4.18 percentage points.
- Age: maximum-minus-minimum TPR gap is 7.13 percentage points; the FPR gap is 6.43 percentage points. TPR is highest for clients under 30 (62.76%) and lowest for ages 30–39 (55.63%). FPR is highest for ages 50+ (20.53%) and lowest for ages 30–39 (14.10%).
- Education: pooling codes 0/4/5/6 gives 82 clients but only 5 actual defaults. Its TPR of 20% is based on one correctly identified default out of five. Consequently the all-group TPR gap of 41.74 percentage points is highly sensitive to this small group. The three larger education groups have TPRs of 55.56%–61.74%. Report the complete table and its intervals, and acknowledge this instability rather than excluding the small group to obtain a smaller gap.

Age groups reuse src.data.age_group. Education pooling is for reporting only; model inputs remain unchanged. The pooling decision followed inspection of test group sizes and should be disclosed.

Equal opportunity concerns TPR differences. FPR is reported as a separate error-rate comparison. The 95% Wilson intervals describe uncertainty in group rates, not variability from retraining the model; observed gaps alone do not establish causal discrimination.
