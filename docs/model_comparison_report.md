# AeroPredict AI – Model Comparison Report

- **Selected Model**: LightGBM
- **Model Version**: 1.0.0
- **Training Timestamp**: 2026-11-25T16:20:05.696225+00:00
- **Decision Threshold**: 0.75 (optimized via out-of-fold validation; default 0.50 metrics also tracked)
- **Selection Criterion**: Stratified & temporal ROC-AUC, PR-AUC (including minority class 0 PR-AUC), Balanced Accuracy, MCC, and Brier calibration.

## Candidate Model Comparison (Stratified Holdout Test Set)

| model_name | cv_roc_auc | cv_roc_auc_std | optimal_threshold | oof_balanced_accuracy | test_accuracy | test_balanced_accuracy | test_precision | test_recall | test_f1 | test_precision_class0 | test_recall_class0 | test_f1_class0 | test_macro_f1 | test_roc_auc | test_pr_auc | test_pr_auc_class0 | test_mcc | test_brier_score | test_default05_bal_acc | test_default05_mcc | temporal_roc_auc | temporal_pr_auc | temporal_balanced_accuracy | temporal_mcc | temporal_brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 0.8616 | 0.0047 | 0.75 | 0.854 | 0.9487 | 0.856 | 0.9593 | 0.9825 | 0.9708 | 0.8653 | 0.7295 | 0.7916 | 0.8812 | 0.8647 | 0.9605 | 0.7807 | 0.7662 | 0.0431 | 0.8485 | 0.7848 | 0.8669 | 0.9596 | 0.86 | 0.7704 | 0.0432 |
| XGBoost | 0.86 | 0.0036 | 0.74 | 0.8534 | 0.949 | 0.8556 | 0.9591 | 0.983 | 0.9709 | 0.8686 | 0.7282 | 0.7923 | 0.8816 | 0.8644 | 0.9607 | 0.7784 | 0.7673 | 0.0432 | 0.8492 | 0.7868 | 0.8659 | 0.9607 | 0.8601 | 0.7717 | 0.0433 |
| Random Forest | 0.8581 | 0.004 | 0.73 | 0.8468 | 0.9355 | 0.8485 | 0.9587 | 0.9673 | 0.963 | 0.7745 | 0.7298 | 0.7515 | 0.8572 | 0.8608 | 0.96 | 0.7633 | 0.7149 | 0.0518 | 0.8155 | 0.7341 | 0.8639 | 0.96 | 0.8549 | 0.7272 | 0.0514 |
| Logistic Regression | 0.8608 | 0.0069 | 0.69 | 0.8494 | 0.9381 | 0.8512 | 0.9592 | 0.9698 | 0.9645 | 0.789 | 0.7326 | 0.7597 | 0.8621 | 0.8608 | 0.9597 | 0.7673 | 0.7249 | 0.0501 | 0.8293 | 0.762 | 0.8644 | 0.9596 | 0.8551 | 0.7289 | 0.05 |
| Gradient Boosting | 0.8601 | 0.0047 | 0.76 | 0.849 | 0.9381 | 0.8505 | 0.959 | 0.97 | 0.9645 | 0.79 | 0.731 | 0.7594 | 0.8619 | 0.8606 | 0.9599 | 0.7679 | 0.7246 | 0.0471 | 0.8365 | 0.7614 | 0.8632 | 0.9593 | 0.8555 | 0.7311 | 0.047 |
| Decision Tree | 0.8579 | 0.0033 | 0.44 | 0.8455 | 0.9402 | 0.849 | 0.9582 | 0.9735 | 0.9658 | 0.8079 | 0.7245 | 0.7639 | 0.8649 | 0.8601 | 0.9598 | 0.7431 | 0.7312 | 0.0822 | 0.8463 | 0.7036 | 0.8556 | 0.9562 | 0.8517 | 0.7349 | 0.083 |

## Key Takeaways
- Target class imbalance is **86.62% Delayed (1)** vs **13.38% On-Time (0)**, so raw accuracy alone is misleading (a trivial all-delay baseline achieves 86.62% accuracy with 0.00 Balanced Accuracy / 0.00 MCC).
- Models are evaluated primarily on **ROC-AUC**, **PR-AUC (both positive and minority class 0)**, **Balanced Accuracy**, **MCC**, and **Brier Score**.
- All models strictly exclude `Departure_Delay` (post-departure leakage) and `Flight_Number` (high-cardinality identifier).
