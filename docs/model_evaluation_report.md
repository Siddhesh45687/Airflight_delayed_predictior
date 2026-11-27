# AeroPredict AI – Detailed Model Evaluation Report

## 1. Selected Production Model: LightGBM (v1.0.0)
- **Training Samples**: 96,000
- **Stratified Test Samples**: 24,000
- **Temporal Holdout Samples**: 30,000 (2025-05-24 to 2025-12-30)

## 2. Stratified Test Set Performance
### Optimal Decision Threshold (`threshold = 0.75`)
- **Accuracy**: 0.9487
- **Balanced Accuracy**: 0.8560
- **ROC-AUC**: 0.8647
- **PR-AUC (Delayed=1)**: 0.9605
- **PR-AUC (On-Time=0 minority)**: 0.7807
- **Precision / Recall / F1 (Delayed=1)**: 0.9593 / 0.9825 / 0.9708
- **Precision / Recall / F1 (On-Time=0)**: 0.8653 / 0.7295 / 0.7916
- **Matthews Correlation Coefficient (MCC)**: 0.7662
- **Brier Score**: 0.0431
- **Confusion Matrix**: TN=2,338, FP=867, FN=364, TP=20,431

### Standard `0.50` Threshold Reference
- **Accuracy**: 0.9533 | **Balanced Accuracy**: 0.8485 | **MCC**: 0.7848

## 3. Temporal Holdout Evaluation (Chronological Future Window)
- **ROC-AUC**: 0.8669
- **PR-AUC (Delayed=1)**: 0.9596
- **PR-AUC (On-Time=0)**: 0.7771
- **Balanced Accuracy**: 0.8600
- **MCC**: 0.7704
- **Brier Score**: 0.0432

## 4. Airport-Tier Generalization Analysis (Temporal Holdout)
- **Metro Hubs (>=5,000 flights)**: n=24,395, Delay Rate=92.57%, ROC-AUC=0.7426, Balanced Accuracy=0.7386
- **Regional Airports (<5,000 flights)**: n=5,605, Delay Rate=60.07%, ROC-AUC=0.9559, Balanced Accuracy=0.9329

## 5. Leakage & Operational Availability Caveats
- `Departure_Delay` is excluded everywhere because it is observed post-departure.
- `Previous_Flight_Delay_Minutes` and `Turnaround_Risk_Index` are short-horizon tactical dispatch indicators (available T-3h to T-45m before departure); long-range schedule queries require explicit user estimates.
- High historical delayed rate (~86.6%) reflects the provided dataset distribution and should not be extrapolated as raw live DGCA operational delay prevalence without live feed calibration.
