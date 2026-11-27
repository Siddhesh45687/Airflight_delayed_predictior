# AeroPredict AI – Automated Dataset Profiling Report

## 1. Overview & Validation Status
- **Rows**: 150,000
- **Columns**: 23
- **Validation Passed**: True
- **Exact Duplicate Rows**: 0
- **Duplicate Flight Schedule Keys**: 0
- **Date Span**: 2023-01-01 to 2025-12-30 (1095 unique dates)

## 2. Target Distribution & `Departure_Delay` Relationship
- **Delayed (`Delay_Target=1`)**: 129,925 (86.62%)
- **Non-Delayed (`Delay_Target=0`)**: 20,075 (13.38%)
- **Match Rate (`Departure_Delay >= 15`)**: 1.0
- **Match Rate (`Departure_Delay > 15`)**: 1.0
- **Match Rate (`Departure_Delay >= 30`)**: 0.995493

## 3. Leakage, Identifier & Operational Availability Audit
- **Forbidden Post-Departure Feature**: `Departure_Delay` (never used for training or inference).
- **Identifier Column**: `Flight_Number` has 50,854 unique values (uniqueness ratio 0.339) — excluded as raw ID.
- **`Previous_Flight_Delay_Minutes` correlation with target**: 0.1151
- **`Turnaround_Risk_Index` correlation with target**: 0.4096
- **`Origin_Congestion_Index` correlation with target**: 0.4946

## 4. Top Numerical Correlations with `Delay_Target` (incl. leakage reference)
- `Departure_Delay`: +0.8819 *(POST-DEPARTURE LEAKAGE - EXCLUDED)*
- `Origin_Congestion_Index`: +0.4946
- `Turnaround_Risk_Index`: +0.4096
- `Peak_Hour`: +0.2281
- `Previous_Flight_Delay_Minutes`: +0.1151
- `Is_Weekend`: +0.0845
- `Day_of_Week`: +0.0662
- `Rainfall_mm`: +0.0306
- `Scheduled_Departure_Hour`: +0.0146
- `Visibility_km`: -0.0081
- `Cloud_Cover_pct`: +0.0062
- `Wind_Speed_kmh`: +0.0046
- `Scheduled_Departure_Minute`: +0.0034
- `Humidity_pct`: +0.0031
- `Month`: -0.0010

## 5. Categorical Cardinality
- `Airline`: 9 unique values
- `Flight_Number`: 50854 unique values
- `Origin_Airport`: 86 unique values
- `Destination_Airport`: 86 unique values
- `Weather`: 4 unique values
