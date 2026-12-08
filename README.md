# Jet Engine Remaining Useful Life (RUL) Prediction

Predicting how many flight cycles a turbofan engine has left before failure, using the **NASA C-MAPSS FD001** dataset.

This is the final project for the course *Introduction to Data Science with Python*. The full analysis is in a single Jupyter notebook. The notebook text is in Turkish.

## Results

All modeling decisions were made on a validation set. The test set was used only for final evaluation.

| Model | Test RMSE | Test R² | Test MAE | NASA score |
|---|---|---|---|---|
| Random Forest, raw sensors (first test) | 17.63 | – | – | 748 |
| **LightGBM, Kalman-filtered features (final)** | **11.96** | **0.917** | **9.10** | **220** |

- RMSE dropped by 32% and the NASA score by 71%.
- A Wilcoxon signed-rank test on per-engine absolute errors shows that the improvement is statistically significant (p = 0.0069).

## Dataset

**FD001** is the simplest of the four C-MAPSS subsets:
- 100 training engines and 100 test engines.
- One operating condition (sea level).
- One fault mode: degradation of the high-pressure compressor (HPC).

Each row is one flight cycle of one engine, with 3 operational settings and 21 sensor readings. In the training set every engine runs until failure. In the test set the series stop at some point before failure, and the true RUL values are provided separately.

The data comes from the [NASA Prognostics Center of Excellence Data Set Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) ("Turbofan Engine Degradation Simulation"). The notebook expects these files in a `data/` folder:

```
data/train_FD001.txt
data/test_FD001.txt
data/RUL_FD001.txt
```

## Method

1. **Target.** RUL = last cycle − current cycle, capped at 125. Early in an engine's life no degradation is visible, so an exact RUL cannot be learned there.
2. **Feature selection.**
   - Removed 7 columns that have a single value in FD001.
   - Kept 14 sensors.
   - Sensor meanings follow Saxena et al. (2008), Table 2.
3. **Exploratory analysis.**
   - Engine lifetime distribution.
   - IQR outlier check.
   - Sensor trends approaching failure.
   - Correlation with RUL.
   - A heatmap showing at which RUL each sensor starts to change.
4. **Engine-based split.**
   - Train/validation is split by engine ID (80 / 20 engines), not by row, so cycles of the same engine never appear in both sets.
   - Cross-validation uses `GroupKFold` grouped by engine.
5. **Models compared.**
   - Linear models: linear regression, Ridge, Lasso.
   - PCA was used to examine the structure of the sensors.
   - KNN and SVR.
   - Tree ensembles: Random Forest, XGBoost, LightGBM.
   - Hyperparameters were tuned with `GridSearchCV`.
6. **Kalman filter features.**
   - Sensor readings are noisy.
   - A local linear trend Kalman filter (level + slope) is applied to each engine's sensor series, producing smoothed levels and degradation slopes as new features.
7. **Evaluation.**
   - Metrics: RMSE, R², MAE and the asymmetric NASA scoring function, which penalizes late predictions more than early ones.
   - A Wilcoxon signed-rank test compares the first and final models.

## How to run

Python 3.11 was used.

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost lightgbm statsmodels
```

Put the data files in `data/`, open `analiz.ipynb` in Jupyter, and run all cells.

## References

- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *International Conference on Prognostics and Health Management.*
- Frederick, D. K., DeCastro, J. A., & Litt, J. S. (2007). *User's Guide for the Commercial Modular Aero-Propulsion System Simulation (C-MAPSS).* NASA/TM-2007-215026.
- Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering*, 82(1), 35–45.
- Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and the Kalman Filter.* Cambridge University Press.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
- Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS.*

The full reference list is at the end of the notebook.
