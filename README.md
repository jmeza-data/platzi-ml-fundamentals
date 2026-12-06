# Machine Learning Fundamentals: Cebollitas FC

An end-to-end machine learning workflow applied to football match data from a fictional club, Cebollitas FC: data preparation, exploratory analysis, feature scaling, feature engineering and feature selection.

> Coursework and practice from Platzi's *Machine Learning Fundamentals* course, extended with my own notes, experiments and an independent practice project. **Work in progress:** modeling and evaluation are next.

## Pipeline

```
Preparation → Exploration → Scaling → Feature engineering → Feature selection → Modeling (next)
```

| # | Notebook | Stage | What it covers |
|---|---|---|---|
| 02 | `02_preparacion.ipynb` | Data preparation | Missing values, duplicates, date parsing, one-hot encoding |
| 03 | `03_exploracion_datos_cebollitas.ipynb` | Exploratory analysis | Descriptive statistics, histograms, boxplots, scatterplots, correlation heatmap |
| 04 | `04_escalado_datos_cebollitas.ipynb` | Feature scaling | Normalization (`MinMaxScaler`) vs. standardization (`StandardScaler`) |
| 05 | `05_ingenieria_caracteristicas_cebollitas.ipynb` | Feature engineering | Derived features (goal difference, shots-to-possession ratio) and their correlations |
| 06 | `06_seleccion_caracteristicas_cebollitas.ipynb` | Feature selection | Univariate selection (`SelectKBest`, `f_regression`) vs. decision-tree feature importance, with experiments on overfitting and reliability |

### Independent practice project

`05_practica_evaluacion.ipynb` applies the full workflow from scratch to a new dataset of fruit sales across store branches (`ventas_frutas.csv`), including deliberately injected missing values, duplicates and invalid dates.

## Key findings so far

- None of the candidate features has a statistically significant linear relationship with home goals (all p-values > 0.05; strongest correlation r = 0.17).
- An unconstrained decision tree memorizes the 100 matches (14 levels, 67 leaves): R² of 0.82 on training data but -1.16 in 5-fold cross-validation, so its feature importances are unstable and should not be trusted.
- Neither selection method depends on feature scale: correlation is scale-invariant and trees only compare thresholds.

## Getting started

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

The Cebollitas FC datasets (`partidos_cebollitas.csv` and derived files) belong to the course and are available in the [original course repository](https://github.com/platzi/machine-learning). Place them next to the notebooks to run them. The practice dataset `ventas_frutas.csv` is synthetic and included here.

## Tools

Python · pandas · NumPy · Matplotlib · seaborn · scikit-learn · Jupyter

## Acknowledgements

Course material and datasets by [Platzi](https://platzi.com). Notebooks are in Spanish; an English write-up will accompany the final version.
