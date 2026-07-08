# ml-learnkit

A lightweight Python toolkit for machine learning and statistical analysis, designed for education. It exposes every intermediate calculation so you can follow along with the maths, not just get an answer.

## About the Author

**Vincent Amonde**

Intern, Big Data Engineering and Machine Learning at Safaricom PLC | 4th Year Student, Maseno University — Bachelor of Mathematical Sciences with IT | 3rd Year Student, The Open University of Kenya — Bachelor of Data Science

Email: vinnyamonde@gmail.com


## Features

Load raw Python lists into structured data objects with tabular display. Build a simple linear regression model from first principles without black-box estimators. Access regression coefficients with standard errors, t-statistics, and p-values. Generate ANOVA tables with all sum-of-squares and mean-square decompositions. Render six diagnostic plots in a single call with 95% confidence bands, residual analysis, and influence diagnostics via seaborn.

## Installation

Install from PyPI:

```bash
pip install ml-learnkit
```

Requires Python > 3.10.


## Quick Start

```python
from ml_learnkit import Reader, SimpleLinearRegressor

# Load data
reader = Reader()
data = reader.read_lists(
    lists=[[1, 2, 3, 4, 5], [2.1, 4.0, 5.9, 8.2, 9.8]],
    columns=["X", "Y"]
)

# Inspect
data.show()

# Fit model
model = SimpleLinearRegressor()
model.fit(data.get("X"), data.get("Y"))

# View results
print(model.equation())
model.regression_table()
model.anova()
model.plot()
```

## Documentation

Complete documentation for each component:

[Reader Class](docs/reader.md) — Load data from Python lists into structured containers.

[Data Class](docs/data.md) — Inspect and query tabular data with formatted output.

[SimpleLinearRegressor](docs/regression.md) — Fit and diagnose simple linear regression models.

## Core Concepts

ml-learnkit implements ordinary least squares (OLS) regression with full transparency. Every calculation step is exposed: computation worksheets, intermediate sums of squares, standard errors, test statistics, and diagnostic plots. This educational design lets you verify each result against your own calculations or textbook examples.

The toolkit computes:

Regression coefficients (intercept b₀ and slope b₁), standard errors and t-statistics for both coefficients, two-tailed p-values from the t-distribution, ANOVA decomposition (SSR, SSE, SST, MSR, MSE, F-statistic), and six diagnostic plots (fitted line, residuals, Q-Q, scale-location, leverage, histogram).

## Contributing

Contributions are welcome. You reach out via 
Email: vinnyamonde@gmail.com



