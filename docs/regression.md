# SimpleLinearRegressor Class

**Navigation:** [Main README](https://github.com/vinnie-lab/ml-learnkit) | [Reader Class](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/reader.md) | [Data Class](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/data.md)

## Overview

SimpleLinearRegressor fits a simple (one-predictor) ordinary least squares regression model. The regression equation is **Ŷ = b₀ + b₁X**, where b₀ is the intercept and b₁ is the slope. All calculations are performed from first principles without relying on black-box estimators, making every computational step transparent for educational purposes.

## Class: SimpleLinearRegressor

### Initialization

Create a new regressor:

```python
from ml_learnkit import SimpleLinearRegressor
model = SimpleLinearRegressor()
```

## Methods

### fit(X, y)

Fits the regression model and computes all intermediate sums and statistics.

**Parameters**

X (list of floats)
Predictor (independent variable) values.

y (list of floats)
Response (dependent variable) values.

**Returns**

self (allows method chaining)

**Raises**

ValueError
If X and y have different lengths.

**Description**

Computes the regression coefficients (intercept b₀ and slope b₁) and all supporting sums of squares. This method must be called before any other statistical or diagnostic method.

Calling fit() again resets the previous model state before recalculating the regression.

### predict(X)

Generates predictions from the fitted regression equation.

**Parameters**

X (list of floats)
Predictor values to score.

**Returns**

List of predicted Y values.

**Raises**

ValueError
If the model has not been fitted yet.

### test(X, y)

Evaluates the fitted model on a test set without changing the training metrics.

**Parameters**

X (list of floats)
Predictor values from the test set.

y (list of floats)
Observed response values from the test set.

**Returns**

A dictionary containing predictions and hold-out metrics:

```python
{
    "predictions": list,
    "mae": float,
    "mse": float,
    "rmse": float,
    "r_squared": float | None
}
```

**Description**

This method uses the coefficients learned during fit() and reports hold-out error metrics while leaving the model's regression table, ANOVA values, and diagnostics based on the training set.

### equation()

Returns the fitted regression equation as a formatted string.

**Returns**

A string in the form "Y = {intercept} + {slope}x"

**Example Output**

```
Y = 0.3452 + 1.9231x
```

### table()

Returns a PrettyTable containing the computation worksheet.

**Returns**

A PrettyTable with columns: X, X², Y, Y², XY, (X−X̄)², (Y−Ȳ)², and a final row with column totals (Σ).

**Description**

Displays the intermediate calculations used to fit the model. For datasets with more than 15 rows, shows the first 5 and last 5 with an ellipsis row between them.

### t_statistics()

Computes the standard error and t-statistic for both regression coefficients.

**Returns**

A dictionary with the following structure:

```
{
    "Intercept": {
        "coefficient": float,
        "standard_error": float,
        "t": float
    },
    "Slope": {
        "coefficient": float,
        "standard_error": float,
        "t": float
    }
}
```

**Description**

Used internally by regression_table() and p_value(). The standard errors are computed using the mean squared error and the sum of squared deviations in X.

### p_value()

Computes two-tailed p-values for both regression coefficients using the t-distribution.

**Returns**

A dictionary with the following structure:

```
{
    "Intercept": {
        "t": float,
        "p_value": float
    },
    "Slope": {
        "t": float,
        "p_value": float
    }
}
```

**Description**

Degrees of freedom = n − 2. P-values are computed as 2 × (1 − CDF(|t|)) using scipy.stats.t.

### regression_table()

Prints a formatted coefficients table (SPSS/statsmodels style).

**Description**

Displays:
- Predictor names
- Regression coefficient (B)
- Standard error
- Beta (standardized coefficient)
- t-statistic
- p-value (P>|t|)

Includes rows for the constant (intercept) and the independent variable (slope).

### statistics()

Prints a model summary block.

**Description**

Displays sample size (N), correlation coefficient (R), coefficient of determination (R²), adjusted R², and standard error of estimate.

### anova()

Prints the ANOVA table for the fitted regression.

**Description**

Displays:
- Regression row: SSR, df = 1, MSR, F-statistic, p-value
- Residual row: SSE, df = n − 2, MSE
- Total row: SST, df = n − 1

The F-statistic is computed as MSR / MSE and the p-value from the F-distribution with 1 and n−2 degrees of freedom.

### plot()

Renders six diagnostic plots in a 2 × 3 grid using seaborn and matplotlib.

**Description**

Plots displayed:

1. **Scatter + Regression Line** (Row 1, Col 1): Data points with the fitted line and 95% standard error band.
2. **Residuals vs Fitted** (Row 1, Col 2): Residuals plotted against fitted values with a lowess trend curve.
3. **Normal Q-Q Plot** (Row 1, Col 3): Standardized residuals vs theoretical quantiles to check normality.
4. **Scale-Location** (Row 2, Col 1): Square root of standardized residuals vs fitted values to check homoscedasticity.
5. **Residuals vs Leverage** (Row 2, Col 2): Standardized residuals vs leverage with Cook's distance contours at 0.5 and 1.0.
6. **Residual Histogram** (Row 2, Col 3): Distribution of residuals with kernel density estimate overlay.

All plots are generated using seaborn for consistent styling.

## Usage Example

```python
from ml_learnkit import Reader, Split, SimpleLinearRegressor

# Load data
reader = Reader()
data = reader.read_lists(
    lists=[[1, 2, 3, 4, 5], [2.1, 4.0, 5.9, 8.2, 9.8]],
    columns=["X", "Y"]
)

# Split data
splitter = Split()
dataset = splitter.split(data.get("X"), data.get("Y"), test_size=0.4)

# Fit model
model = SimpleLinearRegressor()
model.fit(dataset["X_train"], dataset["y_train"])

# Test model
test_results = model.test(dataset["X_test"], dataset["y_test"])

# View results
print(model.equation())
print(test_results)
model.regression_table()
model.anova()
model.plot()
```

## Model Details

The simple linear regression model minimizes the sum of squared residuals (SSE). The regression coefficients are estimated using the normal equations:

**b₁ = (n × ΣXY − ΣX × ΣY) / (n × ΣX² − (ΣX)²)**

**b₀ = Ȳ − b₁ × X̄**

The ANOVA decomposition partitions total sum of squares (SST) into regression sum of squares (SSR) and error sum of squares (SSE).

## Related Documentation

For loading data into the regressor, see [Reader Class](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/reader.md) and [Data Class](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/data.md).

For the overall package overview, see [Main README](https://github.com/vinnie-lab/ml-learnkit).
