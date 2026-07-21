# Split Class

**Navigation:** [Main README](https://github.com/vinnie-lab/ml-learnkit) | [Reader Class](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/reader.md) | [Data Class](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/data.md) | [SimpleLinearRegressor](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/regression.md)

## Overview

Split divides predictor and response lists into train and test sets so you can fit a model on one subset and evaluate it on another.

## Class: Split

### Initialization

```python
from ml_learnkit import Split
splitter = Split()
```

## Methods

### split(X, y, test_size)

Splits the dataset into training and testing subsets.

**Parameters**

X (list of floats)
Predictor values.

y (list of floats)
Response values.

test_size (float)
Fraction of observations reserved for testing. Must be greater than 0 and less than 1.

**Returns**

A dictionary with four keys:

```python
{
    "X_train": list,
    "X_test": list,
    "y_train": list,
    "y_test": list,
}
```

**Raises**

ValueError
If X and y do not have the same length.

ValueError
If test_size is less than or equal to 0, or greater than or equal to 1.

ValueError
If fewer than 2 observations are provided.

## Usage Example

```python
from ml_learnkit import Reader, Split, SimpleLinearRegressor

reader = Reader()
data = reader.read_lists(
    lists=[[1, 2, 3, 4, 5], [2.1, 4.0, 5.9, 8.2, 9.8]],
    columns=["X", "Y"]
)

splitter = Split()
dataset = splitter.split(data.get("X"), data.get("Y"), test_size=0.4)

model = SimpleLinearRegressor()
model.fit(dataset["X_train"], dataset["y_train"])

test_results = model.test(dataset["X_test"], dataset["y_test"])

print(model.equation())
print(test_results)
```