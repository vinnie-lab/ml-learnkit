# Data Class

**Navigation:** [Main README](https://github.com/vinnie-lab/ml-learnkit) | [Reader Class](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/reader.md) | [SimpleLinearRegressor](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/regression.md)

## Overview

The Data class is a structured tabular container built on top of a plain Python dictionary. It provides methods for displaying and accessing data with formatted output. Data instances are typically created by Reader.read_lists(), but can also be instantiated directly from a dictionary.

## Class: Data

### Initialization

Data is typically created via Reader:

```python
from ml_learnkit import Reader
reader = Reader()
data = reader.read_lists(
    lists=[[1, 2, 3], [4.1, 5.2, 6.3]],
    columns=["X", "Y"]
)
```

Or directly from a dictionary:

```python
from ml_learnkit.data import Data
data = Data({"X": [1, 2, 3], "Y": [4.1, 5.2, 6.3]})
```

## Methods

### show(n=5)

Displays the first n rows as a formatted table.

**Parameters**

n (int, optional)
Number of rows to display. Default is 5.

**Description**

Prints a PrettyTable containing the first n rows of data. Useful for previewing loaded data without printing all rows.

### tail(n=5)

Displays the last n rows as a formatted table.

**Parameters**

n (int, optional)
Number of rows to display. Default is 5.

**Description**

Prints a PrettyTable containing the last n rows of data. Commonly used to check the end of a dataset.

### get(column)

Returns the raw list for a named column.

**Parameters**

column (str)
The name of the column to retrieve.

**Returns**

A Python list of values from that column.

**Raises**

ValueError
If the column name does not exist in the data.

**Description**

Provides direct access to the underlying list for a column. This list can then be passed to other functions like SimpleLinearRegressor.fit().

**Example Usage**

Extract columns for regression analysis:

```python
x = data.get("Hours")
y = data.get("Score")

model = SimpleLinearRegressor()
model.fit(x, y)
```

## Properties

### rows

Returns all data as a list of tuples, where each tuple is one row.

```python
rows = data.rows
for row in rows:
    print(row)
```

## Related Documentation

For details on loading data, see [Reader Class](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/reader.md).

For fitting regression models with extracted data, see [SimpleLinearRegressor](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/regression.md).

For the overall package overview, see [Main README](https://github.com/vinnie-lab/ml-learnkit).
