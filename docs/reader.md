# Reader Class

**Navigation:** [Main README](https://github.com/vinnie-lab/ml-learnkit) | [Data Class](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/data.md) | [SimpleLinearRegressor](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/regression.md)

## Overview

The Reader class is a utility for loading raw Python lists into a structured Data object. It validates that all lists have equal length and that the number of column names matches the number of lists.

## Class: Reader

### Initialization

Create a new Reader instance with no arguments:

```python
from ml_learnkit import Reader
reader = Reader()
```

## Methods

### read_lists(lists, columns)

Loads parallel lists into a Data container with named columns.

**Parameters**

lists (list of lists)
One list per variable. All lists must be the same length.

columns (list of strings)
Column names, one per list. Length must match the number of lists.

**Returns**

A Data instance containing the loaded data.

**Raises**

ValueError
If the number of lists does not match the number of column names, or if lists have unequal lengths.

**Description**

This method accepts any number of parallel Python lists and combines them into a single Data object. Each list becomes a column. All lists must have the same number of elements; a ValueError is raised if they do not. The order of lists and column names must correspond.

**Example Usage**

Load advertising spend and sales data:

```python
spend  = [10, 15, 20, 25, 30]
sales  = [22, 28, 35, 40, 48]

reader = Reader()
data = reader.read_lists(
    lists=[spend, sales],
    columns=["Spend", "Sales"]
)
```

## Related Documentation

For details on inspecting and querying the loaded data, see [Data Class](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/data.md).

For a complete workflow example, see [SimpleLinearRegressor](https://github.com/vinnie-lab/ml-learnkit/blob/main/docs/regression.md).

For the overall package overview, see [Main README](https://github.com/vinnie-lab/ml-learnkit).
