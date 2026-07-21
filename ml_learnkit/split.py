from math import ceil


class Split:
    def split(self, X, y, test_size):
        if len(X) != len(y):
            raise ValueError("X and y must have the same length.")

        if not 0 < test_size < 1:
            raise ValueError("test_size must be greater than 0 and less than 1.")

        if len(X) < 2:
            raise ValueError("At least 2 observations are required to split the dataset.")

        test_count = ceil(len(X) * test_size)
        test_count = min(max(test_count, 1), len(X) - 1)
        split_index = len(X) - test_count

        return {
            "X_train": X[:split_index],
            "X_test": X[split_index:],
            "y_train": y[:split_index],
            "y_test": y[split_index:],
        }