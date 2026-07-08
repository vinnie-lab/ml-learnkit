from .data import Data
class Reader:
    def __init__(self):
        self.data = {}

    def read_lists(self, lists, columns):

        if len(lists) != len(columns):
            raise ValueError("Columns don't match.")

        lengths = {len(lst) for lst in lists}

        if len(lengths) != 1:
            raise ValueError("All lists must have the same length.")

        data = dict(zip(columns, lists))

        return Data(data)
