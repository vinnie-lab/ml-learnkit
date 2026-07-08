from prettytable import PrettyTable

class Data:
    def __init__(self, data):
        self._data = data  # dictionary

    @property
    def rows(self):
        return list(zip(*self._data.values()))

    def _make_table(self, rows):
        table = PrettyTable()
        table.field_names = list(self._data.keys())

        for row in rows:
            table.add_row(row)

        return table
    def get(self, column):
        if column not in self._data:
            raise ValueError(
                f"Column '{column}' not found. Choices are {list(self._data.keys())}"
            )

        return self._data[column]

    def show(self, n=5):
        """Show first n rows."""
        print(self._make_table(self.rows[:n]))

    def tail(self, n=5):
        """Show last n rows."""
        print(self._make_table(self.rows[-n:]))

    def __repr__(self):
        """Displayed when typing data or print(data)."""
        table = self._make_table(self.rows)

        if len(self.rows) > 5:
            return (
                f"Showing {len(self.rows)} rows.\n"

                f"{table}\n"
                
            )

        return str(table)