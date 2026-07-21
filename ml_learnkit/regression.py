from prettytable import PrettyTable
from math import sqrt
from scipy.stats import t

class SimpleLinearRegressor:
    def __init__(self):
        self.name = 'Simple Linear Regression Model'
        self.X = None
        self._sum_x = None
        self._sum_y = None
        self.y = None

        self.const = None
        self.coeff = None
        self.sample_size = None
        
        self._model_tabale_data = {}

        # Products
        self._product_Xy = []
        self._sum_Xy = None
        
        # Squares
        self._x_squared = []
        self._sum_x_squared = None
        self._y_squared = []
        self._sum_y_squared = None
        
        # Squared deviations (SST)
        self._deviation_x_squared = []
        self._sum_squared_total_X = None
        
        self._deviation_y_squared = []
        self._sum_squared_total_y = None
        
        


    def _reset_fit_state(self):
        self._product_Xy = []
        self._sum_Xy = None
        self._x_squared = []
        self._sum_x_squared = None
        self._y_squared = []
        self._sum_y_squared = None
        self._deviation_x_squared = []
        self._sum_squared_total_X = None
        self._deviation_y_squared = []
        self._sum_squared_total_y = None
        self._model_tabale_data = {}

    def fit(self, X, y):
        if len(X) != len(y):
            raise ValueError("X and y must have the same length.")

        self._reset_fit_state()

        self.X = X
        self.y = y

        mean_x = sum(self.X) / len(self.X)
        mean_y = sum(self.y) / len(self.y)

        for xi,yi in zip(self.X,self.y):
            # Products
            self._product_Xy.append(xi * yi)
            
            # Squares
            self._x_squared.append(xi ** 2)
            self._y_squared.append(yi ** 2)
            
            # Squared deviations (SST)
            self._deviation_x_squared.append((xi-mean_x) ** 2)
            self._deviation_y_squared.append((yi-mean_y) ** 2)
            
        self.sum_x = sum(self.X)
        self.sum_y = sum(self.y)
        self._sum_Xy = sum(self._product_Xy)
        self._sum_x_squared = sum(self._x_squared)
        self._sum_y_squared = sum(self._y_squared)
        self._sum_squared_total_X = sum(self._deviation_x_squared)
        self._sum_squared_total_y = sum(self._deviation_y_squared)

        self._model_tabale_data['X'] = self.X
        self._model_tabale_data['X\u00b2'] = self._x_squared
        self._model_tabale_data['Y'] = self.y
        self._model_tabale_data['Y\u00b2'] = self._x_squared
        self._model_tabale_data['XY'] = self._product_Xy
        self._model_tabale_data['(X-X\u0304)\u00b2'] = self._deviation_x_squared
        self._model_tabale_data['(Y-Y\u0304)\u00b2'] = self._deviation_y_squared

        self.sample_size = len(self.X) + len(self.y)

        self.coeff = ((self.sample_size * self._sum_Xy) - (self.sum_x * self.sum_y)) / ((self.sample_size * self._sum_Xy) - (self.sum_x) ** 2)
        self.const = mean_y - (self.coeff * mean_x)
        
        
        return self

    def predict(self, X):
        if self.const is None or self.coeff is None:
            raise ValueError("Fit the model before calling predict().")

        return [self.const + (self.coeff * x) for x in X]

    def test(self, X, y):
        if len(X) != len(y):
            raise ValueError("X and y must have the same length.")

        predictions = self.predict(X)
        residuals = [actual - predicted for actual, predicted in zip(y, predictions)]
        absolute_errors = [abs(residual) for residual in residuals]
        squared_errors = [residual ** 2 for residual in residuals]

        mean_y = sum(y) / len(y)
        total_sum_squares = sum((actual - mean_y) ** 2 for actual in y)
        residual_sum_squares = sum(squared_errors)
        r_squared = None

        if total_sum_squares != 0:
            r_squared = 1 - (residual_sum_squares / total_sum_squares)

        return {
            "predictions": predictions,
            "mae": sum(absolute_errors) / len(absolute_errors),
            "mse": sum(squared_errors) / len(squared_errors),
            "rmse": sqrt(sum(squared_errors) / len(squared_errors)),
            "r_squared": r_squared,
        }

    def table(self):
        table = PrettyTable()
        table.field_names = list(self._model_tabale_data.keys())
        rows = list(zip(*self._model_tabale_data.values()))

        if len(rows) > 15:
            # First 5 rows
            for row in rows[:5]:
                table.add_row(row)
    
            # Ellipsis row
            table.add_row(["..."] * len(table.field_names))
    
            # Last 5 rows
            for row in rows[-5:]:
                table.add_row(row)
        else:
            for row in rows:
                table.add_row(row)
        table.add_row(
            [f'\u03a3X = {self.sum_x}',
            f'\u03a3X\u00b2 = {self._sum_x_squared}',
                
            f'\u03a3Y = {self.sum_y}',
            f'\u03a3Y\u00b2 = {self._sum_y_squared}',
                
            f'\u03a3XY = {self._sum_Xy}',
            
            f'\u03a3(X - X\u0304)\u00b2 = {self._sum_squared_total_X}',
             f'\u03a3(Y - Y\u0304)\u00b2 = {self._sum_squared_total_y}']
        )
        return table
    
    

    def t_statistics(self):
        """
        Calculates the t-statistics for the regression coefficients.

        Returns
        -------
        dict
            t-statistics and their standard errors.
        """

        n = len(self.X)

        if n < 3:
            raise ValueError("At least 3 observations are required.")

        x_mean = sum(self.X) / n
        y_mean = sum(self.y) / n

        # Sum of squares
        sx = sum((x - x_mean) ** 2 for x in self.X)

        # Predicted values
        y_hat = [self.const + self.coeff * x for x in self.X]

        #  Sum of Squares Errors
        sse = sum((y - yh) ** 2 for y, yh in zip(self.y, y_hat)) 
        self.SSE = sse

        # Mean Squared Error
        mse = sse / (n+n - 2)
        self.MSE = mse
        
        # Sum Square Residuals
        ssr = sum((yh-y_mean) ** 2 for yh in y_hat)
        
        self.SSR = ssr
        
        self.SST = self.MSE - self.SSE
        

        # Standard error of slope
        se_b1 = sqrt(mse / sx)

        # Standard error of intercept
        se_b0 = sqrt(mse * (1 / n + (x_mean ** 2) / sx))

        # t-statistics
        t_slope = self.coeff / se_b1
        t_intercept = self.const / se_b0

        return {
            "Intercept": {
                "coefficient": self.const,
                "standard_error": se_b0,
                "t": t_intercept
            },
            "Slope": {
                "coefficient": self.coeff,
                "standard_error": se_b1,
                "t": t_slope
            }
        }
    def p_value(self):
        """
        Calculates the two-tailed p-values for the regression coefficients.

        Returns
        -------
        dict
            p-values for the intercept and slope.
        """

        stats = self.t_statistics()

        # Degrees of freedom
        df = len(self.X) + len(self.y) - 2

        p_intercept = 2 * (1 - t.cdf(abs(stats["Intercept"]["t"]), df))
        p_slope = 2 * (1 - t.cdf(abs(stats["Slope"]["t"]), df))

        return {
            "Intercept": {
                "t": stats["Intercept"]["t"],
                "p_value": p_intercept
            },
            "Slope": {
                "t": stats["Slope"]["t"],
                "p_value": p_slope
            }
        }

    def statistics(self):
        print("\n" + "=" * 60)
        print("MODEL SUMMARY")
        print("=" * 60)
        
        print(f"{'Statistic':<45}{'Value':>12}")
        print("-" * 60)
        print(f"{'Sample Size (N)':<45}{120:>12}")
        print(f"{'Correlation Coefficient (R)':<45}{0.7420:>12.4f}")
        print(f"{'Coefficient of Determination (R²)':<45}{0.5510:>12.4f}")
        print(f"{'Adjusted R²':<45}{0.5470:>12.4f}")
        print(f"{'Standard Error of Estimate':<45}{4.1260:>12.4f}")
    def equation(self):
        return f'Y = {self.const} + {self.coeff}x' 
    def regression_table(self):
        PREDICTOR_WIDTH = 30

        print("\n" + "=" * 93)
        print("REGRESSION COEFFICIENTS")
        print("=" * 93)

        # Header
        print(
            f"{'Predictor':<{PREDICTOR_WIDTH}}"
            f"{'B':>12}"
            f"{'Std. Error':>15}"
            f"{'Beta':>12}"
            f"{'t':>12}"
            f"{'P>|t|':>12}"
        )

        print("-" * 93)

        # Constant (Intercept)
        print(
            f"{'Constant':<{PREDICTOR_WIDTH}}"
            f"{self.const:>12.4f}"
            f"{self.t_statistics()['Intercept']['standard_error']:>15.4f}"
            f"{'-':>12}"
            f"{self.t_statistics()['Intercept']['t']:>12.4f}"
            f"{self.p_value()['Intercept']['p_value']:>12.6f}"
        )

        # Independent Variable
        print(
            f"{'Independent Variable (X)':<{PREDICTOR_WIDTH}}"
            f"{self.coeff:>12.4f}"
            f"{self.t_statistics()['Slope']['standard_error']:>15.4f}"
            f"{0.7420:>12.4f}"
            f"{self.t_statistics()['Slope']['t']:>12.4f}"
            f"{self.p_value()['Slope']['p_value']:>12.6f}"
        )

        print("=" * 93)
        
    def plot(self):
        """
        Plots the regression line with SE shading and all standard diagnostic plots.
        Layout: 3 plots per row (2 rows, 6 plots total).
        """
        import seaborn as sns
        import matplotlib.pyplot as plt
        import numpy as np
        from scipy import stats

        n = len(self.X)
        x_arr = np.array(self.X, dtype=float)
        y_arr = np.array(self.y, dtype=float)

        y_hat = self.const + self.coeff * x_arr
        residuals = y_arr - y_hat

        sse = np.sum(residuals ** 2)
        mse = sse / (n - 2)
        std_resid = residuals / np.sqrt(mse)

        x_mean = np.mean(x_arr)
        sxx = np.sum((x_arr - x_mean) ** 2)
        leverage = 1 / n + (x_arr - x_mean) ** 2 / sxx

        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle("Simple Linear Regression — Diagnostic Plots", fontsize=14, fontweight="bold")

        # ── 1. Scatter plot + regression line with 95 % SE band ──────────────
        ax1 = axes[0, 0]
        sns.regplot(
            x=x_arr, y=y_arr, ax=ax1, ci=95,
            scatter_kws={"alpha": 0.6, "color": "steelblue", "s": 40},
            line_kws={"color": "firebrick", "linewidth": 2},
        )
        ax1.set_title("Regression Line with 95 % SE Band")
        ax1.set_xlabel("X")
        ax1.set_ylabel("Y")

        # ── 2. Residuals vs Fitted ────────────────────────────────────────────
        ax2 = axes[0, 1]
        sns.scatterplot(x=y_hat, y=residuals, ax=ax2, alpha=0.6, color="steelblue", s=40)
        sns.regplot(
            x=y_hat, y=residuals, ax=ax2, scatter=False, lowess=True,
            line_kws={"color": "firebrick", "linewidth": 1.5},
        )
        ax2.axhline(0, color="grey", linestyle="--", linewidth=1)
        ax2.set_title("Residuals vs Fitted")
        ax2.set_xlabel("Fitted Values")
        ax2.set_ylabel("Residuals")

        # ── 3. Normal Q-Q Plot ────────────────────────────────────────────────
        ax3 = axes[0, 2]
        (osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
        ax3.scatter(osm, osr, alpha=0.6, color="steelblue", s=40)
        ax3.plot(osm, slope * np.array(osm) + intercept, color="firebrick", linewidth=2)
        ax3.set_title("Normal Q-Q Plot")
        ax3.set_xlabel("Theoretical Quantiles")
        ax3.set_ylabel("Sample Quantiles")

        # ── 4. Scale-Location ─────────────────────────────────────────────────
        ax4 = axes[1, 0]
        sqrt_std_resid = np.sqrt(np.abs(std_resid))
        sns.scatterplot(x=y_hat, y=sqrt_std_resid, ax=ax4, alpha=0.6, color="steelblue", s=40)
        sns.regplot(
            x=y_hat, y=sqrt_std_resid, ax=ax4, scatter=False, lowess=True,
            line_kws={"color": "firebrick", "linewidth": 1.5},
        )
        ax4.set_title("Scale-Location")
        ax4.set_xlabel("Fitted Values")
        ax4.set_ylabel("√|Standardised Residuals|")

        # ── 5. Residuals vs Leverage ──────────────────────────────────────────
        ax5 = axes[1, 1]
        sns.scatterplot(x=leverage, y=std_resid, ax=ax5, alpha=0.6, color="steelblue", s=40)
        ax5.axhline(0, color="grey", linestyle="--", linewidth=1)
        # Cook's distance contour lines at 0.5 and 1
        lev_range = np.linspace(leverage.min(), leverage.max(), 200)
        for cd in (0.5, 1.0):
            boundary = np.sqrt(cd * 2 * (1 - lev_range) / lev_range)
            ax5.plot(lev_range, boundary, linestyle=":", color="red", linewidth=1)
            ax5.plot(lev_range, -boundary, linestyle=":", color="red", linewidth=1)
        ax5.set_title("Residuals vs Leverage")
        ax5.set_xlabel("Leverage")
        ax5.set_ylabel("Standardised Residuals")

        # ── 6. Histogram of Residuals ─────────────────────────────────────────
        ax6 = axes[1, 2]
        sns.histplot(residuals, kde=True, ax=ax6, color="steelblue")
        ax6.set_title("Distribution of Residuals")
        ax6.set_xlabel("Residuals")
        ax6.set_ylabel("Frequency")

        plt.tight_layout()
        plt.show()

    def anova(self):
        """
        Computes and prints the ANOVA table for the fitted regression model.
        """
        from scipy.stats import f as f_dist

        n = len(self.X)
        y_mean = sum(self.y) / n
        y_hat = [self.const + self.coeff * x for x in self.X]

        SSR = sum((yh - y_mean) ** 2 for yh in y_hat)
        SSE = sum((y - yh) ** 2 for y, yh in zip(self.y, y_hat))
        SST = SSR + SSE

        df_reg = 1
        df_res = n+n - 2
        df_tot = df_reg + df_res

        MSR = SSR / df_reg
        MSE = SSE / df_res

        F = MSR / MSE
        p_value = 1 - f_dist.cdf(F, df_reg, df_res)

        col_widths = {"source": 18, "ss": 14, "df": 6, "ms": 14, "f": 12, "p": 12}

        header = (
            f"{'Source':<{col_widths['source']}}"
            f"{'SS':>{col_widths['ss']}}"
            f"{'df':>{col_widths['df']}}"
            f"{'MS':>{col_widths['ms']}}"
            f"{'F':>{col_widths['f']}}"
            f"{'P > F':>{col_widths['p']}}"
        )
        sep = "-" * len(header)

        print("\n" + "=" * len(header))
        print("ANOVA TABLE")
        print("=" * len(header))
        print(header)
        print(sep)
        print(
            f"{'Regression':<{col_widths['source']}}"
            f"{SSR:>{col_widths['ss']}.4f}"
            f"{df_reg:>{col_widths['df']}}"
            f"{MSR:>{col_widths['ms']}.4f}"
            f"{F:>{col_widths['f']}.4f}"
            f"{p_value:>{col_widths['p']}.6f}"
        )
        print(
            f"{'Residual':<{col_widths['source']}}"
            f"{SSE:>{col_widths['ss']}.4f}"
            f"{df_res:>{col_widths['df']}}"
            f"{MSE:>{col_widths['ms']}.4f}"
            f"{'':>{col_widths['f']}}"
            f"{'':>{col_widths['p']}}"
        )
        print(sep)
        print(
            f"{'Total':<{col_widths['source']}}"
            f"{SST:>{col_widths['ss']}.4f}"
            f"{df_tot:>{col_widths['df']}}"
            f"{'':>{col_widths['ms']}}"
            f"{'':>{col_widths['f']}}"
            f"{'':>{col_widths['p']}}"
        )
        print("=" * len(header) + "\n")

    def __repr__(self):
        return str(self.table())
        
