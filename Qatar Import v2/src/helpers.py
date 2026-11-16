# helpers.py
# Small shared functions used by more than one notebook.
# Kept short on purpose: metrics, the walk-forward loop, and the chart style.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEED = 42  # fixed seed so every run gives the same numbers

# ---------------------------------------------------------------
# Chart style (same look in every notebook)
# ---------------------------------------------------------------
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY = "#898781"

def set_style():
    plt.rcParams.update({
        "figure.figsize": (10, 4),
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c3c2b7",
        "axes.grid": True,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "font.size": 10,
    })

# Regime periods (used for shading in charts and for the flag features)
REGIMES = {
    "Blockade": ("2017-06-01", "2020-12-01"),
    "COVID":    ("2020-03-01", "2021-12-01"),
    "FIFA":     ("2022-01-01", "2022-12-01"),
}

def shade_regimes(ax):
    # light grey bands on a time axis so every chart shows the same periods
    for name, (start, end) in REGIMES.items():
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=GREY, alpha=0.12, lw=0)
        ax.text(pd.Timestamp(start), 1.01, name, transform=ax.get_xaxis_transform(),
                fontsize=8, color="#52514e")

# ---------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------
def report(name, y_true, y_pred):
    # MAE and RMSE are in tonnes; MAPE is in percent.
    # Same idea as the report() function in Lab 06.
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    err = y_true - y_pred
    return {"model": name,
            "MAE (t)": np.mean(np.abs(err)),
            "RMSE (t)": np.sqrt(np.mean(err ** 2)),
            "MAPE (%)": 100 * np.mean(np.abs(err) / y_true)}

# ---------------------------------------------------------------
# Walk-forward (sliding) validation
# ---------------------------------------------------------------
def walk_forward(data, features, make_model, months, window=None):
    # For each month t in `months`:
    #   1. train on the `window` months just before t (None = all months before t)
    #   2. predict month t (one month ahead)
    #   3. slide to the next month
    # The model learns log(weight); predictions are turned back into tonnes.
    rows = []
    for t in months:
        train = data[data["date"] < t]
        if window is not None:
            train = train[train["date"] >= t - pd.DateOffset(months=window)]
        test = data[data["date"] == t]
        model = make_model()
        model.fit(train[features], train["log_w"])
        pred = np.exp(model.predict(test[features]))
        rows.append(pd.DataFrame({"date": t, "group": test["group"].values,
                                  "actual": test["w"].values, "pred": pred}))
    return pd.concat(rows, ignore_index=True)
