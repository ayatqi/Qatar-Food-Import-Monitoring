"""Build the column-width figures for the IEEE report from the final (v4) project outputs.

Run from the repository root after the five notebooks in "Qatar_Import_v4" have been run:
    python report/make_report_figures.py

The figures show the same results as the notebooks, redrawn at one IEEE column width
(about 3.3 inches) with readable fonts and no titles (the captions are in the report).
"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")                      # draw to files only (no window)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V3 = Path("Qatar_Import_v4")   # final project folder
OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#f0efec"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
CRITICAL, GOOD = "#d03b3b", "#0ca30c"
W = 3.3  # inches, one IEEE column

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "lines.linewidth": 1.4, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def end_labels(ax, ends, x_text, gap):
    """Direct labels at the right end of each line, pushed apart so they don't overlap."""
    placed = []
    for label, x, y in sorted(ends, key=lambda t: t[2]):
        yt = max(y, placed[-1] + gap) if placed else y
        placed.append(yt)
        ax.annotate(label, (x, y), xytext=(x_text, yt), textcoords="data", va="center", fontsize=6, color=INK)


# Food rows of the 17 groups (same rule as Notebook 02: chapter 01 only meat animals 0102-0105)
rows = pd.read_csv(V3 / "data/processed/clean_rows_ch01_24.csv.gz", parse_dates=["date"], dtype={"hs_code": str})
groups = pd.read_csv(V3 / "data/processed/food_groups.csv")
food = rows[rows["chapter"].isin(groups["chapter"])]
food = food[(food["chapter"] != 1) | food["hs_code"].str[:4].isin(["0102", "0103", "0104", "0105"])].copy()
food["group"] = food["chapter"].map(groups.set_index("chapter")["group"])

# ---------------------------------------------------------------- Fig. 1: blockade and suppliers
BLOCKADE = ["Saudi Arabia", "United Arab Emirates", "Bahrain", "Egypt"]
f = food[food["date"] <= "2024-12-01"]          # exploration figure: development years only (2025 is the test year)
by_country = f.groupby(["date", "country"])["weight_kg"].sum().unstack(fill_value=0)
share = by_country.div(by_country.sum(axis=1), axis=0) * 100
lines = {"Saudi Arabia, UAE,\nBahrain, Egypt": share[BLOCKADE].sum(axis=1), "India": share["India"], "Iran": share["Iran"]}

fig, ax = plt.subplots(figsize=(W, 1.9))
ends = []
for (label, s), color in zip(lines.items(), [ORANGE, AQUA, BLUE]):
    sm = s.rolling(3, center=True).mean()
    ax.plot(sm.index, sm, color=color)
    ends.append((label, sm.index[-2], sm.iloc[-2]))
end_labels(ax, ends, pd.Timestamp("2025-03-01"), 5)
ax.axvline(pd.Timestamp("2017-06-01"), color=INK2, lw=0.8)
ax.annotate("Blockade\n(Jun 2017)", (pd.Timestamp("2017-06-01"), 39), xytext=(3, 0), textcoords="offset points",
            va="top", fontsize=6, color=INK2)
ax.axvline(pd.Timestamp("2021-01-01"), color=INK2, lw=0.8, ls=(0, (3, 2)))
ax.annotate("Al-Ula\n(Jan 2021)", (pd.Timestamp("2021-01-01"), 39), xytext=(3, 0), textcoords="offset points",
            va="top", fontsize=6, color=INK2)
ax.set_ylim(0, 40)
ax.set_xlim(pd.Timestamp("2014-01-01"), pd.Timestamp("2028-06-01"))
ax.set_xticks(pd.to_datetime([f"{y}-01-01" for y in range(2014, 2025, 2)]), [str(y) for y in range(2014, 2025, 2)])
ax.set_ylabel("Share of food weight (%)")
ax.set_xlabel("Year")
save(fig, "fig1_blockade_suppliers")

# ---------------------------------------------------------------- Fig. 2: training-window experiment
log = pd.read_csv(V3 / "outputs/experiment_log.csv")
order = ["6 months", "1 year", "3 years", "5 years", "all data"]
models = {"6.3b window": ("Random Forest", BLUE), "6.2 window": ("Linear Regression", ORANGE),
          "6.4b window": ("XGBoost", AQUA), "6.4a window": ("Gradient Boosting", YELLOW),
          "6.3a window": ("Decision Tree", MAGENTA)}
mean6 = log.loc[log["model"] == "Mean of last 6 months", "MAPE (%)"].iloc[0]

fig, ax = plt.subplots(figsize=(W, 2.1))
x = np.arange(len(order))
for step, (name, color) in models.items():
    vals = log[log["step"] == step].set_index("window").loc[order, "MAPE (%)"]
    ax.plot(x, vals.values, color=color, marker="o", markersize=2.5, lw=1.6 if name == "Random Forest" else 1.1, label=name)
ax.axhline(mean6, color=INK2, lw=0.8, ls=(0, (3, 2)), label=f"6-month mean ({mean6:.1f}%)")
ax.legend(loc="upper right", fontsize=6, handlelength=1.6, borderaxespad=0.2)
ax.set_xticks(x, order)
ax.set_xlim(-0.2, len(order) - 0.8)
ax.set_ylim(20, 37)
ax.set_ylabel("Validation MAPE (%)")
ax.set_xlabel("Training window")
save(fig, "fig2_window_experiment")

# ---------------------------------------------------------------- Fig. 3: watch list
watch = pd.read_csv(V3 / "outputs/watch_list.csv")
watch["first"] = watch["watch_first"].eq("yes")
SHORT = {"Live meat animals": "Live meat animals", "Sugar and confectionery": "Sugar", "Cereals": "Cereals",
         "Fats and oils": "Fats and oils", "Prepared meat and fish": "Prep. meat/fish", "Meat": "Meat",
         "Milling products and flour": "Milling/flour", "Vegetables": "Vegetables"}
offsets = {"Fats and oils": (4, 3), "Milling products and flour": (5, -1), "Prepared meat and fish": (4, -9),
           "Meat": (4, 2), "Vegetables": (4, -1)}
right_aligned = set()
fig, ax = plt.subplots(figsize=(W, 2.3))
ax.axvspan(0.25, 0.40, color=NEUTRAL, lw=0)
ax.annotate("HHI > 0.25: highly\nconcentrated", (0.258, 70), fontsize=5.5, color=INK2, va="bottom")
for first, color, marker, label in [(False, GOOD, "^", "Routine or watch"), (True, CRITICAL, "o", "Watch first")]:
    d = watch[watch["first"] == first]
    ax.scatter(d["hhi_2025"], d["variability_%"], s=6 + 1.6 * d["forecast_mape_%"], color=color, marker=marker,
               edgecolor="white", linewidth=0.8, zorder=3)
for _, r in watch.iterrows():
    if r["group"] in SHORT:
        ax.annotate(SHORT[r["group"]], (r["hhi_2025"], r["variability_%"]), xytext=offsets.get(r["group"], (4, 2)),
                    textcoords="offset points", fontsize=5.5, color=INK,
                    ha="right" if r["group"] in right_aligned else "left")
handles = [mpl.lines.Line2D([], [], ls="", marker="o", markersize=4, color=CRITICAL, label="Watch first (5)"),
           mpl.lines.Line2D([], [], ls="", marker="^", markersize=4, color=GOOD, label="Other groups (12)")]
ax.legend(handles=handles, loc="upper left", fontsize=6, handletextpad=0.2)
ax.set_xlim(0, 0.40)
ax.set_ylim(8, 88)
ax.grid(axis="both", color=GRID)
ax.set_xlabel("Supplier concentration, HHI 2025")
ax.set_ylabel("Variability (std of monthly change, %)")
save(fig, "fig3_watch_list")

# ---------------------------------------------------------------- Fig. 4: India and sugar
sugar = food[(food["group"] == "Sugar and confectionery") & food["date"].between("2019-01-01", "2024-12-01")]   # development years only
q = sugar.groupby([sugar["date"].dt.to_period("Q"), sugar["country"] == "India"])["weight_kg"].sum().unstack(fill_value=0)
india = 100 * q[True] / q.sum(axis=1)
xq = india.index.to_timestamp() + pd.DateOffset(days=45)
fig, ax = plt.subplots(figsize=(W, 1.7))
ax.plot(xq, india.values, color=BLUE, marker="o", markersize=2.5)
for d, label, dx, ha in [("2022-06-01", "Export limits\n(Jun 2022)", -3, "right"),
                         ("2023-10-01", "Made indefinite\n(Oct 2023)", 3, "left")]:
    ax.axvline(pd.Timestamp(d), color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.annotate(label, (pd.Timestamp(d), 8), xytext=(dx, 0), textcoords="offset points", fontsize=6, color=INK2,
                va="bottom", ha=ha)
ax.set_ylim(0, 100)
ax.set_ylabel("India's share of sugar (%)")
ax.set_xlabel("Year (by quarter)")
ax.set_xticks(pd.to_datetime([f"{y}-01-01" for y in range(2019, 2026)]), [str(y) for y in range(2019, 2026)])
save(fig, "fig4_sugar_india")

print("Saved figures to", OUT)
print("Sugar, India share by quarter:", india.round(0).astype(int).to_dict())

# ---------------------------------------------------------------- Fig. 5 (report Fig. 2): fewer records, bigger swings
mon = pd.read_csv(V3 / "data/processed/monthly_groups.csv", parse_dates=["date"]).sort_values(["group", "date"])
mdev = mon[mon["date"] <= "2024-12-01"].copy()                     # development years only
mdev["chg"] = 100 * mdev.groupby("group")["weight_t"].transform(lambda s: np.log(s).diff())
g = mdev.groupby("group").agg(rows=("n_rows", "mean"), var=("chg", "std"), avg=("weight_t", "mean"))
r = np.corrcoef(np.log(g["rows"]), g["var"])[0, 1]
HARD = ["Cereals", "Live meat animals", "Sugar and confectionery"]
fig, ax = plt.subplots(figsize=(W, 1.9))
for name, row in g.iterrows():
    hard = name in HARD
    ax.scatter(row["rows"], row["var"], s=8 + np.sqrt(row["avg"]) / 2.2, color=CRITICAL if hard else BLUE,
               edgecolor="white", linewidth=0.6, zorder=3)
    if hard or row["rows"] > 400:
        label = {"Sugar and confectionery": "Sugar", "Live meat animals": "Live meat animals"}.get(name, name)
        off = {"Live meat animals": (5, -9), "Cereals": (6, 2)}.get(name, (4, 2))
        ax.annotate(label, (row["rows"], row["var"]), xytext=off, textcoords="offset points", fontsize=6, color=INK)
ax.set_xscale("log")
ax.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
ax.set_xlim(8, 300)
ax.set_xlabel("Records per month (log scale)")
ax.set_ylabel("Monthly swing (%)")
ax.set_ylim(0, 90)
ax.grid(axis="both", color=GRID)
ax.annotate(f"r = {r:.2f}", (0.97, 0.9), xycoords="axes fraction", ha="right", fontsize=6.5, color=INK2)
save(fig, "fig5_records_variability")
print("Records vs swing: r =", round(r, 2), "| swing range", round(g["var"].min()), "to", round(g["var"].max()))
