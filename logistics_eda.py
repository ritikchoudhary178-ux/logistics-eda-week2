"""Exploratory Data Analysis of E-Commerce Shipping Data.
Run:  python logistics_eda.py   (Train.csv must be in the same folder)
Figures are written to the 'figures' folder.
"""
# %% setup
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save figures without opening windows
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", font_scale=1.0)
COLORS = {"On time": "#2a78d6", "Late": "#e34948"}   # same colour = same meaning everywhere
BLUE = "#2a78d6"
os.makedirs("figures", exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=170, bbox_inches="tight")
    plt.close()

# %% load
df = pd.read_csv("Train.csv")
df = df.rename(columns={"Reached.on.Time_Y.N": "Late"})   # in this dataset 1 = NOT on time
df["Status"] = df["Late"].map({0: "On time", 1: "Late"})

# %% quality
quality = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing": df.isna().sum(),
    "unique": df.nunique(),
})
duplicate_rows = df.drop(columns="ID").duplicated().sum()   # ignore the row identifier
print(df.shape, duplicate_rows)
print(quality)

# %% describe
num_cols = ["Customer_care_calls", "Customer_rating", "Cost_of_the_Product",
            "Prior_purchases", "Discount_offered", "Weight_in_gms"]
cat_cols = ["Warehouse_block", "Mode_of_Shipment", "Product_importance", "Gender"]
summary = df[num_cols].describe().T
summary["median"] = df[num_cols].median()
summary["skew"] = df[num_cols].skew()
print(summary.round(2))

# IQR rule: values beyond 1.5 x IQR from the quartiles are flagged as outliers
q1, q3 = df[num_cols].quantile(0.25), df[num_cols].quantile(0.75)
iqr = q3 - q1
outliers = ((df[num_cols] < q1 - 1.5 * iqr) | (df[num_cols] > q3 + 1.5 * iqr)).sum()
print(outliers)

# %% fig_target
overall_late = df["Late"].mean()
fig, ax = plt.subplots(figsize=(6, 3.8))
sns.countplot(data=df, x="Status", order=["On time", "Late"], hue="Status",
              palette=COLORS, legend=False, ax=ax)
for bar in ax.patches:
    h = bar.get_height()
    if h > 0:
        ax.annotate(f"{int(h):,} ({h/len(df):.1%})", (bar.get_x() + bar.get_width()/2, h),
                    ha="center", va="bottom")
ax.set(title="Delivery performance", xlabel="", ylabel="Shipments")
ax.margins(y=0.12)
save("01_target")

# %% fig_categories
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, col in zip(axes.flat, cat_cols):
    order = df[col].value_counts().index
    sns.countplot(data=df, x=col, order=order, color=BLUE, ax=ax)
    ax.bar_label(ax.containers[0], fmt="{:,.0f}")
    ax.set(title=col.replace("_", " "), xlabel="", ylabel="Shipments")
    ax.margins(y=0.12)
save("02_categories")

# %% fig_histograms
fig, axes = plt.subplots(3, 2, figsize=(10, 10))
for ax, col in zip(axes.flat, num_cols):
    discrete = df[col].nunique() <= 10
    sns.histplot(data=df, x=col, discrete=discrete, bins="auto" if discrete else 35,
                 color=BLUE, ax=ax)
    ax.set(title=col.replace("_", " "), xlabel="", ylabel="Shipments")
save("03_histograms")

# %% fig_boxplots
fig, axes = plt.subplots(3, 2, figsize=(10, 10))
for ax, col in zip(axes.flat, num_cols):
    sns.boxplot(data=df, x="Status", y=col, order=["On time", "Late"], hue="Status",
                palette=COLORS, legend=False, ax=ax)
    ax.set(title=col.replace("_", " "), xlabel="", ylabel="")
save("04_boxplots")

# %% group_tables
def late_table(col):
    """Shipments and late rate for every level of a column."""
    t = df.groupby(col, observed=True)["Late"].agg(shipments="size", late_rate="mean")
    return t.reset_index()

tables = {c: late_table(c) for c in
          cat_cols + ["Customer_care_calls", "Customer_rating", "Prior_purchases"]}

# Chi-square test: is late delivery statistically related to this column?
p_values = {c: stats.chi2_contingency(pd.crosstab(df[c], df["Late"])).pvalue for c in tables}
for c, t in tables.items():
    print(t, f"p = {p_values[c]:.4g}\n")

# %% fig_rates
def rate_bars(ax, col):
    t = tables[col]
    sns.barplot(data=t, x=col, y="late_rate", color=BLUE, ax=ax)
    ax.bar_label(ax.containers[0], labels=[f"{v:.0%}" for v in t["late_rate"]])
    ax.axhline(overall_late, ls="--", c="black", lw=1)       # overall average
    ax.set(title=col.replace("_", " "), xlabel="", ylabel="Late rate", ylim=(0, 0.85))

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, col in zip(axes.flat, cat_cols):
    rate_bars(ax, col)
save("05_rates_categorical")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, col in zip(axes, ["Customer_care_calls", "Customer_rating", "Prior_purchases"]):
    rate_bars(ax, col)
save("06_rates_customer")

# %% fig_wh_mode
pivot = df.pivot_table(index="Warehouse_block", columns="Mode_of_Shipment",
                       values="Late", aggfunc="mean")
counts = pd.crosstab(df["Warehouse_block"], df["Mode_of_Shipment"])
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.heatmap(counts, annot=True, fmt="d", cmap="Blues", ax=axes[0])
axes[0].set_title("Shipment count")
sns.heatmap(pivot, annot=True, fmt=".1%", cmap="Reds", vmin=0, vmax=1, ax=axes[1])  # fixed 0-100% scale
axes[1].set_title("Late rate")
save("07_warehouse_mode")

# %% fig_discount_weight
df["Discount_band"] = pd.cut(df["Discount_offered"], [0, 5, 10, 20, 30, 40, 50, 65],
                             labels=["1-5", "6-10", "11-20", "21-30", "31-40", "41-50", "51-65"])
df["Weight_band"] = pd.cut(df["Weight_in_gms"], [1000, 2000, 4000, 6000, 8000],
                           labels=["1-2 kg", "2-4 kg", "4-6 kg", "6-8 kg"], include_lowest=True)
tables["Discount_band"] = late_table("Discount_band")
tables["Weight_band"] = late_table("Weight_band")

fig, axes = plt.subplots(2, 1, figsize=(9, 7.5))
for ax, col in zip(axes, ["Discount_band", "Weight_band"]):
    rate_bars(ax, col)
    ax.set_ylim(0, 1.12)
save("08_discount_weight_rates")

# %% fig_scatter
fig, ax = plt.subplots(figsize=(10, 6))
sns.scatterplot(data=df, x="Weight_in_gms", y="Discount_offered", hue="Status",
                hue_order=["On time", "Late"], palette=COLORS, s=9, alpha=0.45,
                linewidth=0, ax=ax)
ax.axhline(10.5, c="black", ls="--", lw=1)
for w in (2000, 4000):
    ax.axvline(w, c="black", ls=":", lw=1)
ax.set(title="Weight vs discount, coloured by delivery status",
       xlabel="Weight (grams)", ylabel="Discount offered")
save("09_scatter_weight_discount")

fig, ax = plt.subplots(figsize=(9, 5))
sns.scatterplot(data=df, x="Weight_in_gms", y="Cost_of_the_Product", hue="Status",
                hue_order=["On time", "Late"], palette=COLORS, s=9, alpha=0.35,
                linewidth=0, ax=ax)
ax.set(title="Weight vs product cost", xlabel="Weight (grams)", ylabel="Cost of product")
save("10_scatter_weight_cost")

# %% fig_corr
corr = df[num_cols + ["Late"]].corr()                     # Pearson
spearman = df[num_cols + ["Late"]].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
ax.set_title("Pearson correlation")
save("11_correlation")
print(corr.round(2)); print(spearman.round(2))

# %% segments
heavy_mid = (df["Weight_in_gms"] > 2000) & (df["Weight_in_gms"] <= 4000)
high_disc = df["Discount_offered"] > 10
df["Segment"] = np.select(
    [high_disc, heavy_mid], ["A: discount above 10", "B: 2-4 kg, discount 10 or less"],
    default="C: all other shipments")
segments = df.groupby("Segment")["Late"].agg(shipments="size", late="sum", late_rate="mean").reset_index()
segments["share_of_late"] = segments["late"] / df["Late"].sum()
print(segments)

# Simple screening rule: predict "late" for segments A and B, "on time" otherwise
rule = (high_disc | heavy_mid).astype(int)
rule_accuracy = (rule == df["Late"]).mean()
rule_precision = df.loc[rule == 1, "Late"].mean()
rule_recall = rule[df["Late"] == 1].mean()
print(rule_accuracy, rule_precision, rule_recall)

# %% confounding
# Do care calls / prior purchases / importance still matter inside segment C?
segc = df[df["Segment"].str.startswith("C")]
within = {c: segc.groupby(c)["Late"].agg(shipments="size", late_rate="mean").reset_index()
          for c in ["Customer_care_calls", "Prior_purchases", "Product_importance", "Mode_of_Shipment"]}
within_p = {c: stats.chi2_contingency(pd.crosstab(segc[c], segc["Late"])).pvalue for c in within}
for c, t in within.items():
    print(t, f"p = {within_p[c]:.4g}\n")
share_high_disc = df.groupby("Customer_care_calls")["Discount_offered"].apply(lambda s: (s > 10).mean())
print(share_high_disc)

# %% fig_order
# Data-integrity check: late rate along the file order (ID)
df["ID_block"] = pd.qcut(df["ID"], 11, labels=False) + 1
order_t = df.groupby("ID_block").agg(late_rate=("Late", "mean"), mean_discount=("Discount_offered", "mean"))
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(order_t.index, order_t["late_rate"], marker="o", color=BLUE)
ax.set(title="Late rate by file position (11 equal blocks of ID)", xlabel="ID block",
       ylabel="Late rate", ylim=(0, 1.08), xticks=range(1, 12))
save("12_id_order")
print(order_t)
