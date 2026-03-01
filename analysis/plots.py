import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# -----------------------------
# 1. Load page-level hotness data
# -----------------------------
file = "page_asfc_topK_epoch_12hr.csv"   # change if needed
df = pd.read_csv(file)

# -----------------------------
# 2. Compute hot bytes + hot fraction
# -----------------------------
# HOT DEFINITION: bytes from items with >=4 hits in the epoch
# i.e., bins 4–7, 8–15, and 16+.
df["hot_bytes"] = (
    df["bin4_7_bytes"] +
    df["bin8_15_bytes"] +
    df["bin16p_bytes"]
)

# Remove any NaN or total_bytes==0 rows
df = df[df["total_bytes"] > 0].copy()
df["hot_frac"] = df["hot_bytes"] / df["total_bytes"]
df = df.dropna(subset=["hot_frac"])

# -----------------------------
# 3. Compute global median
# -----------------------------
global_median = df["hot_frac"].median()
print(f"Global median hot fraction = {global_median:.4f}")

# -----------------------------
# 4. KDE PLOT OF GLOBAL DISTRIBUTION
# -----------------------------
sns.set(style="whitegrid")

plt.figure(figsize=(10, 6))
sns.kdeplot(df["hot_frac"], fill=True, bw_adjust=0.7, linewidth=2)

# Add median line
plt.axvline(global_median, color="red", linestyle="--", linewidth=2,
            label=f"Median = {global_median:.3f}")

plt.title("Density of Hot-Byte Fraction Across All Pages (Hot = hits ≥ 4)")
plt.xlabel("Hot-Byte Fraction per Page (bytes_ge4+ge8+ge16 / total_bytes)")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# 5. OPTIONAL: Boxplot per epoch
# -----------------------------
plt.figure(figsize=(14, 6))
sns.boxplot(
    data=df,
    x="epoch_num",
    y="hot_frac",
    color="lightblue",
    showfliers=False
)
plt.title("Page Hot-Byte Fraction by Epoch (Hot = hits ≥ 4)")
plt.xlabel("Epoch")
plt.ylabel("Hot-Byte Fraction")
plt.tight_layout()
plt.show()

# -----------------------------
# 6. OPTIONAL: KDE PER EPOCH (small multiples)
# -----------------------------
unique_epochs = sorted(df["epoch_num"].unique())
num_epochs = len(unique_epochs)

cols = 6
rows = (num_epochs + cols - 1) // cols
plt.figure(figsize=(cols * 3, rows * 2.5))

for i, ep in enumerate(unique_epochs):
    plt.subplot(rows, cols, i + 1)
    sns.kdeplot(df[df["epoch_num"] == ep]["hot_frac"],
                fill=True, bw_adjust=0.7)
    plt.title(f"Epoch {ep}", fontsize=8)
    plt.xlabel("")
    plt.ylabel("")

plt.tight_layout()
plt.show()

# -----------------------------
# 7. CDF OF HOT-BYTE FRACTION
# -----------------------------
vals = np.sort(df["hot_frac"].values)
cdf = np.arange(1, len(vals) + 1) / len(vals)

plt.figure(figsize=(10, 6))
plt.plot(vals, cdf, linewidth=2, color="purple")

# Add useful percentile markers
for p in [0.5, 0.75, 0.90, 0.95, 0.99]:
    v = np.percentile(vals, p * 100)
    plt.axvline(v, linestyle="--", color="gray", alpha=0.6)
    plt.text(v, p, f"{int(p*100)}%={v:.2f}", rotation=90,
             verticalalignment="bottom", fontsize=8)

plt.title("CDF of Hot-Byte Fraction per Page (Hot = hits ≥ 4)")
plt.xlabel("Hot-Byte Fraction (bytes_ge4+ge8+ge16 / total_bytes)")
plt.ylabel("CDF")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()

