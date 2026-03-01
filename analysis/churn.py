import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------
# 1. Load page-level data & define "hot" pages
# ------------------------------------------------
file = "page_asfc_topK_epoch_12hr.csv"  # adjust if needed
df = pd.read_csv(file)

# Hot definition: bytes from items with >= 4 hits (bins 4–7, 8–15, 16+)
df["hot_bytes"] = (
    df["bin4_7_bytes"] +
    df["bin8_15_bytes"] +
    df["bin16p_bytes"]
)

# Filter out weird rows
df = df[df["total_bytes"] > 0].copy()
df["hot_frac"] = df["hot_bytes"] / df["total_bytes"]
df = df.dropna(subset=["hot_frac"])

# Choose a threshold for "page is hot"
# Feel free to tweak this (0.05 / 0.1 / 0.2 etc.)
HOT_FRAC_THRESH = 0.10

df["is_hot_page"] = df["hot_frac"] >= HOT_FRAC_THRESH

print(f"Using HOT_FRAC_THRESH = {HOT_FRAC_THRESH:.2f}")
print(f"Fraction of pages that are hot overall: {df['is_hot_page'].mean():.3f}")

# ------------------------------------------------
# 2. Compute hot-set churn between consecutive epochs
# ------------------------------------------------
results = []

epochs = sorted(df["epoch_num"].unique())

for i in range(len(epochs) - 1):
    e  = epochs[i]
    e1 = epochs[i + 1]

    df_e  = df[df["epoch_num"] == e].copy()
    df_e1 = df[df["epoch_num"] == e1].copy()

    # Keep only hot pages
    hot_e  = df_e[df_e["is_hot_page"]]
    hot_e1 = df_e1[df_e1["is_hot_page"]]

    # Represent a page by (seg_id, page_idx)
    hot_e_keys  = set(zip(hot_e["seg_id"],  hot_e["page_idx"]))
    hot_e1_keys = set(zip(hot_e1["seg_id"], hot_e1["page_idx"]))

    if len(hot_e_keys) == 0 and len(hot_e1_keys) == 0:
        # Nothing hot in either epoch; skip
        continue

    intersection = hot_e_keys & hot_e1_keys
    union        = hot_e_keys | hot_e1_keys

    # ---------- Page-level metrics ----------
    # Fraction of hot pages in e that remain hot in e+1
    page_retention = len(intersection) / len(hot_e_keys) if hot_e_keys else np.nan

    # Symmetric stability of the hot set
    jaccard_hot_set = len(intersection) / len(union) if union else np.nan

    # ---------- Byte-weighted retention ----------
    # Map page -> hot_bytes for epoch e
    hot_e_map = {
        (row.seg_id, row.page_idx): row.hot_bytes
        for row in hot_e.itertuples()
    }

    total_hot_bytes_e = sum(hot_e_map.values())

    # Hot bytes that live on pages which are hot in BOTH e and e+1
    retained_hot_bytes = sum(
        hot_e_map[k] for k in intersection
    )

    byte_retention = (
        retained_hot_bytes / total_hot_bytes_e
        if total_hot_bytes_e > 0 else np.nan
    )

    results.append({
        "epoch_e": e,
        "epoch_e1": e1,
        "page_retention": page_retention,
        "jaccard_hot_set": jaccard_hot_set,
        "byte_retention": byte_retention,
        "num_hot_pages_e": len(hot_e_keys),
        "num_hot_pages_e1": len(hot_e1_keys),
    })

churn_df = pd.DataFrame(results)
print("\nChurn summary (first few rows):")
print(churn_df.head())

# ------------------------------------------------
# 3. Plot churn over time
# ------------------------------------------------
sns.set(style="whitegrid")

plt.figure(figsize=(12, 6))
plt.plot(churn_df["epoch_e"], churn_df["page_retention"],
         marker="o", label="Page retention (hot pages stay hot)")
plt.plot(churn_df["epoch_e"], churn_df["byte_retention"],
         marker="s", label="Byte retention (hot bytes stay on hot pages)")
plt.plot(churn_df["epoch_e"], churn_df["jaccard_hot_set"],
         marker="^", label="Jaccard overlap of hot sets")

plt.ylim(0, 1.05)
plt.xlabel("Epoch (e → e+1)")
plt.ylabel("Fraction")
plt.title(f"Hot-Set Churn Between Consecutive Epochs (Hot threshold = {HOT_FRAC_THRESH:.2f})")
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------
# 4. (Optional) Inspect distributions / extremes
# ------------------------------------------------
print("\nSummary stats for churn metrics:")
print(churn_df[["page_retention", "byte_retention", "jaccard_hot_set"]].describe())

