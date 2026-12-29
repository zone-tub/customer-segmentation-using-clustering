from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "dataset"
OUTPUT_DIR = ROOT_DIR / "output"
VISUALIZATION_DIR = ROOT_DIR / "visualizations"

for folder in [DATA_DIR, OUTPUT_DIR, VISUALIZATION_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "shaikhsanan04/mall-customer-segmentation-ml-project/"
    "main/dataset/Mall_Customers.csv"
)
DATA_PATH = DATA_DIR / "Mall_Customers.csv"

df = pd.read_csv(DATA_URL)
df.to_csv(DATA_PATH, index=False)

required_columns = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]
missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")

df = df.drop_duplicates().copy()
df[required_columns] = df[required_columns].apply(pd.to_numeric, errors="coerce")
df = df.dropna(subset=required_columns).copy()

features = df[required_columns]
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

inertias = []
cluster_range = range(2, 9)

for cluster_count in cluster_range:
    candidate = KMeans(
        n_clusters=cluster_count,
        random_state=42,
        n_init=10
    )
    candidate.fit(scaled_features)
    inertias.append(float(candidate.inertia_))

model = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(scaled_features)

cluster_profiles = df.groupby("Cluster").agg(
    Customer_Count=("Cluster", "size"),
    Average_Age=("Age", "mean"),
    Average_Annual_Income=("Annual Income (k$)", "mean"),
    Average_Spending_Score=("Spending Score (1-100)", "mean")
).reset_index()

ordered_clusters = cluster_profiles.sort_values(
    "Average_Spending_Score"
)["Cluster"].tolist()

segment_names = {
    ordered_clusters[0]: "Low Spenders",
    ordered_clusters[1]: "Medium Spenders",
    ordered_clusters[2]: "High Spenders"
}

df["Customer_Segment"] = df["Cluster"].map(segment_names)
cluster_profiles["Customer_Segment"] = cluster_profiles["Cluster"].map(segment_names)

df.to_csv(OUTPUT_DIR / "customer_segments.csv", index=False)
cluster_profiles.to_csv(OUTPUT_DIR / "segment_profiles.csv", index=False)

silhouette = silhouette_score(scaled_features, df["Cluster"])
metrics = {
    "dataset_rows_after_cleaning": int(len(df)),
    "number_of_clusters": 3,
    "silhouette_score": float(silhouette),
    "features_used": required_columns,
    "segment_sizes": {
        str(row["Customer_Segment"]): int(row["Customer_Count"])
        for _, row in cluster_profiles.iterrows()
    }
}

with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

plt.figure(figsize=(9, 6))
scatter = plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="viridis",
    s=55,
    alpha=0.8
)
plt.title("Customer Segments by Income and Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.colorbar(scatter, label="Cluster")
plt.tight_layout()
plt.savefig(VISUALIZATION_DIR / "customer_segments.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 6))
for segment in ["Low Spenders", "Medium Spenders", "High Spenders"]:
    group = df[df["Customer_Segment"] == segment]
    plt.scatter(
        group["Age"],
        group["Spending Score (1-100)"],
        label=segment,
        s=55,
        alpha=0.8
    )
plt.title("Customer Segments by Age and Spending Score")
plt.xlabel("Age")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.tight_layout()
plt.savefig(VISUALIZATION_DIR / "age_spending_segments.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(list(cluster_range), inertias, marker="o")
plt.title("Elbow Method for K-Means")
plt.xlabel("Number of clusters")
plt.ylabel("Inertia")
plt.xticks(list(cluster_range))
plt.tight_layout()
plt.savefig(VISUALIZATION_DIR / "elbow_method.png", dpi=300)
plt.close()

print("Customer segmentation completed.")
print(f"Customers analysed: {len(df)}")
print(f"Silhouette score: {silhouette:.4f}")
print("\nSegment profiles:")
print(cluster_profiles.to_string(index=False))
print(f"Results saved in: {OUTPUT_DIR}")
print(f"Visualizations saved in: {VISUALIZATION_DIR}")
