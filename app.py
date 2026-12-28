import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="wide")
st.title("🛍️ Customer Segmentation Dashboard")
st.write("Explore mall customers using two clustering algorithms and try a sample customer.")

@st.cache_data
def load_data():
    df = pd.read_csv("Mall_Customers.csv")
    required = ["Annual Income (k$)", "Spending Score (1-100)"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df

try:
    df = load_data()
except Exception as exc:
    st.error(f"Could not load Mall_Customers.csv: {exc}")
    st.stop()

features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features].dropna()
if len(X) < 3:
    st.error("The dataset needs at least 3 complete rows.")
    st.stop()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
k = st.sidebar.slider("Number of clusters (k)", min_value=2, max_value=10, value=5)

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
km_labels = kmeans.fit_predict(X_scaled)
agg = AgglomerativeClustering(n_clusters=k)
agg_labels = agg.fit_predict(X_scaled)

metrics = pd.DataFrame({
    "Algorithm": ["K-Means", "Agglomerative Clustering"],
    "Silhouette Score (higher is better)": [
        silhouette_score(X_scaled, km_labels),
        silhouette_score(X_scaled, agg_labels),
    ],
    "Davies-Bouldin Score (lower is better)": [
        davies_bouldin_score(X_scaled, km_labels),
        davies_bouldin_score(X_scaled, agg_labels),
    ],
})
st.subheader("Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Customers", len(df))
c2.metric("Features", len(features))
c3.metric("Clusters (k)", k)
st.dataframe(df.head(10), use_container_width=True)

st.subheader("Algorithm comparison")
st.dataframe(metrics.round(3), use_container_width=True)
st.caption("Silhouette score: higher generally means better-separated clusters. Davies-Bouldin score: lower generally means compact, separated clusters.")

left, right = st.columns(2)
with left:
    st.subheader("K-Means clusters")
    fig, ax = plt.subplots()
    ax.scatter(X[features[0]], X[features[1]], c=km_labels, cmap="viridis", s=45)
    centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
    ax.scatter(centers_original[:, 0], centers_original[:, 1], marker="X", s=180, c="red", label="Centroids")
    ax.set_xlabel(features[0]); ax.set_ylabel(features[1]); ax.legend()
    st.pyplot(fig); plt.close(fig)
with right:
    st.subheader("Agglomerative clusters")
    fig, ax = plt.subplots()
    ax.scatter(X[features[0]], X[features[1]], c=agg_labels, cmap="plasma", s=45)
    ax.set_xlabel(features[0]); ax.set_ylabel(features[1])
    st.pyplot(fig); plt.close(fig)

st.subheader("Try a customer")
income = st.number_input("Annual income (thousand dollars)", min_value=0.0, max_value=500.0, value=60.0, step=1.0)
score = st.slider("Spending score (1–100)", min_value=1, max_value=100, value=50)
if st.button("Predict K-Means segment"):
    new_scaled = scaler.transform([[income, score]])
    label = int(kmeans.predict(new_scaled)[0])
    st.success(f"This customer is assigned to K-Means cluster {label}.")
    st.info("Cluster numbers are labels, not rankings. Review the plot and cluster averages to understand the group.")

st.subheader("Cluster profiles (K-Means)")
profiles = X.copy()
profiles["Cluster"] = km_labels
st.dataframe(profiles.groupby("Cluster").mean().round(2), use_container_width=True)
st.write("Use the profiles to inform customer-specific campaigns, loyalty offers, and product recommendations. Validate business decisions with real-world evidence.")
