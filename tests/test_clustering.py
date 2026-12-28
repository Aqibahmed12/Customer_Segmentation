import unittest
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

class ClusteringSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = pd.read_csv("Mall_Customers.csv")
        cls.X = df[["Annual Income (k$)", "Spending Score (1-100)"]].dropna()
        cls.X_scaled = StandardScaler().fit_transform(cls.X)

    def test_dataset_has_enough_rows(self):
        self.assertGreaterEqual(len(self.X), 3)

    def test_kmeans_returns_five_labels(self):
        model = KMeans(n_clusters=5, random_state=42, n_init=10)
        labels = model.fit_predict(self.X_scaled)
        self.assertEqual(len(labels), len(self.X))
        self.assertEqual(len(set(labels)), 5)

    def test_agglomerative_returns_five_labels(self):
        labels = AgglomerativeClustering(n_clusters=5).fit_predict(self.X_scaled)
        self.assertEqual(len(labels), len(self.X))
        self.assertEqual(len(set(labels)), 5)

    def test_silhouette_score_is_valid(self):
        labels = KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(self.X_scaled)
        score = silhouette_score(self.X_scaled, labels)
        self.assertGreaterEqual(score, -1)
        self.assertLessEqual(score, 1)

if __name__ == "__main__":
    unittest.main()
