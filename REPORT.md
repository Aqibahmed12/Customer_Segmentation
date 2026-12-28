# Customer Segmentation Project Report

## 1. Objective
Identify customer groups from annual income and spending score to support a retail marketing analysis.

## 2. Dataset and features
The Mall Customers CSV is used. The clustering input consists of Annual Income (k$) and Spending Score (1-100). Other fields are excluded from the current model. Rows with missing selected features are dropped.

## 3. Methodology
1. Load and validate the selected columns.
2. Standardize both features so scale differences do not dominate distance calculations.
3. Fit K-Means and Agglomerative Clustering with a user-selected cluster count (default k=5).
4. Visualize the resulting groups and show mean feature values for K-Means clusters.
5. Evaluate with Silhouette Score and Davies-Bouldin Score.
6. Use K-Means to assign a cluster to an input customer.

## 4. Algorithm comparison
K-Means assigns points to the nearest centroid and iteratively updates centroids. It is useful for compact, roughly spherical groups and supports prediction for new samples.

Agglomerative Clustering builds a hierarchy by repeatedly merging groups. It provides an alternative clustering structure but does not directly predict labels for new observations in this implementation.

Silhouette Score is interpreted as higher being better (range -1 to 1). Davies-Bouldin Score is interpreted as lower being better. Actual metric values depend on the selected k and dataset and are displayed dynamically in the dashboard; no fixed result is claimed here.

## 5. Application
The Streamlit interface provides dataset preview, cluster count selection, visualizations for both methods, metrics, K-Means cluster profiles, and an interactive sample-customer prediction.

## 6. Testing plan (minimum five scenarios)
Manually enter and check each case in the dashboard. Confirm that a cluster label is returned and the app does not crash:
1. Income 15, spending score 15.
2. Income 15, spending score 85.
3. Income 120, spending score 20.
4. Income 120, spending score 90.
5. Income 60, spending score 50.

These are input scenarios, not expected cluster labels. Cluster labels may change with k and are arbitrary identifiers.

## 7. Limitations
The analysis uses only two features and one mall dataset. Cluster labels do not have an intrinsic order. Scores alone cannot establish marketing effectiveness. The sample prediction uses the fitted scaler and K-Means model from the loaded data.

## 8. Conclusion
The repository offers an exploratory notebook and a simple interactive dashboard to inspect customer groupings, compare two clustering methods, and explore possible segment-based marketing ideas. Further work could test additional features, cluster counts, and business outcomes.
