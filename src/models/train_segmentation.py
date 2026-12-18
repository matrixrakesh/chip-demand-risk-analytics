"""Step 6D: Customer segmentation via K-Means, Ward hierarchical clustering, and PCA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler


@dataclass
class SegmentationResult:
    """Artifacts and diagnostics from customer segmentation."""

    scaler: StandardScaler
    kmeans: KMeans
    pca: PCA
    elbow_table: pd.DataFrame
    cluster_profiles: pd.DataFrame
    pca_points: np.ndarray
    pca_explained_variance: list[float]
    kmeans_sizes: list[int]
    ward_sizes: list[int]
    kmeans_ward_ari: float
    segmented_customers: pd.DataFrame


class CustomerSegmentationTrainer:
    """Segments GPU buyers into actionable personas using scaled customer features."""

    def __init__(
        self,
        feature_cols: Sequence[str],
        n_clusters: int = 4,
        k_range: Sequence[int] = (2, 3, 4, 5, 6, 7),
        seed: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.n_clusters = n_clusters
        self.k_range = list(k_range)
        self.seed = seed

    @staticmethod
    def _name_segments(profiles: pd.DataFrame) -> dict[int, str]:
        """Assign consistent business names to arbitrary K-Means cluster IDs."""
        names: dict[int, str] = {}
        remaining = list(profiles.index)

        # Highest annual_units -> Very Large Frequent Buyers
        top_buyer = max(remaining, key=lambda idx: profiles.loc[idx, "annual_units"])
        names[top_buyer] = "Very Large & Frequent Buyers"
        remaining.remove(top_buyer)

        # Next highest annual_units with long contracts -> Mid-Size Contract Buyers
        mid_buyer = max(remaining, key=lambda idx: profiles.loc[idx, "annual_units"])
        names[mid_buyer] = "Mid-Size Contract Buyers"
        remaining.remove(mid_buyer)

        # Among the two smaller groups, higher orders_per_year -> Small Frequent Retail Buyers
        retail_buyer = max(remaining, key=lambda idx: profiles.loc[idx, "orders_per_year"])
        names[retail_buyer] = "Small Frequent Retail Buyers"
        remaining.remove(retail_buyer)

        for rem in remaining:
            names[rem] = "Small Occasional Lab Buyers"
        return names

    def fit_transform(self, customers_clean: pd.DataFrame) -> SegmentationResult:
        """Fit StandardScaler, evaluate k sweep, run K-Means + Ward + PCA, and name segments."""
        df = customers_clean.copy()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df[self.feature_cols])

        elbow_rows = []
        for k in self.k_range:
            km_k = KMeans(n_clusters=k, n_init=10, random_state=self.seed).fit(X_scaled)
            elbow_rows.append({
                "k": k,
                "inertia": round(float(km_k.inertia_), 1),
                "silhouette": round(float(silhouette_score(X_scaled, km_k.labels_)), 4),
            })
        elbow_df = pd.DataFrame(elbow_rows)

        kmeans = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.seed).fit(X_scaled)
        ward = AgglomerativeClustering(n_clusters=self.n_clusters, linkage="ward").fit(X_scaled)

        df["cluster"] = kmeans.labels_
        profiles = df.groupby("cluster")[self.feature_cols].mean().round(1)
        profiles["customers"] = df["cluster"].value_counts().sort_index()
        segment_map = self._name_segments(profiles)
        profiles["segment_name"] = [segment_map[idx] for idx in profiles.index]
        df["segment_name"] = df["cluster"].map(segment_map)

        pca = PCA(n_components=2, random_state=self.seed).fit(X_scaled)
        pca_points = pca.transform(X_scaled)

        return SegmentationResult(
            scaler=scaler,
            kmeans=kmeans,
            pca=pca,
            elbow_table=elbow_df,
            cluster_profiles=profiles,
            pca_points=pca_points,
            pca_explained_variance=[round(float(v), 4) for v in pca.explained_variance_ratio_],
            kmeans_sizes=sorted(np.bincount(kmeans.labels_).tolist(), reverse=True),
            ward_sizes=sorted(np.bincount(ward.labels_).tolist(), reverse=True),
            kmeans_ward_ari=round(float(adjusted_rand_score(kmeans.labels_, ward.labels_)), 4),
            segmented_customers=df,
        )
