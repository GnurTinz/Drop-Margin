"""Typiclust init query class."""

from typing import Any

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from ALFM.src.clustering.kmeans import cluster_features
from ALFM.src.init_strategies.base_init import BaseInit


class TypiclustInit(BaseInit):
    """Select samples based on their typicality scores."""

    def __init__(
        self, knn: int, min_size: int, max_clusters: int, **params: Any
    ) -> None:
        """Intialize the class with the feature and label arrays.

        Args:
            features (NDArray[np.float32]): array of input features.
            labels (NDArray[np.int64]): 1D array of target labels.
        """
        super().__init__(**params)
        self.knn = knn
        self.min_size = min_size
        self.max_clusters = max_clusters

    def _typical_vec_id(self, features: NDArray[np.float32], knn: int) -> int:
        if len(features) <= 1 or knn <= 0:
            return 0
        features = np.ascontiguousarray(features, dtype=np.float32)
        index = faiss.IndexFlatL2(features.shape[1])
        use_gpu = getattr(faiss, "get_num_gpus", lambda: 0)() > 0
        if use_gpu:
            if not hasattr(self, "_gpu_res"):
                self._gpu_res = faiss.StandardGpuResources()
            search_index = faiss.index_cpu_to_gpu(self._gpu_res, 0, index)
        else:
            search_index = index

        search_index.add(features)
        distances = search_index.search(features, knn + 1)[0][:, 1:].mean(axis=1)
        return int(distances.argmin())

    def _select_points(
        self,
        features: NDArray[np.float32],
        clust_labels: torch.Tensor,
        num_samples: int,
    ) -> torch.Tensor:
        clust_labels = clust_labels.clone()
        cluster_ids, cluster_sizes = torch.unique(clust_labels, return_counts=True)

        all_cluster_df = pd.DataFrame(
            dict(
                cluster_id=cluster_ids,
                cluster_size=cluster_sizes,
            )
        ).sort_values("cluster_size", ascending=False)

        primary_ids = all_cluster_df[
            all_cluster_df.cluster_size > self.min_size
        ].cluster_id.values
        fallback_ids = all_cluster_df[
            all_cluster_df.cluster_size <= self.min_size
        ].cluster_id.values

        selected = torch.zeros(len(features), dtype=torch.bool)
        selected_count = 0

        for candidate_ids in (primary_ids, fallback_ids):
            if selected_count >= num_samples or len(candidate_ids) == 0:
                continue
            num_c = len(candidate_ids)
            pos = 0
            empty_streak = 0
            while selected_count < num_samples and empty_streak < num_c:
                cid = candidate_ids[pos % num_c]
                pos += 1
                indices = torch.nonzero(clust_labels == cid).flatten()
                if len(indices) == 0:
                    empty_streak += 1
                    continue

                empty_streak = 0
                if len(indices) == 1:
                    vec_id = 0
                else:
                    vectors = features[indices]
                    knn = max(1, min(self.knn, len(indices) // 2))
                    vec_id = self._typical_vec_id(vectors, knn)

                selected[indices[vec_id]] = True
                clust_labels[indices[vec_id]] = -1
                selected_count += 1

        if selected_count != num_samples:
            raise RuntimeError(
                f"Typiclust init selected {selected_count} samples, expected {num_samples}"
            )

        return torch.nonzero(selected).flatten()

    def query(self, num_samples: int) -> NDArray[np.bool_]:
        """Select the intial set of datapoints to be labeled.

        Args:
            num_samples (int): The number of samples to select.

        Returns:
            NDArray[np.bool_]: A boolean mask for the selected samples.
        """
        if num_samples > len(self.features):
            raise ValueError(
                f"num_samples ({num_samples}) is greater than dataset size ({len(self.features)})"
            )

        num_clusters = min(num_samples, self.max_clusters)
        features = torch.from_numpy(self.features)
        vectors = F.normalize(features).numpy()

        _, clust_labels = cluster_features(vectors, num_clusters)
        selected = self._select_points(vectors, clust_labels, num_samples)

        if num_clusters == self.max_clusters:
            self.clust_labels = clust_labels  # save these for later use

        mask = np.zeros(len(self.features), dtype=bool)
        mask[selected] = True
        return mask
