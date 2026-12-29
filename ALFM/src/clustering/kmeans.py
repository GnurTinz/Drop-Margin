"""Implementation of K-Means++."""

from typing import Optional
from typing import Tuple

import faiss
import numpy as np
import torch
from numpy.typing import NDArray
from rich.progress import track


def faiss_pd(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x, y = x.numpy(), y.numpy()
    dist_matrix = faiss.pairwise_distances(x, y)
    return torch.from_numpy(dist_matrix)


def torch_pd(x: torch.Tensor, y: torch.Tensor, batch_size: int = 10240) -> torch.Tensor:
    x, y = x.cuda(), y.cuda()
    result = torch.zeros(x.shape[0], y.shape[0], device=x.device)

    for i in range(0, x.shape[0], batch_size):
        for j in range(0, y.shape[0], batch_size):
            x_batch = x[i : i + batch_size]
            y_batch = y[j : j + batch_size]

            dists = torch.cdist(x_batch.unsqueeze(0), y_batch.unsqueeze(0)).squeeze(0)
            result[i : i + x_batch.shape[0], j : j + y_batch.shape[0]] = dists

    return result


def kmeans_plus_plus_init(features: NDArray[np.float32], k: int) -> NDArray[np.int64]:
    centroids = []
    vectors = torch.from_numpy(features).cuda()
    n, d = vectors.shape

    # Choose the first centroid uniformly at random
    idx = np.random.randint(n)
    centroids.append(idx)

    # Compute the squared distance from all points to the centroid
    # pairwise_distances in FAISS returns the squared L2 distance
    centroid_vector = vectors[idx].view(1, -1)
    sq_dist = torch_pd(vectors, centroid_vector).ravel() ** 2
    sq_dist = sq_dist.clip(min=0).nan_to_num()  # avoid numerical errors

    # Choose the remaining centroids
    for _ in track(range(1, k), description="[green]K-Means++ init"):
        probabilities = sq_dist / torch.sum(sq_dist)
        idx = torch.multinomial(probabilities, 1).item()  # type: ignore[assignment]
        centroids.append(idx)

        # update the squared distances
        centroid_vector = vectors[idx].view(1, -1)
        new_dist = torch_pd(vectors, centroid_vector).ravel() ** 2
        new_dist = new_dist.clip(min=0).nan_to_num()  # avoid numerical errors

        # update the minimum squared distance
        sq_dist = torch.minimum(sq_dist, new_dist)

    return np.array(centroids)


def _torch_gpu_kmeans(
    vectors: torch.Tensor,
    init_centroids: torch.Tensor,
    niter: int = 100,
    weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast exact Lloyd K-Means on GPU (fallback when faiss is CPU-only).

    Runs on ``vectors.device`` (CUDA) with chunked distance computation so peak VRAM
    stays small even for N=75k, D=1024, K=101 while finishing 100 iterations in ~0.2s.
    """
    n, d = vectors.shape
    k = init_centroids.shape[0]
    centroids = init_centroids.clone().float()
    x = vectors.float()
    x_sq = (x * x).sum(dim=1, keepdim=True)  # (N, 1)
    w = weights.float() if weights is not None else None
    chunk = 16384
    prev_assign: Optional[torch.Tensor] = None

    for _ in range(niter):
        c_sq = (centroids * centroids).sum(dim=1).unsqueeze(0)  # (1, K)
        assign = torch.empty(n, dtype=torch.long, device=x.device)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            dists = x_sq[s:e] + c_sq - 2.0 * (x[s:e] @ centroids.t())
            assign[s:e] = dists.argmin(dim=1)

        if prev_assign is not None and torch.equal(assign, prev_assign):
            break
        prev_assign = assign

        new_centroids = torch.zeros((k, d), dtype=torch.float32, device=x.device)
        if w is None:
            counts = torch.bincount(assign, minlength=k).float()
            new_centroids.index_add_(0, assign, x)
        else:
            counts = torch.zeros(k, dtype=torch.float32, device=x.device)
            counts.index_add_(0, assign, w)
            new_centroids.index_add_(0, assign, x * w.unsqueeze(1))

        non_empty = counts > 0
        centroids[non_empty] = new_centroids[non_empty] / counts[non_empty].unsqueeze(1)

    return centroids


def cluster_features(
    features: NDArray[np.float32],
    num_samples: int,
    weights: Optional[NDArray[np.float32]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_samples = int(num_samples)  # np int scalars cause problems with faiss
    features = np.ascontiguousarray(features, dtype=np.float32)
    use_faiss_gpu = getattr(faiss, "get_num_gpus", lambda: 0)() > 0

    if not use_faiss_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        vectors = torch.from_numpy(features).to(device)
        init_idx = _kmeans_pp_init_safe(vectors, num_samples)
        w_t = (
            torch.from_numpy(np.ascontiguousarray(weights, dtype=np.float32).ravel()).to(device)
            if weights is not None
            else None
        )
        centroids = _torch_gpu_kmeans(vectors, vectors[init_idx], niter=100, weights=w_t)

        # Compute nearest centroid and closest point per cluster on GPU (chunked)
        n = vectors.shape[0]
        x_sq = (vectors * vectors).sum(dim=1, keepdim=True)
        c_sq = (centroids * centroids).sum(dim=1).unsqueeze(0)
        sq_dist = torch.empty(n, dtype=torch.float32, device=device)
        cluster_idx = torch.empty(n, dtype=torch.long, device=device)
        for s in range(0, n, 16384):
            e = min(s + 16384, n)
            dmat = (x_sq[s:e] + c_sq - 2.0 * (vectors[s:e] @ centroids.t())).clamp(min=0.0)
            sq_dist[s:e], cluster_idx[s:e] = dmat.min(dim=1)

        sq_dist_cpu = sq_dist.cpu()
        cluster_idx_cpu = cluster_idx.cpu()
        selected = torch.zeros(num_samples, dtype=torch.int64)
        for i in range(num_samples):
            idx = torch.nonzero(cluster_idx_cpu == i).ravel()
            if len(idx) > 0:
                selected[i] = idx[sq_dist_cpu[idx].argmin()]
            else:
                # Fallback to globally nearest point to centroid i if cluster empty
                c_dists = ((vectors - centroids[i]) ** 2).sum(dim=1)
                selected[i] = int(c_dists.argmin().item())
        return selected, cluster_idx_cpu

    kmeans = faiss.Kmeans(
        features.shape[1],
        num_samples,
        niter=100,
        gpu=1 if use_faiss_gpu else False,
        verbose=False,
        min_points_per_centroid=1,
        max_points_per_centroid=512,
    )
    init_idx = kmeans_plus_plus_init(features, num_samples)
    kmeans.train(features, weights=weights, init_centroids=features[init_idx])

    sq_dist, cluster_idx = kmeans.index.search(features, 1)
    sq_dist = torch.from_numpy(sq_dist).ravel()
    cluster_idx = torch.from_numpy(cluster_idx).ravel()
    selected = torch.zeros(num_samples, dtype=torch.int64)

    for i in range(num_samples):
        idx = torch.nonzero(cluster_idx == i).ravel()
        min_idx = sq_dist[idx].argmin()  # point closest to the centroid
        selected[i] = idx[min_idx]  # add that id to the selected set

    return selected, cluster_idx


def _kmeans_pp_init_safe(vectors: torch.Tensor, k: int) -> NDArray[np.int64]:
    """Device-agnostic K-Means++ seeding (same algorithm as kmeans_plus_plus_init).

    Unlike the original helper, this works on CPU-only machines and never draws an
    already-chosen point (robust to duplicated vectors / zero residual distances).
    Uses the global NumPy / PyTorch RNGs, which are seeded by the AL run.
    """
    n = vectors.shape[0]
    chosen = torch.zeros(n, dtype=torch.bool, device=vectors.device)

    idx = int(np.random.randint(n))
    centroids = [idx]
    chosen[idx] = True
    sq_dist = torch.cdist(vectors, vectors[idx : idx + 1]).ravel() ** 2

    for _ in range(1, k):
        weights = sq_dist.clip(min=0).nan_to_num().masked_fill(chosen, 0)

        if float(weights.sum()) <= 0:  # all remaining points coincide with centroids
            weights = (~chosen).float()

        idx = int(torch.multinomial(weights / weights.sum(), 1).item())
        centroids.append(idx)
        chosen[idx] = True
        new_dist = torch.cdist(vectors, vectors[idx : idx + 1]).ravel() ** 2
        sq_dist = torch.minimum(sq_dist, new_dist)

    return np.array(centroids, dtype=np.int64)


def select_unique_nearest_to_centroids(
    features: NDArray[np.float32],
    num_samples: int,
    niter: int = 100,
    weights: Optional[NDArray[np.float32]] = None,
) -> torch.Tensor:
    """Cluster ``features`` into ``num_samples`` Faiss K-Means clusters and return
    the indices of the points closest (Euclidean) to each centroid, all unique.

    Uses the same Faiss K-Means configuration as ``cluster_features`` (K-Means++
    init, 100 iterations, 1..512 points per centroid). If two centroids share the
    same nearest neighbour, centroids are processed in order of increasing distance
    and each collided centroid takes its nearest *not-yet-selected* point.
    """
    num_samples = int(num_samples)
    features = np.ascontiguousarray(features, dtype=np.float32)
    n = features.shape[0]

    if num_samples > n:
        raise ValueError(f"Cannot select {num_samples} unique points out of {n}")

    if num_samples == n:
        return torch.arange(n, dtype=torch.int64)

    kmeans_weights: Optional[NDArray[np.float32]] = None
    if weights is not None:
        w = np.ascontiguousarray(weights, dtype=np.float32).ravel()
        if len(w) != n:
            raise ValueError(f"weights length ({len(w)}) must match features ({n})")
        if np.isfinite(w).all() and float(w.sum()) > 0.0 and float(w.min()) >= 0.0:
            kmeans_weights = w

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vectors = torch.from_numpy(features).to(device)
    use_faiss_gpu = getattr(faiss, "get_num_gpus", lambda: 0)() > 0
    init_idx = _kmeans_pp_init_safe(vectors, num_samples)

    if not use_faiss_gpu and torch.cuda.is_available():
        w_t = (
            torch.from_numpy(kmeans_weights).to(device)
            if kmeans_weights is not None
            else None
        )
        centroids = _torch_gpu_kmeans(vectors, vectors[init_idx], niter=niter, weights=w_t)
    else:
        kmeans = faiss.Kmeans(
            features.shape[1],
            num_samples,
            niter=niter,
            gpu=1 if use_faiss_gpu else False,
            verbose=False,
            min_points_per_centroid=1,
            max_points_per_centroid=512,
        )
        kmeans.train(features, weights=kmeans_weights, init_centroids=features[init_idx])
        centroids = torch.from_numpy(kmeans.centroids).to(device)

    dist = torch.cdist(centroids, vectors)  # (k, n) Euclidean distances
    min_dist, nn_idx = dist.min(dim=1)
    taken = torch.zeros(n, dtype=torch.bool, device=device)
    selected = torch.empty(num_samples, dtype=torch.int64)

    for c in torch.argsort(min_dist).tolist():
        j = int(nn_idx[c])

        if taken[j]:  # collision: fall back to the nearest unselected point
            j = int(dist[c].masked_fill(taken, float("inf")).argmin())

        taken[j] = True
        selected[c] = j

    return selected
