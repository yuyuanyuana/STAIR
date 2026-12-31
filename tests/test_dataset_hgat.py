import numpy as np
import torch
from anndata import AnnData

from STAIR.embedding.dataset_hgat import hgat_data


def test_capped_cross_slice_edges_are_reciprocal():
    # Identical latent vectors put all 1,001,000 pairs above the cutoff.
    n_a, n_b = 1001, 1000
    n = n_a + n_b
    adata = AnnData(np.ones((n, 1), dtype=np.float32))
    adata.obs["batch"] = ["a"] * n_a + ["b"] * n_b
    adata.obsm["latent"] = adata.X
    adata.obsm["spatial"] = np.column_stack((np.arange(n), np.zeros(n)))

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(9107)
        graph, _, _ = hgat_data(adata, batch_key="batch", batch_order=["a", "b"])

    ab = graph["a", "1", "b"].edge_index
    ba = graph["b", "1", "a"].edge_index
    assert ab.shape == ba.shape == (2, 1_000_000)

    # Compare (a, b) pairs independently of edge order.
    forward = ab[0] * n_b + ab[1]
    reverse = ba[1] * n_b + ba[0]
    torch.testing.assert_close(torch.bincount(forward), torch.bincount(reverse))
