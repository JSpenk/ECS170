from pathlib import Path

import torch
import numpy as np
import scipy.sparse as sp


class Dataset_Loader:

    def __init__(self, dataset_name, seed=42):
        self.dataset_name = dataset_name.lower()
        self.seed = seed

        self.dataset_source_folder_path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "stage_5_data"
            / self.dataset_name
        )

    def adj_normalize(self, mx):
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -0.5).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)

        return r_mat_inv.dot(mx).dot(r_mat_inv)

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        sparse_mx = sparse_mx.tocoo().astype(np.float32)

        indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col))
            .astype(np.int64)
        )

        values = torch.from_numpy(sparse_mx.data)

        return torch.sparse_coo_tensor(
            indices, values, sparse_mx.shape
        ).coalesce()

    def load(self):

        print(f"Loading {self.dataset_name} dataset...")

        # Load node data
        node_data = np.genfromtxt(
            self.dataset_source_folder_path / "node",
            dtype=str
        )

        # Extract node IDs, features and labels
        node_ids = node_data[:, 0]
        features = node_data[:, 1:-1].astype(np.float32)

        classes, labels = np.unique(
            node_data[:, -1], return_inverse=True
        )

        # Map node IDs to matrix indices
        idx_map = {
            node_id: i
            for i, node_id in enumerate(node_ids)
        }

        # Load graph connections
        raw_edges = np.genfromtxt(
            self.dataset_source_folder_path / "link",
            dtype=str
        )

        edges = np.array([
            [idx_map[a], idx_map[b]]
            for a, b in raw_edges
        ])

        # Construct adjacency matrix
        n = len(node_ids)

        adj = sp.coo_matrix(
            (
                np.ones(len(edges), dtype=np.float32),
                (edges[:, 0], edges[:, 1])
            ),
            shape=(n, n)
        )

        # Convert to undirected graph
        adj = adj.maximum(adj.T)

        # Add self-loops and normalize
        adj = self.adj_normalize(
            adj + sp.eye(n, dtype=np.float32)
        )

        # Generate random dataset partitions
        rng = np.random.default_rng(self.seed)

        idx_train = []
        idx_test = []
        idx_val = []

        test_per_class = (
            150 if self.dataset_name == "cora" else 200
        )

        for c in range(len(classes)):

            indices = np.where(labels == c)[0]
            rng.shuffle(indices)

            idx_train.extend(indices[:20])

            idx_test.extend(
                indices[20:20 + test_per_class]
            )

            remaining = indices[20 + test_per_class:]

            idx_val.extend(remaining[:30])

        # Convert to PyTorch tensors
        features = torch.FloatTensor(features)
        labels = torch.LongTensor(labels)
        adj = self.sparse_mx_to_torch_sparse_tensor(adj)

        return {
            "graph": {
                "node": idx_map,
                "edge": edges,
                "X": features,
                "y": labels,
                "utility": {"A": adj}
            },
            "train_test_val": {
                "idx_train": torch.LongTensor(idx_train),
                "idx_test": torch.LongTensor(idx_test),
                "idx_val": torch.LongTensor(idx_val)
            }
        }


# Test the dataset loader
if __name__ == "__main__":

    for name in ["cora", "citeseer", "pubmed"]:

        loader = Dataset_Loader(name)
        data = loader.load()

        graph = data["graph"]
        splits = data["train_test_val"]

        print("Nodes:", graph["X"].shape[0])
        print("Features:", graph["X"].shape[1])
        print("Classes:", len(torch.unique(graph["y"])))
        print("Training nodes:", len(splits["idx_train"]))
        print("Testing nodes:", len(splits["idx_test"]))
        print("Validation nodes:", len(splits["idx_val"]))
        print("-" * 40)