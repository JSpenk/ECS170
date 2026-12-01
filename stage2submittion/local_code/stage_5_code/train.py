import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from Dataset_Loader_Node_Classification import Dataset_Loader
from model import GCN


def train_model(dataset_name, hidden=64, epochs=200,
                lr=0.01, dropout=0.5, seed=42):

    # Reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cpu")

    # Load dataset
    data = Dataset_Loader(dataset_name, seed=seed).load()

    graph = data["graph"]
    splits = data["train_test_val"]

    x = graph["X"].to(device)
    y = graph["y"].to(device)
    adj = graph["utility"]["A"].to(device)

    idx_train = splits["idx_train"].to(device)
    idx_val = splits["idx_val"].to(device)
    idx_test = splits["idx_test"].to(device)

    # Initialize GCN
    model = GCN(
        n_features=x.shape[1],
        n_hidden=hidden,
        n_classes=len(torch.unique(y)),
        dropout=dropout
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=5e-4
    )

    train_losses = []
    val_losses = []

    start_time = time.time()

    # Training loop
    for epoch in range(epochs):

        model.train()
        optimizer.zero_grad()

        output = model(x, adj)

        loss = F.cross_entropy(
            output[idx_train],
            y[idx_train]
        )

        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

        # Validation
        model.eval()

        with torch.no_grad():

            output = model(x, adj)

            val_loss = F.cross_entropy(
                output[idx_val],
                y[idx_val]
            )

            val_losses.append(val_loss.item())

            val_pred = output[idx_val].argmax(dim=1)

            val_acc = (
                val_pred == y[idx_val]
            ).float().mean().item()

        if (epoch + 1) % 20 == 0:

            print(
                f"Epoch {epoch + 1:3d}/{epochs} | "
                f"Train Loss: {loss.item():.4f} | "
                f"Val Loss: {val_loss.item():.4f} | "
                f"Val Accuracy: {val_acc:.4f}"
            )

    training_time = time.time() - start_time

    # Evaluate on testing set
    model.eval()

    with torch.no_grad():

        output = model(x, adj)

        predictions = output[idx_test].argmax(dim=1)

        y_pred = predictions.cpu().numpy()
        y_true = y[idx_test].cpu().numpy()

        embeddings = model.encode(x, adj)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    # Print results
    results = (
        f"Dataset: {dataset_name}\n"
        f"Hidden dimension: {hidden}\n"
        f"Epochs: {epochs}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Precision: {precision:.4f}\n"
        f"Recall: {recall:.4f}\n"
        f"F1 Score: {f1:.4f}\n"
        f"Training time: {training_time:.2f} seconds\n"
    )

    print("\n" + "=" * 40)
    print(results)
    print("=" * 40)

    # Create results folder
    result_dir = (
        Path(__file__).resolve().parent.parent
        / "result"
        / dataset_name
        / f"hidden_{hidden}"
    )

    result_dir.mkdir(parents=True, exist_ok=True)

    # Save learning curves
    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, epochs + 1),
        train_losses,
        label="Training Loss"
    )

    plt.plot(
        range(1, epochs + 1),
        val_losses,
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"GCN Learning Curve - {dataset_name.capitalize()}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        result_dir / "learning_curve.png",
        dpi=300
    )

    plt.close()

    # Save evaluation results
    with open(result_dir / "metrics.txt", "w") as f:
        f.write(results)

    # Save trained model
    torch.save(
        model.state_dict(),
        result_dir / "model.pth"
    )

    # Save node embeddings
    np.save(
        result_dir / "embeddings.npy",
        embeddings.cpu().numpy()
    )

    print(f"Results saved to: {result_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        default="cora",
        choices=["cora", "citeseer", "pubmed"]
    )

    parser.add_argument(
        "--hidden",
        type=int,
        default=64
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=200
    )

    args = parser.parse_args()

    train_model(
        dataset_name=args.dataset,
        hidden=args.hidden,
        epochs=args.epochs
    )