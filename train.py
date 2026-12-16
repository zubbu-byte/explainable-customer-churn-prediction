from pathlib import Path
import copy
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from src.bnn import BayesianChurnNet, save_bnn
from src.data import load_telco_data
from src.explain import compute_global_shap
from src.preprocess import split_and_preprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"


def set_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
        "threshold": float(threshold),
    }


def find_best_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 181):
        score = f1_score(y_val, (val_probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 4)


def train_pipeline() -> dict:
    set_seeds(42)
    df, data_path = load_telco_data()
    try:
        rel_data_path = str(data_path.relative_to(PROJECT_ROOT))
    except ValueError:
        rel_data_path = str(data_path)
    print(f"Using dataset: {rel_data_path} ({len(df)} rows)")

    data = split_and_preprocess(df, artifacts_dir=ARTIFACTS_DIR, random_state=42, save=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    n_train = len(X_train)

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32))),
        batch_size=128,
        shuffle=True,
    )
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val.astype(np.float32))

    model = BayesianChurnNet(in_features=X_train.shape[1], hidden1=64, hidden2=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience = 15
    no_improve = 0
    train_losses, val_losses = [], []

    for epoch in range(1, 151):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb) + model.kl_divergence() / n_train
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(xb)
        train_loss = epoch_loss / n_train

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float((criterion(val_logits, y_val_t) + model.kl_divergence() / n_train).item())

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best val loss: {best_val_loss:.4f})")
                break

    model.load_state_dict(best_state)
    model.eval()

    val_stats = model.predict_mc(X_val, n_samples=100, seed=42)
    best_threshold = find_best_threshold(y_val, val_stats["mean"])
    q33, q66 = [float(v) for v in np.quantile(val_stats["std"], [0.33, 0.66])]

    test_stats = model.predict_mc(X_test, n_samples=100, seed=42)
    bnn_metrics = compute_metrics(y_test, test_stats["mean"], best_threshold)

    baseline = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    baseline.fit(X_train, y_train)
    base_val_probs = baseline.predict_proba(X_val)[:, 1]
    base_threshold = find_best_threshold(y_val, base_val_probs)
    base_test_probs = baseline.predict_proba(X_test)[:, 1]
    baseline_metrics = compute_metrics(y_test, base_test_probs, base_threshold)

    if bnn_metrics["roc_auc"] < 0.78:
        raise RuntimeError(
            f"BNN ROC-AUC {bnn_metrics['roc_auc']:.4f} is below 0.78 sanity floor."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_bnn(model, ARTIFACTS_DIR / "bnn.pt")

    config = {
        "data_source": rel_data_path,
        "threshold": best_threshold,
        "n_mc_samples": 100,
        "uncertainty_quantiles": {"q33": q33, "q66": q66},
        "risk_bands": {"low_max": 0.3, "medium_max": 0.6},
        "epochs_trained": len(train_losses),
        "best_val_loss": float(best_val_loss),
    }
    (ARTIFACTS_DIR / "config.json").write_text(json.dumps(config, indent=2))

    metrics_payload = {"bnn": bnn_metrics, "logistic_regression": baseline_metrics}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(train_losses) + 1), train_losses, label="Train ELBO")
    ax.plot(range(1, len(val_losses) + 1), val_losses, label="Val ELBO")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("BNN Training & Validation Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curve.png", dpi=150)
    plt.close(fig)

    print("Computing global SHAP feature importance...")
    compute_global_shap(
        model=model,
        background=data["background"],
        X_test=X_test,
        feature_names=data["feature_names"],
        artifacts_dir=ARTIFACTS_DIR,
        reports_dir=REPORTS_DIR,
        n_rows=150,
        nsamples=100,
        seed=42,
    )

    print("\nTest Set Comparison:")
    print(f"{'Model':<22} {'ROC-AUC':>8} {'PR-AUC':>8} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Thresh':>8}")
    for label, m in [("BNN (BayesByBackprop)", bnn_metrics), ("LogisticRegression", baseline_metrics)]:
        print(
            f"{label:<22} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f} {m['accuracy']:>8.4f} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['threshold']:>8.4f}"
        )
    return metrics_payload


if __name__ == "__main__":
    train_pipeline()
