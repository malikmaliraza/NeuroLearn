"""
Train, evaluate and save the three models (requirements FR-02 and FR-07).

Run:  python -m scripts.train_models
Saves:
  models/mlp.pt, models/lstm.pt, models/autoencoder.pt   (weights + dimensions)
  models/preprocessors.joblib                            (scalers fitted on train only)
  reports/metrics.json                                   (all numbers for the dashboard)
  reports/figures/*.png                                  (static figures for the report)
"""
import json
import platform
import random
import time

import joblib
import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_recall_curve,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import config
from src.features import TABULAR_FEATURES, tabular_from_weekly
from src.models import MLP, Autoencoder, LSTMForecaster
from src.preprocess import TabularPreprocessor, WeeklyPreprocessor


def typical_week_marks(w):
    """Average marks per week among students who submitted something that week (NaN if none)."""
    f = config.WEEKLY_FEATURES.index
    n = w[:, :, f("assignments_submitted")] + w[:, :, f("quizzes_attempted")]
    tot = (w[:, :, f("assignment_marks")] * w[:, :, f("assignments_submitted")]
           + w[:, :, f("quiz_marks")] * w[:, :, f("quizzes_attempted")])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (tot.sum(0) / n.sum(0)).round(2).tolist()


def set_seed(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit(model, train_xy, val_xy, loss_fn, name):
    """Generic training loop with Adam, weight decay and early stopping on val loss."""
    opt = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE,
                           weight_decay=config.WEIGHT_DECAY)
    g = torch.Generator().manual_seed(config.SEED)
    loader = DataLoader(TensorDataset(*train_xy), batch_size=config.BATCH_SIZE,
                        shuffle=True, generator=g)
    best, best_state, wait, hist = float("inf"), None, 0, {"train_loss": [], "val_loss": []}
    for epoch in range(config.MAX_EPOCHS):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(val_xy[0]), val_xy[1]).item()
        hist["train_loss"].append(total / len(train_xy[0]))
        hist["val_loss"].append(val)
        if val < best - 1e-5:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= config.PATIENCE:
                break
    model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val_loss"]) + 1)
    print(f"  {name}: stopped after {len(hist['val_loss'])} epochs "
          f"(best epoch {hist['best_epoch']}, val loss {best:.4f})")
    return hist


def classification_metrics(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    out = {"accuracy": accuracy_score(y, pred),
           "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0),
           "f1": f1_score(y, pred, zero_division=0)}
    out["roc_auc"] = roc_auc_score(y, prob) if len(set(y)) > 1 else float("nan")
    return {k: round(float(v), 4) for k, v in out.items()}


def regression_metrics(y, pred):
    return {"mae": round(float(mean_absolute_error(y, pred)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(y, pred))), 3),
            "r2": round(float(r2_score(y, pred)), 4)}


def curves(y, prob, n=120):
    """ROC, precision-recall and calibration points (down-sampled for the dashboard)."""
    fpr, tpr, _ = roc_curve(y, prob)
    pr, rc, _ = precision_recall_curve(y, prob)
    k = lambda a: np.linspace(0, len(a) - 1, min(n, len(a))).astype(int)  # noqa: E731
    frac, mean_pred = calibration_curve(y, prob, n_bins=10, strategy="quantile")
    return {"roc": {"fpr": fpr[k(fpr)].round(4).tolist(), "tpr": tpr[k(tpr)].round(4).tolist()},
            "pr": {"precision": pr[k(pr)].round(4).tolist(), "recall": rc[k(rc)].round(4).tolist(),
                   "average_precision": round(float(average_precision_score(y, prob)), 4)},
            "calibration": {"predicted": mean_pred.round(4).tolist(), "observed": frac.round(4).tolist()}}


def describe(model):
    return {"parameters": int(sum(p.numel() for p in model.parameters())),
            "layers": [str(m) for m in model.modules()
                       if len(list(m.children())) == 0 and not isinstance(m, torch.nn.Identity)]}


def fairness_table(test, y, prob):
    """Compare model behaviour across available groups (descriptive only)."""
    rows = []
    pred = (prob >= 0.5).astype(int)
    for col in config.FAIRNESS_GROUPS:
        for grp, idx in test.groupby(col).groups.items():
            i = test.index.get_indexer(idx)
            yt, yp = y[i], pred[i]
            pos, neg = yt == 1, yt == 0
            rows.append({"attribute": col, "group": str(grp), "n": int(len(i)),
                         "actual_at_risk_rate": round(float(yt.mean()), 3),
                         "predicted_at_risk_rate": round(float(yp.mean()), 3),
                         "accuracy": round(float((yt == yp).mean()), 3),
                         "recall": round(float(yp[pos].mean()), 3) if pos.any() else None,
                         "false_positive_rate": round(float(yp[neg].mean()), 3) if neg.any() else None})
    return rows


def main():
    t0 = time.time()
    set_seed()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = joblib.load(config.PROCESSED_DIR / "dataset.joblib")
    table, weekly = data["table"], data["weekly"]
    tab = tabular_from_weekly(weekly, table[config.STATIC_FEATURES])
    split = table["split"].to_numpy()
    tr, va, te = (split == "train"), (split == "val"), (split == "test")

    tab_pp = TabularPreprocessor().fit(tab[tr])
    wk_pp = WeeklyPreprocessor().fit(weekly[tr])
    X = tab_pp.transform(tab)
    W = wk_pp.transform(weekly)
    T = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    metrics = {"created": time.strftime("%Y-%m-%d %H:%M"), "seed": config.SEED,
               "model_version": "neurolearn-" + time.strftime("%Y%m%d-%H%M"),
               "dataset": "synthetic sample" if (config.RAW_DIR / "SYNTHETIC_DATA.txt").exists() else "OULAD",
               "environment": {"python": platform.python_version(), "torch": torch.__version__},
               "config": {k: getattr(config, k) for k in [
                   "CUTOFF_WEEKS", "TEST_PRESENTATION", "MLP_HIDDEN", "MLP_DROPOUT",
                   "LSTM_HIDDEN", "LSTM_LAYERS", "AE_HIDDEN", "AE_THRESHOLD_PERCENTILE",
                   "BATCH_SIZE", "LEARNING_RATE", "WEIGHT_DECAY", "MAX_EPOCHS", "PATIENCE"]},
               "split_sizes": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}}

    # ------------------------------------------------------------------ MLP
    print("Training Model A - MLP (at-risk classification)")
    y = table["at_risk"].to_numpy()
    pos_weight = torch.tensor((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()))
    mlp = MLP(X.shape[1])
    mlp_hist = fit(mlp, (T(X[tr]), T(y[tr])), (T(X[va]), T(y[va])),
                   nn.BCEWithLogitsLoss(pos_weight=pos_weight), "MLP")
    mlp.eval()
    with torch.no_grad():
        prob = torch.sigmoid(mlp(T(X[te]))).numpy()
    logreg = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
    dummy = DummyClassifier(strategy="most_frequent").fit(X[tr], y[tr])
    test_tbl = table[te].reset_index(drop=True)
    metrics["mlp"] = {
        "target": "at_risk (final_result Fail/Withdrawn = 1)",
        "test": classification_metrics(y[te], prob),
        "baselines": {"majority_class": classification_metrics(y[te], dummy.predict_proba(X[te])[:, 1]),
                      "logistic_regression": classification_metrics(y[te], logreg.predict_proba(X[te])[:, 1])},
        "confusion_matrix": confusion_matrix(y[te], (prob >= .5).astype(int)).tolist(),
        "history": mlp_hist,
        "class_balance_train": round(float(y[tr].mean()), 3),
        "fairness": fairness_table(test_tbl, y[te], prob),
        "curves": curves(y[te], prob),
        "curves_logreg": curves(y[te], logreg.predict_proba(X[te])[:, 1]),
        "architecture": describe(mlp),
        "input_features": TABULAR_FEATURES,
    }
    torch.save({"state_dict": mlp.state_dict(),
                "dims": {"n_in": X.shape[1], "hidden": config.MLP_HIDDEN,
                         "dropout": config.MLP_DROPOUT}}, config.MODELS_DIR / "mlp.pt")

    # ------------------------------------------------------------------ LSTM
    print("Training Model B - LSTM (future score forecast)")
    fs = table["future_score"].to_numpy()
    has = ~np.isnan(fs)
    trl, val_, tel = tr & has, va & has, te & has
    lstm = LSTMForecaster(W.shape[2])
    lstm_hist = fit(lstm, (T(W[trl]), T(fs[trl] / 100)), (T(W[val_]), T(fs[val_] / 100)),
                    nn.MSELoss(), "LSTM")
    lstm.eval()
    with torch.no_grad():
        pred = np.clip(lstm(T(W[tel])).numpy() * 100, 0, 100)
    train_mean = float(np.nanmean(fs[trl]))
    persistence = table["past_score_mean"].to_numpy()[tel]
    persistence = np.where(np.isnan(persistence), train_mean, persistence)
    lin = LinearRegression().fit(X[trl], fs[trl])
    rng = np.random.default_rng(config.SEED)
    sample = rng.choice(tel.sum(), min(400, tel.sum()), replace=False)
    metrics["lstm"] = {
        "target": "average score of assessments submitted after the cutoff (0-100)",
        "test": regression_metrics(fs[tel], pred),
        "baselines": {"persistence (past average)": regression_metrics(fs[tel], persistence),
                      "train_mean": regression_metrics(fs[tel], np.full(tel.sum(), train_mean)),
                      "linear_regression (tabular)": regression_metrics(fs[tel], np.clip(lin.predict(X[tel]), 0, 100))},
        "history": lstm_hist,
        "n_train": int(trl.sum()), "n_test": int(tel.sum()),
        "scatter": {"actual": fs[tel][sample].round(1).tolist(), "predicted": pred[sample].round(1).tolist()},
        "residuals_sample": (pred - fs[tel])[sample].round(2).tolist(),
        "within_10_points": round(float((np.abs(pred - fs[tel]) <= 10).mean()), 4),
        "architecture": describe(lstm),
        "input_features": config.WEEKLY_FEATURES,
    }
    torch.save({"state_dict": lstm.state_dict(),
                "dims": {"n_features": W.shape[2], "hidden": config.LSTM_HIDDEN,
                         "layers": config.LSTM_LAYERS, "dropout": config.LSTM_DROPOUT}},
               config.MODELS_DIR / "lstm.pt")

    # ------------------------------------------------------------------ Autoencoder
    print("Training Model C - Autoencoder (unusual-pattern detection)")
    ae = Autoencoder(X.shape[1])
    ae_hist = fit(ae, (T(X[tr]), T(X[tr])), (T(X[va]), T(X[va])), nn.MSELoss(), "Autoencoder")
    err_val = ae.reconstruction_error(T(X[va])).numpy()
    err_test = ae.reconstruction_error(T(X[te])).numpy()
    threshold = float(np.percentile(err_val, config.AE_THRESHOLD_PERCENTILE))
    flag = (err_test > threshold).astype(int)
    metrics["autoencoder"] = {
        "threshold": threshold,
        "threshold_rule": f"{config.AE_THRESHOLD_PERCENTILE}th percentile of validation error",
        "flag_rate_test": round(float(flag.mean()), 4),
        "history": ae_hist,
        # evenly spaced sample of the sorted errors, enough to draw the histogram
        "errors_test_sample": np.sort(err_test)[:: max(1, len(err_test) // 400)].round(4).tolist(),
        "proxy_check": {
            "note": "No true 'anomaly' label exists. As a weak proxy we compare flags with "
                    "the at-risk outcome. This is NOT evidence of disengagement or misconduct.",
            "at_risk_rate_flagged": round(float(y[te][flag == 1].mean()), 3) if flag.any() else None,
            "at_risk_rate_not_flagged": round(float(y[te][flag == 0].mean()), 3),
            "precision_vs_at_risk": round(float(precision_score(y[te], flag, zero_division=0)), 3),
            "recall_vs_at_risk": round(float(recall_score(y[te], flag, zero_division=0)), 3),
        },
        "architecture": describe(ae),
    }
    torch.save({"state_dict": ae.state_dict(), "threshold": threshold,
                "dims": {"n_in": X.shape[1], "hidden": config.AE_HIDDEN}},
               config.MODELS_DIR / "autoencoder.pt")

    joblib.dump({"tabular": tab_pp, "weekly": wk_pp, "tabular_features": TABULAR_FEATURES,
                 "lstm_train_mean": train_mean,
                 # typical (training) values, shown to users for comparison
                 "raw_feature_means": tab[tr].mean().to_dict(),
                 "weekly_typical": weekly[tr].mean(0),
                 "weekly_typical_marks": typical_week_marks(weekly[tr])}, config.MODELS_DIR / "preprocessors.joblib")
    metrics["training_seconds"] = round(time.time() - t0, 1)
    with open(config.REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    save_figures(metrics, err_test, threshold)
    print_summary(metrics)


def save_figures(m, err_test, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, key, title in zip(axes, ["mlp", "lstm", "autoencoder"], ["MLP", "LSTM", "Autoencoder"]):
        h = m[key]["history"]
        ax.plot(h["train_loss"], label="train")
        ax.plot(h["val_loss"], label="validation")
        ax.axvline(h["best_epoch"] - 1, ls="--", c="grey", lw=1)
        ax.set_title(f"{title} loss"), ax.set_xlabel("epoch"), ax.legend()
    fig.tight_layout(), fig.savefig(config.FIGURES_DIR / "training_curves.png", dpi=120)
    plt.close(fig)

    cm = np.array(m["mlp"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center")
    ax.set_xticks([0, 1], ["not at risk", "at risk"]), ax.set_yticks([0, 1], ["not at risk", "at risk"])
    ax.set_xlabel("predicted"), ax.set_ylabel("actual"), ax.set_title("MLP confusion matrix (test)")
    fig.tight_layout(), fig.savefig(config.FIGURES_DIR / "mlp_confusion_matrix.png", dpi=120)
    plt.close(fig)

    s = m["lstm"]["scatter"]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(s["actual"], s["predicted"], s=8, alpha=.5)
    ax.plot([0, 100], [0, 100], c="grey", ls="--")
    ax.set_xlabel("actual future score"), ax.set_ylabel("predicted"), ax.set_title("LSTM (test)")
    fig.tight_layout(), fig.savefig(config.FIGURES_DIR / "lstm_scatter.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(err_test, bins=50)
    ax.axvline(threshold, c="red", ls="--", label="threshold")
    ax.set_xlabel("reconstruction error"), ax.set_title("Autoencoder error (test)"), ax.legend()
    fig.tight_layout(), fig.savefig(config.FIGURES_DIR / "autoencoder_errors.png", dpi=120)
    plt.close(fig)


def print_summary(m):
    print("\n=== Test results ===")
    print("MLP        ", m["mlp"]["test"])
    for k, v in m["mlp"]["baselines"].items():
        print(f"  baseline {k:<28}", v)
    print("LSTM       ", m["lstm"]["test"])
    for k, v in m["lstm"]["baselines"].items():
        print(f"  baseline {k:<28}", v)
    print("Autoencoder flag rate (test):", m["autoencoder"]["flag_rate_test"],
          "| proxy check:", m["autoencoder"]["proxy_check"]["at_risk_rate_flagged"],
          "vs", m["autoencoder"]["proxy_check"]["at_risk_rate_not_flagged"])
    print(f"Done in {m['training_seconds']}s. Metrics saved to reports/metrics.json")


if __name__ == "__main__":
    main()
