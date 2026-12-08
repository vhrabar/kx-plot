"""
Write the machine-learning demo tables to kx/data/: binary, multiclass, regression, history, importance, curves
and cv as CSV, and shap as NPZ.
"""
import os

import numpy as np
import pandas as pd

SEED = 5
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kx", "data")
CLASSES = ("cat", "dog", "bird")
FEATURES = ("age", "income", "tenure", "visits", "basket_size", "discount", "region", "device", "weekday", "hour",
            "returns", "reviews", "email_opens", "referrals", "plan")


def _sigmoid(v: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-v))


def binary(rng: np.random.Generator, n: int = 1000) -> pd.DataFrame:
    """Two models scoring the same 0/1 outcome: gbm ranks better but is overconfident, logreg is calibrated."""
    logit = rng.normal(-0.4, 1.6, n)
    y = (rng.random(n) < _sigmoid(logit)).astype(int)
    gbm = _sigmoid(2.2 * (logit + rng.normal(0, 0.6, n)))
    seen = logit + rng.normal(0, 1.3, n)
    logreg = _sigmoid(0.85 * (-0.4 + 0.6 * (seen + 0.4)))       # E[logit | seen], shrunk for the noise: calibrated
    return pd.DataFrame({"y": y, "gbm": gbm.round(4), "logreg": logreg.round(4)})


def multiclass(rng: np.random.Generator, n: int = 600) -> pd.DataFrame:
    """Three classes with one probability column each, summing to 1, and the predicted class."""
    y = rng.choice(len(CLASSES), n, p=[0.45, 0.35, 0.2])
    logits = 1.8 * np.eye(len(CLASSES))[y] + rng.normal(0, 1, (n, len(CLASSES)))
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    p = p.round(4)
    p[:, -1] = (1 - p[:, :-1].sum(axis=1)).round(4)             # rounding must not break the sum of 1
    df = pd.DataFrame(p, columns=list(CLASSES))
    df.insert(0, "y", np.array(CLASSES)[y])
    df["pred"] = np.array(CLASSES)[p.argmax(axis=1)]
    return df


def regression(rng: np.random.Generator, n: int = 500) -> pd.DataFrame:
    """Actual against predicted values, with the error growing with x. The noise is in actual, so the residuals
    are uncorrelated with predicted (an unbiased model) and fan out as x grows."""
    x = rng.uniform(0, 10, n)
    predicted = 5 + 3 * x + rng.normal(0, 1, n)
    actual = predicted + rng.normal(0, 0.5 + 0.6 * x)
    return pd.DataFrame({"actual": actual.round(3), "predicted": predicted.round(3), "x": x.round(3)})


def history(rng: np.random.Generator, epochs: int = 60) -> pd.DataFrame:
    """Training curves that overfit after about 30 epochs: val_loss turns up while loss keeps falling."""
    e = np.arange(1, epochs + 1)
    loss = 0.25 + 0.9 * np.exp(-e / 10) + rng.normal(0, 0.01, epochs)
    val_loss = 0.38 + 0.85 * np.exp(-e / 9) + 0.00025 * np.maximum(e - 30, 0) ** 2 + rng.normal(0, 0.015, epochs)
    accuracy = 0.95 - 0.45 * np.exp(-e / 10) + rng.normal(0, 0.005, epochs)
    val_accuracy = 0.88 - 0.4 * np.exp(-e / 9) - 0.00008 * np.maximum(e - 30, 0) ** 2 + rng.normal(0, 0.008, epochs)
    return pd.DataFrame({"epoch": e, "loss": loss.round(4), "val_loss": val_loss.round(4),
                         "accuracy": accuracy.round(4), "val_accuracy": val_accuracy.round(4)})


def importance(rng: np.random.Generator) -> pd.DataFrame:
    """Feature importances summing to 1 with their spread across folds, in no particular order."""
    raw = np.exp(-np.arange(len(FEATURES)) / 3) * rng.uniform(0.8, 1.2, len(FEATURES))
    imp = raw / raw.sum()
    std = imp * rng.uniform(0.1, 0.3, len(imp))
    df = pd.DataFrame({"feature": FEATURES, "importance": imp.round(4), "std": std.round(4)})
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def curves(rng: np.random.Generator, folds: int = 5) -> pd.DataFrame:
    """Learning-curve scores per fold: train falls and validation rises as the training set grows."""
    size = np.array([50, 100, 200, 300, 400, 500, 600, 700, 800, 1000])
    df = pd.DataFrame({"size": size})
    train = 0.82 + 0.16 * np.exp(-size / 250)
    val = 0.80 - 0.3 * np.exp(-size / 220)
    for k in range(1, folds + 1):
        df[f"train_{k}"] = (train + rng.normal(0, 0.01, len(size))).round(4)
    for k in range(1, folds + 1):
        df[f"val_{k}"] = (val + rng.normal(0, 0.025, len(size))).round(4)
    return df


def cv(rng: np.random.Generator, folds: int = 5) -> pd.DataFrame:
    """Cross-validation AUC of three models on the same folds: close in mean, their folds overlapping, and fold 3
    hard for every model. Fold by fold gbm beats logreg each time, which the overlap hides."""
    hard = rng.normal(0, 0.012, folds)
    hard[2] -= 0.05
    df = pd.DataFrame({"fold": np.arange(1, folds + 1)})
    for name, mean in (("gbm", 0.87), ("rf", 0.86), ("logreg", 0.845)):
        df[name] = (mean + hard + rng.normal(0, 0.005, folds)).round(4)
    return df


def shap(rng: np.random.Generator, n: int = 500) -> dict[str, np.ndarray]:
    """SHAP values of an additive model on the log-odds, with the feature values. For a sum of one term per
    feature the exact SHAP value is the term minus its mean, so no shap package is needed. income and tenure
    matter most, discount is squared (both ends push up), device is a category coded 0, 1, 2, hour hardly matters."""
    data = {
        "age": rng.normal(40, 12, n).clip(18, 80).round(),
        "income": rng.lognormal(10.5, 0.5, n).round(-2),
        "tenure": rng.uniform(0, 10, n).round(1),
        "visits": rng.poisson(5, n).astype(float),
        "discount": rng.uniform(0, 0.4, n).round(2),
        "device": rng.choice(3, n, p=[0.5, 0.3, 0.2]).astype(float),
        "reviews": rng.poisson(2, n).astype(float),
        "hour": rng.integers(0, 24, n).astype(float),
    }
    terms = {
        "age": 0.02 * data["age"],
        "income": 0.9 * np.log(data["income"]),
        "tenure": -0.25 * data["tenure"],
        "visits": 0.12 * data["visits"],
        "discount": 15 * (data["discount"] - 0.2) ** 2,
        "device": np.array([0.0, 0.5, -0.6])[data["device"].astype(int)],
        "reviews": 0.06 * data["reviews"],
        "hour": 0.01 * np.sin(data["hour"] / 24 * 2 * np.pi),
    }
    values = np.column_stack([t - t.mean() for t in terms.values()]).round(4)
    return {"values": values, "data": np.column_stack(list(data.values())), "features": np.array(list(data))}


def make(seed: int = SEED) -> dict[str, pd.DataFrame | dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return {f.__name__: f(rng) for f in (binary, multiclass, regression, history, importance, curves, cv, shap)}


if __name__ == "__main__":
    for name, table in make().items():
        if isinstance(table, dict):
            out = os.path.join(DATA, f"{name}.npz")
            np.savez_compressed(out, **table)
        else:
            out = os.path.join(DATA, f"{name}.csv")
            table.to_csv(out, index=False)
        print(f"wrote {out}")
