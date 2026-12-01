"""
Phase 1 (validation variant) - supervised spectral-type classification with a
proper train / validation / test split.

This is a standalone companion to supervised.py (which it does NOT modify).
supervised.py uses a single 75/25 train/test split with fixed hyperparameters.
Here we instead:

  1. Split the data three ways, stratified:  60% train / 20% validation / 20% test.
  2. For each model, fit several hyperparameter candidates on the TRAIN set and
     score them on the VALIDATION set (the test set is never touched here).
  3. Select the best candidate per model by validation macro-F1, refit it on
     train + validation, and report a single final evaluation on the TEST set.

This keeps the test set untouched during model selection, so the reported test
metrics are an unbiased estimate of generalization.

Target : spectraltype_esphs  (O, B, A, F, G, K, M, CSTAR)
Features: photometry / colors only -- deliberately NOT temperature.

Outputs go to figures/val/.

Usage:
    python src/val_supervised.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    ConfusionMatrixDisplay,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# Dedicated output folder for the validation variant.
FIG_DIR = Path(__file__).resolve().parent.parent / "figures" / "val"

# Photometric features only (no teff / lum, matching supervised.py).
FEATURES = [
    "bp_rp_color",
    "abs_g_mag",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
]
TARGET = "spectraltype_esphs"
SPECTRAL_ORDER = ["O", "B", "A", "F", "G", "K", "M", "CSTAR"]

RANDOM_STATE = 42
# 20% test, then 25% of the remaining 80% as validation => 60/20/20 overall.
TEST_SIZE = 0.20
VAL_SIZE_OF_REMAINDER = 0.25


def load_clean() -> pd.DataFrame:
    path = DATA_DIR / "gaia_dr3_clean.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/preprocess.py` first."
        )
    return pd.read_parquet(path)


def model_grid() -> dict[str, list[tuple[str, object]]]:
    """Return, per model, a list of (config_name, estimator) candidates.

    Each estimator still handles class imbalance via class_weight='balanced'.
    The grids are intentionally small to keep runtime modest; the point is to
    demonstrate validation-based selection, not exhaustive tuning.
    """
    logreg_candidates = [
        (
            f"C={c}",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight="balanced", C=c),
            ),
        )
        for c in (0.1, 1.0, 10.0)
    ]
    rf_candidates = [
        (
            f"max_depth={depth}",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=depth,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        )
        for depth in (None, 10, 20)
    ]
    return {"logreg": logreg_candidates, "random_forest": rf_candidates}


def plot_confusion(y_true, y_pred, labels, out: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format=".2f")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[val] saved -> {out}")


def plot_feature_importance(model, out: Path) -> None:
    if not hasattr(model, "feature_importances_"):
        return
    importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(importances.index, importances.values)
    ax.set_xlabel("Importance")
    ax.set_title("Random forest feature importance (validation-selected model)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[val] saved -> {out}")


def plot_validation_selection(
    selection: dict[str, list[tuple[str, float]]],
    chosen: dict[str, str],
    out: Path,
) -> None:
    """Bar chart of validation macro-F1 per candidate, per model."""
    n = len(selection)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), squeeze=False)
    for ax, (name, scores) in zip(axes[0], selection.items()):
        cfgs = [c for c, _ in scores]
        vals = [v for _, v in scores]
        colors = ["tab:green" if c == chosen[name] else "tab:gray" for c in cfgs]
        ax.bar(cfgs, vals, color=colors)
        ax.set_title(f"{name} - validation macro-F1")
        ax.set_ylabel("Validation macro-F1")
        ax.set_xlabel("hyperparameter candidate")
        ax.set_ylim(0, max(vals) * 1.15)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(
            0.98,
            0.02,
            "green = selected",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="tab:green",
        )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[val] saved -> {out}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_clean()
    X = df[FEATURES].to_numpy()
    y = df[TARGET].to_numpy()
    present_labels = [c for c in SPECTRAL_ORDER if c in set(y)]

    # Three-way stratified split: 60% train / 20% val / 20% test.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=VAL_SIZE_OF_REMAINDER,
        stratify=y_trainval,
        random_state=RANDOM_STATE,
    )
    print(
        f"[val] split: train={len(X_train):,}  val={len(X_val):,}  "
        f"test={len(X_test):,}  (total={len(X):,})"
    )

    selection: dict[str, list[tuple[str, float]]] = {}
    chosen: dict[str, str] = {}
    final: dict[str, tuple[str, float, float]] = {}

    for name, candidates in model_grid().items():
        print(f"\n[val] === {name}: selecting on validation set ===")
        scores: list[tuple[str, float]] = []
        best = None  # (cfg_name, estimator, val_f1)
        for cfg_name, model in candidates:
            model.fit(X_train, y_train)
            val_pred = model.predict(X_val)
            val_f1 = f1_score(
                y_val, val_pred, average="macro", labels=present_labels
            )
            scores.append((cfg_name, float(val_f1)))
            print(f"[val]   {cfg_name:<14} validation macro-F1 = {val_f1:.3f}")
            if best is None or val_f1 > best[2]:
                best = (cfg_name, model, float(val_f1))

        selection[name] = scores
        best_cfg, best_model, best_val_f1 = best
        chosen[name] = best_cfg
        print(f"[val]   -> selected {best_cfg} (validation macro-F1 = {best_val_f1:.3f})")

        # Refit the selected model on train + validation, evaluate once on test.
        best_model.fit(X_trainval, y_trainval)
        test_pred = best_model.predict(X_test)
        test_f1 = f1_score(y_test, test_pred, average="macro", labels=present_labels)
        final[name] = (best_cfg, best_val_f1, float(test_f1))

        print(f"[val]   TEST macro-F1 = {test_f1:.3f}")
        print(
            classification_report(
                y_test, test_pred, labels=present_labels, zero_division=0
            )
        )

        plot_confusion(
            y_test,
            test_pred,
            present_labels,
            FIG_DIR / f"confusion_{name}.png",
            f"Confusion matrix (row-normalized, TEST) - {name} [{best_cfg}]",
        )
        if name == "random_forest":
            plot_feature_importance(best_model, FIG_DIR / "feature_importance.png")

    plot_validation_selection(selection, chosen, FIG_DIR / "validation_selection.png")

    print("\n[val] summary (validation-selected models):")
    print(f"  {'model':<14} {'selected':<14} {'val macroF1':>12} {'test macroF1':>13}")
    for name, (cfg, val_f1, test_f1) in sorted(
        final.items(), key=lambda kv: -kv[1][2]
    ):
        print(f"  {name:<14} {cfg:<14} {val_f1:>12.3f} {test_f1:>13.3f}")


if __name__ == "__main__":
    main()
