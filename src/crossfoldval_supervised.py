"""
Phase 1 (validation variant) - supervised spectral-type classification with a
proper train / validation / test split.

This is a standalone companion to supervised.py (which it does NOT modify).
supervised.py uses a single 75/25 train/test split with fixed hyperparameters.
Here we instead:

  1. Split off a held-out TEST set (20%), stratified. The remaining 80% is the
     development set used only for model selection.
  2. For each model, score every hyperparameter candidate with stratified
     5-fold cross-validation on the development set (the test set is never
     touched here). This is the field-standard protocol used by, e.g.,
     Al-Shamaa et al. (2026, "Gaia DR3 catalogue spectral-type classification
     with ensemble learning"): stratified k-fold CV with a held-out test set.
  3. Select the best candidate per model by mean CV macro-F1, refit it on the
     full development set, and report a single final evaluation on the TEST set
     using both macro-F1 and the Matthews correlation coefficient (MCC), which
     is well behaved under class imbalance.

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

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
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
# 20% held-out test; the other 80% is the development set used for selection.
TEST_SIZE = 0.20
# Model selection uses stratified k-fold CV on the development set.
CV_FOLDS = 5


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
    demonstrate cross-validated model selection, not exhaustive tuning.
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
    selection: dict[str, list[tuple[str, float, float]]],
    chosen: dict[str, str],
    out: Path,
) -> None:
    """Bar chart of cross-validated macro-F1 per candidate (mean +/- std)."""
    n = len(selection)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), squeeze=False)
    for ax, (name, scores) in zip(axes[0], selection.items()):
        cfgs = [c for c, _, _ in scores]
        means = [m for _, m, _ in scores]
        stds = [s for _, _, s in scores]
        colors = ["tab:green" if c == chosen[name] else "tab:gray" for c in cfgs]
        ax.bar(cfgs, means, yerr=stds, capsize=4, color=colors)
        ax.set_title(f"{name} - {CV_FOLDS}-fold CV macro-F1")
        ax.set_ylabel(f"CV macro-F1 (mean +/- std, k={CV_FOLDS})")
        ax.set_xlabel("hyperparameter candidate")
        ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.15)
        for i, (m, s) in enumerate(zip(means, stds)):
            ax.text(i, m + s, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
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

    # Stratified held-out test set; the rest is the development set.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(
        f"[val] split: dev={len(X_dev):,}  test={len(X_test):,}  "
        f"(total={len(X):,}); selection via {CV_FOLDS}-fold stratified CV on dev"
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # (config_name, mean_cv_f1, std_cv_f1) per candidate, per model.
    selection: dict[str, list[tuple[str, float, float]]] = {}
    chosen: dict[str, str] = {}
    # (config_name, cv_mean, cv_std, test_f1, test_mcc) per model.
    final: dict[str, tuple[str, float, float, float, float]] = {}

    for name, candidates in model_grid().items():
        print(f"\n[val] === {name}: {CV_FOLDS}-fold cross-validated selection ===")
        scores: list[tuple[str, float, float]] = []
        best = None  # (cfg_name, estimator, cv_mean, cv_std)
        for cfg_name, model in candidates:
            cv_scores = cross_val_score(
                model, X_dev, y_dev, cv=cv, scoring="f1_macro", n_jobs=-1
            )
            cv_mean = float(cv_scores.mean())
            cv_std = float(cv_scores.std())
            scores.append((cfg_name, cv_mean, cv_std))
            print(
                f"[val]   {cfg_name:<14} CV macro-F1 = {cv_mean:.3f} +/- {cv_std:.3f}"
            )
            if best is None or cv_mean > best[2]:
                best = (cfg_name, model, cv_mean, cv_std)

        selection[name] = scores
        best_cfg, best_model, best_cv_mean, best_cv_std = best
        chosen[name] = best_cfg
        print(
            f"[val]   -> selected {best_cfg} "
            f"(CV macro-F1 = {best_cv_mean:.3f} +/- {best_cv_std:.3f})"
        )

        # Refit the selected model on the full dev set, evaluate once on test.
        best_model.fit(X_dev, y_dev)
        test_pred = best_model.predict(X_test)
        test_f1 = f1_score(y_test, test_pred, average="macro", labels=present_labels)
        test_mcc = matthews_corrcoef(y_test, test_pred)
        final[name] = (best_cfg, best_cv_mean, best_cv_std, float(test_f1), float(test_mcc))

        print(f"[val]   TEST macro-F1 = {test_f1:.3f}   TEST MCC = {test_mcc:.3f}")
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

    print("\n[val] summary (CV-selected models):")
    print(
        f"  {'model':<14} {'selected':<14} {'CV macroF1':>16} "
        f"{'test macroF1':>13} {'test MCC':>10}"
    )
    for name, (cfg, cv_mean, cv_std, test_f1, test_mcc) in sorted(
        final.items(), key=lambda kv: -kv[1][3]
    ):
        cv_text = f"{cv_mean:.3f}+/-{cv_std:.3f}"
        print(
            f"  {name:<14} {cfg:<14} {cv_text:>16} "
            f"{test_f1:>13.3f} {test_mcc:>10.3f}"
        )


if __name__ == "__main__":
    main()