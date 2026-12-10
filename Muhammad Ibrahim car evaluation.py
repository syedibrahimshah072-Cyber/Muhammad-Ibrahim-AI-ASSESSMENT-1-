import argparse
import itertools
import json
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # save figures to files, no pop-up windows
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, train_test_split

COLS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
CLASSES = ["unacc", "acc", "good", "vgood"]
SEED = 42
# In the supplied CSV the original value "more" (persons) is coded as 5, so "4 or more" = {4, 5, more}.
FOUR_PLUS = {"4", "5", "more"}

# System A: expert (forward-chaining) production system

class ExpertSystem:
    """Production rules: IF conditions THEN class. All matching rules are
    placed in the conflict set; the rule with the highest priority fires
    (priority = hand-assigned salience)."""

    def __init__(self):
        cheap = {"low", "med"}
        # (name, condition(dict)->bool, conclusion, salience)
        self.rules = [
            ("R1 unsafe",        lambda c: c["safety"] == "low", "unacc", 100),
            ("R2 two-seater",    lambda c: c["persons"] == "2", "unacc", 100),
            ("R3 very costly",   lambda c: (c["buying"] == "vhigh" and c["maint"] in {"vhigh", "high"})
                                           or (c["buying"] == "high" and c["maint"] == "vhigh"),
                                 "unacc", 90),
            ("R4 ideal family",  lambda c: c["safety"] == "high" and c["persons"] in FOUR_PLUS
                                           and c["buying"] in cheap and c["maint"] in cheap
                                           and c["lug_boot"] != "small",
                                 "vgood", 60),
            ("R5 good value",    lambda c: c["safety"] in {"med", "high"} and c["persons"] in FOUR_PLUS
                                           and c["buying"] in cheap and c["maint"] in cheap,
                                 "good", 50),
            ("R6 default acc",   lambda c: True, "acc", 0),
        ]
        self.fired = Counter()

    def predict_one(self, case):
        conflict_set = [(s, n, concl) for n, cond, concl, s in self.rules if cond(case)]
        s, name, concl = max(conflict_set, key=lambda t: t[0])
        self.fired[name] += 1
        return concl

    def predict(self, X):
        return [self.predict_one(row) for row in X.to_dict("records")]

    def n_rules(self):
        return len(self.rules)

    def avg_len(self):
        # Mean number of tests in rules R1-R5 (R6 is the default): (1+1+2+5+4)/5.
        # Update this value if you edit the rules above.
        return 2.6


# System B: sequential covering (decision-list induction)

class SequentialCovering:
    """Learns an ordered decision list. Classes are processed from rarest to
    most common; the most common class becomes the default rule. Each rule is
    grown greedily (general-to-specific) by adding the attribute=value test
    that maximises the Laplace estimate (p+1)/(p+n+k)."""

    def __init__(self, min_cover=3, min_laplace=0.6, max_len=4):
        self.min_cover, self.min_laplace, self.max_len = min_cover, min_laplace, max_len
        self.rules, self.default = [], None

    @staticmethod
    def _match(df, conds):
        mask = np.ones(len(df), dtype=bool)
        for a, v in conds:
            mask &= (df[a].values == v)
        return mask

    def _grow(self, X, y, target, k):
        conds, mask = [], np.ones(len(X), dtype=bool)
        best_score = 0.0
        while len(conds) < self.max_len:
            best = None
            for a in X.columns:
                if a in {c[0] for c in conds}:
                    continue
                for v in X[a].unique():
                    m = mask & (X[a].values == v)
                    p = int(np.sum(m & (y.values == target)))
                    if p == 0:
                        continue
                    n = int(np.sum(m)) - p
                    score = (p + 1) / (p + n + k)
                    key = (score, p)          # tie-break on higher coverage
                    if best is None or key > best[0]:
                        best = (key, (a, v), m)
            if best is None or (best[0][0] <= best_score and len(conds) > 0):
                break
            best_score = best[0][0]
            conds.append(best[1])
            mask = best[2]
            if np.sum(mask & (y.values != target)) == 0:   # pure rule
                break
        return conds, best_score

    def fit(self, X, y):
        X, y = X.reset_index(drop=True), y.reset_index(drop=True)
        counts = y.value_counts()
        order = [c for c in counts.sort_values().index]      # rarest first
        self.default = order[-1]
        k = len(order)
        self.rules = []
        for target in order[:-1]:
            remaining = np.ones(len(X), dtype=bool)
            while True:
                Xr, yr = X[remaining], y[remaining]
                if (yr == target).sum() < self.min_cover:
                    break
                conds, _ = self._grow(Xr, yr, target, k)
                if not conds:
                    break
                m = self._match(Xr, conds)
                p = int(np.sum(m & (yr.values == target)))
                n = int(np.sum(m)) - p
                laplace = (p + 1) / (p + n + k)
                if p < self.min_cover or laplace < self.min_laplace:
                    break
                self.rules.append((conds, target, p, n))
                covered = self._match(X, conds)
                remaining &= ~covered
        return self

    def predict(self, X):
        out = []
        for row in X.to_dict("records"):
            for conds, concl, _, _ in self.rules:
                if all(row[a] == v for a, v in conds):
                    out.append(concl)
                    break
            else:
                out.append(self.default)
        return out

    def n_rules(self):
        return len(self.rules) + 1

    def avg_len(self):
        return float(np.mean([len(r[0]) for r in self.rules])) if self.rules else 0.0

    def describe(self):
        lines = []
        for conds, concl, p, n in self.rules:
            lines.append("IF " + " AND ".join(f"{a}={v}" for a, v in conds)
                         + f" THEN {concl}   [pos={p}, neg={n}]")
        lines.append(f"DEFAULT {self.default}")
        return "\n".join(lines)


# Baselines
class MajorityClass:
    def fit(self, X, y):
        self.c = y.value_counts().idxmax(); return self
    def predict(self, X):
        return [self.c] * len(X)
    def n_rules(self): return 1
    def avg_len(self): return 0.0


class OneR:
    """Holte (1993): pick the single attribute whose value->majority-class map
    has the lowest training error."""
    def fit(self, X, y):
        best = None
        for a in X.columns:
            table = y.groupby(X[a]).agg(lambda s: s.value_counts().idxmax())
            acc = np.mean(X[a].map(table).values == y.values)
            if best is None or acc > best[0]:
                best = (acc, a, table.to_dict())
        _, self.attr, self.table = best
        self.fallback = y.value_counts().idxmax()
        return self
    def predict(self, X):
        return [self.table.get(v, self.fallback) for v in X[self.attr]]
    def n_rules(self): return len(self.table)
    def avg_len(self): return 1.0


# Evaluation

def metrics(y_true, y_pred):
    rec = {}
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    for i, c in enumerate(CLASSES):
        rec[f"recall_{c}"] = cm[i, i] / cm[i].sum() if cm[i].sum() else np.nan
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0),
        **rec,
    }


def make_models():
    return {
        "Majority": MajorityClass,
        "OneR": OneR,
        "Expert system (A)": ExpertSystem,
        "Sequential covering (B)": SequentialCovering,
    }


def cross_validate(df, n_splits=10, repeats=3):
    X, y = df.drop(columns="class"), df["class"]
    rows = []
    for r in range(repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED + r)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            for name, cls in make_models().items():
                m = cls() if name == "Expert system (A)" else cls().fit(X.iloc[tr], y.iloc[tr])
                pred = m.predict(X.iloc[te])
                rows.append({"model": name, "repeat": r, "fold": fold,
                             **metrics(y.iloc[te], pred),
                             "n_rules": m.n_rules(), "avg_len": m.avg_len()})
    return pd.DataFrame(rows)


def learning_curve(df, fractions=(0.02, 0.05, 0.1, 0.2, 0.4, 0.7), repeats=10):
    """Data efficiency: train on a small stratified fraction, test on a fixed
    30% hold-out. The expert system is unaffected by training size."""
    X, y = df.drop(columns="class"), df["class"]
    rows = []
    for r in range(repeats):
        Xtr_full, Xte, ytr_full, yte = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=SEED + r)
        for f in fractions:
            frac = f / 0.7
            if frac < 0.999:
                Xtr, _, ytr, _ = train_test_split(
                    Xtr_full, ytr_full, train_size=frac, stratify=ytr_full, random_state=SEED + r)
            else:
                Xtr, ytr = Xtr_full, ytr_full
            for name, cls in make_models().items():
                m = cls() if name == "Expert system (A)" else cls().fit(Xtr, ytr)
                rows.append({"model": name, "train_fraction": f, "repeat": r,
                             **metrics(yte, m.predict(Xte))})
    return pd.DataFrame(rows)


def load_data(path):
    """Reads the CSV whether or not it has a header row, and tidies the text."""
    df = pd.read_csv(path, header=None)
    if df.shape[1] != 7:
        raise SystemExit(f"Expected 7 columns, found {df.shape[1]}. Check the file.")
    df.columns = COLS
    df = df.apply(lambda s: s.astype(str).str.strip().str.lower())
    if df.iloc[0]["class"] not in CLASSES:          # first row is a header -> drop it
        df = df.iloc[1:].reset_index(drop=True)
    bad = set(df["class"]) - set(CLASSES)
    if bad:
        raise SystemExit(f"Unexpected class labels in file: {bad}")
    return df



# Figures (identical to the figures in the paper)

plt.rcParams.update({"font.family": "serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
MODELS = ["Majority", "OneR", "Expert system (A)", "Sequential covering (B)"]
SHORT = {"Majority": "Majority", "OneR": "OneR", "Expert system (A)": "A: Expert",
         "Sequential covering (B)": "B: Induced"}
COL = {"Majority": "#9e9e9e", "OneR": "#c9a227", "Expert system (A)": "#1f5aa6",
       "Sequential covering (B)": "#c2410c"}


def fig1_class_distribution(df):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    counts = df["class"].value_counts().reindex(CLASSES)
    bars = ax.bar(CLASSES, counts.values, color="#1f5aa6")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 15, f"{v}\n({v / len(df):.1%})",
                ha="center", fontsize=7.5)
    ax.set_ylabel("Number of cars"); ax.set_ylim(0, counts.max() * 1.25)
    fig.tight_layout(); fig.savefig("fig1_class_distribution.png", dpi=300); plt.close(fig)


def fig2_performance(cv):
    g = cv.groupby("model")
    mean, sd = g[["accuracy", "macro_f1"]].mean(), g[["accuracy", "macro_f1"]].std()
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    w = 0.38; xs = np.arange(len(MODELS))
    ax.bar(xs - w / 2, mean.loc[MODELS, "accuracy"], w, yerr=sd.loc[MODELS, "accuracy"],
           label="Accuracy", color="#1f5aa6", capsize=2)
    ax.bar(xs + w / 2, mean.loc[MODELS, "macro_f1"], w, yerr=sd.loc[MODELS, "macro_f1"],
           label="Macro-F1", color="#c2410c", capsize=2)
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[m] for m in MODELS], rotation=20, ha="right")
    ax.set_ylim(0, 1); ax.set_ylabel("Score (10-fold CV x 3)"); ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig("fig2_performance.png", dpi=300); plt.close(fig)


def fig3_recall_per_class(cv):
    rec = cv.groupby("model")[[f"recall_{c}" for c in CLASSES]].mean().loc[MODELS]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    w = 0.2
    for i, m in enumerate(MODELS):
        ax.bar(np.arange(4) + (i - 1.5) * w, rec.loc[m].values, w, label=SHORT[m], color=COL[m])
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall"); ax.legend(frameon=False, fontsize=6.5, ncol=2)
    fig.tight_layout(); fig.savefig("fig3_recall_per_class.png", dpi=300); plt.close(fig)


def fig4_confusion_matrices(df):
    """Pooled out-of-fold predictions from one 10-fold CV run (seed 42)."""
    X, y = df.drop(columns="class"), df["class"]
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    names = ["Expert system (A)", "Sequential covering (B)"]
    preds = {n: pd.Series(index=df.index, dtype=object) for n in names}
    for tr, te in skf.split(X, y):
        for name in names:
            cls = make_models()[name]
            m = cls() if name == "Expert system (A)" else cls().fit(X.iloc[tr], y.iloc[tr])
            preds[name].iloc[te] = m.predict(X.iloc[te])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for ax, name in zip(axes, names):
        cm = confusion_matrix(y, preds[name], labels=CLASSES)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(CLASSES); ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(SHORT[name], fontsize=9)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig("fig4_confusion_matrices.png", dpi=300); plt.close(fig)
    print("\nPER-CLASS PRECISION / RECALL / F1 (pooled out-of-fold predictions, 10-fold CV)")
    for name in names:
        p, r, f, _ = precision_recall_fscore_support(y, preds[name], labels=CLASSES, zero_division=0)
        print(name)
        for i, c in enumerate(CLASSES):
            print(f"   {c:6s} precision={p[i]:.3f} recall={r[i]:.3f} f1={f[i]:.3f}")
        print("   confusion matrix (rows=actual):",
              confusion_matrix(y, preds[name], labels=CLASSES).tolist())


def fig5_learning_curve(lc):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, metric, title in zip(axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro-F1"]):
        for m in MODELS:
            s = lc[lc.model == m].groupby("train_fraction")[metric].mean()
            ax.plot(s.index * 100, s.values, marker="o", ms=3, label=SHORT[m], color=COL[m])
        ax.set_xlabel("Training data (% of dataset)"); ax.set_ylabel(title); ax.set_ylim(0, 1)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig("fig5_learning_curve.png", dpi=300); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="car evaluation_with.csv")
    args = ap.parse_args()
    df = load_data(args.data)
    print("Rows:", len(df), "| class distribution:\n", df["class"].value_counts(), "\n")

    # Table 3 / Table 4: cross-validation
    cv = cross_validate(df)
    cols = ["accuracy", "macro_f1", "recall_unacc", "recall_acc",
            "recall_good", "recall_vgood", "n_rules", "avg_len"]
    print("CROSS-VALIDATION MEANS (10-fold x 3 repeats)")
    print(cv.groupby("model")[cols].mean().round(3).to_string())
    print("\nCROSS-VALIDATION STD DEV")
    print(cv.groupby("model")[["accuracy", "macro_f1"]].std().round(3).to_string())

    # Figure 5: learning curve
    lc = learning_curve(df)
    lc_summary = lc.groupby(["model", "train_fraction"])[["accuracy", "macro_f1"]].mean().round(4)
    print("\nLEARNING CURVE (mean over 10 repeats)\n", lc_summary.to_string())

    # Table 6: induced rules (fit on all data, for inspection only)
    sc = SequentialCovering().fit(df.drop(columns="class"), df["class"])
    print("\nINDUCED DECISION LIST (fit on all data, for inspection only):\n", sc.describe())

    # Table 5: expert rule firing counts
    es = ExpertSystem()
    es.predict(df.drop(columns="class"))
    print("\nEXPERT RULE FIRING COUNTS:", dict(es.fired))

    # All figures used in the paper
    fig1_class_distribution(df)
    fig2_performance(cv)
    fig3_recall_per_class(cv)
    fig4_confusion_matrices(df)
    fig5_learning_curve(lc)
    print("\nSaved: fig1_class_distribution.png, fig2_performance.png, fig3_recall_per_class.png, "
          "fig4_confusion_matrices.png, fig5_learning_curve.png")


if __name__ == "__main__":
    main() 