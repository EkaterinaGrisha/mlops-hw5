"""Склеивает лог роутера с фидбеком, сравнивает A и B и пишет reports/ab_report.md."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from statsmodels.stats.proportion import proportion_confint

from src import config

ALPHA = 0.05
N_BOOT = 2000
IMG_DIR = config.REPORTS_DIR / "img"


def load_log():
    predictions = pd.read_csv(config.LOGS_DIR / "predictions.csv")
    feedback = pd.read_csv(config.LOGS_DIR / "feedback.csv")
    return predictions.merge(feedback[["request_id", "actual"]], on="request_id", how="left")


def profit(g):
    return g["prediction"] * (g["actual"] * config.REVENUE_PER_DEPOSIT - config.COST_PER_CALL)


def variant_metrics(g):
    y, pred = g["actual"], g["prediction"]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "model_version": int(g["model_version"].iloc[0]),
        "n": len(g),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, g["probability"]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "call_rate": (tp + fp) / len(g),
        "conversion_rate": tp / (tp + fp) if tp + fp else 0.0,
        "profit_per_1000": profit(g).mean() * 1000,
    }


def auc_diff_ci(a, b, rng):
    diffs = []
    for _ in range(N_BOOT):
        sa = a.sample(len(a), replace=True, random_state=rng)
        sb = b.sample(len(b), replace=True, random_state=rng)
        diffs.append(roc_auc_score(sb["actual"], sb["probability"]) - roc_auc_score(sa["actual"], sa["probability"]))
    return np.percentile(diffs, [2.5, 97.5])


def significance(a, b, ma, mb):
    def chi2(row_a, row_b):
        return stats.chi2_contingency([row_a, row_b])[1]

    correct_a, correct_b = (a["actual"] == a["prediction"]).sum(), (b["actual"] == b["prediction"]).sum()
    return {
        "accuracy": ("chi-square", chi2([correct_a, len(a) - correct_a], [correct_b, len(b) - correct_b])),
        "recall": ("chi-square", chi2([ma["tp"], ma["fn"]], [mb["tp"], mb["fn"]])),
        "conversion_rate": ("chi-square", chi2([ma["tp"], ma["fp"]], [mb["tp"], mb["fp"]])),
        "profit_per_1000": ("t-test Уэлча", stats.ttest_ind(profit(b), profit(a), equal_var=False).pvalue),
    }


def mde(correct_a, n_a, correct_b, n_b, power=0.8):
    """Минимальная разница долей, которую тест на этих объёмах находит с заданной мощностью."""
    p = (correct_a + correct_b) / (n_a + n_b)
    z = stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(power)
    return z * np.sqrt(p * (1 - p) * (1 / n_a + 1 / n_b))


def split_check(df):
    rows = []
    for b_share, g in df.groupby("b_share"):
        n_b = int((g["variant"] == "B").sum())
        low, high = proportion_confint(n_b, len(g), alpha=ALPHA, method="wilson")
        rows.append({
            "b_share": b_share, "requests": len(g), "to_B": n_b, "share_B": n_b / len(g),
            "ci_low": low, "ci_high": high, "p_binom": stats.binomtest(n_b, len(g), b_share).pvalue,
        })
    return pd.DataFrame(rows)


def plot(a, b, ma, mb):
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, g, m, name in ((axes[0], a, ma, "A"), (axes[1], b, mb, "B")):
        ConfusionMatrixDisplay.from_predictions(g["actual"], g["prediction"], ax=ax, colorbar=False)
        ax.set_title(f"{name}: v{m['model_version']}, n={m['n']}")
    fig.tight_layout()
    fig.savefig(IMG_DIR / "ab_confusion.png", dpi=120)

    fig, ax = plt.subplots(figsize=(5, 5))
    for g, m, name in ((a, ma, "A"), (b, mb, "B")):
        RocCurveDisplay.from_predictions(g["actual"], g["probability"], ax=ax, name=f"{name} (v{m['model_version']})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "ab_roc.png", dpi=120)
    plt.close("all")


def md_table(df, floatfmt="{:.4f}"):
    cells = [[floatfmt.format(v) if isinstance(v, float) else str(v) for v in row] for row in df.itertuples(index=False)]
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in cells])


def main(apply=False):
    df = load_log()
    missing = int(df["actual"].isna().sum())
    df = df.dropna(subset=["actual"])
    df["actual"] = df["actual"].astype(int)
    a, b = df[df["variant"] == "A"], df[df["variant"] == "B"]
    ma, mb = variant_metrics(a), variant_metrics(b)
    tests = significance(a, b, ma, mb)
    auc_ci = auc_diff_ci(a, b, np.random.RandomState(config.RANDOM_SEED))
    split = split_check(df)
    plot(a, b, ma, mb)

    profit_better = mb["profit_per_1000"] > ma["profit_per_1000"] and tests["profit_per_1000"][1] < ALPHA
    recall_worse = mb["recall"] < ma["recall"] and tests["recall"][1] < ALPHA
    promote = bool(profit_better and not recall_worse)

    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc", "call_rate", "conversion_rate", "profit_per_1000"]
    compare = pd.DataFrame({
        "metric": metric_names,
        "A": [float(ma[k]) for k in metric_names],
        "B": [float(mb[k]) for k in metric_names],
    })
    compare["B - A"] = compare["B"] - compare["A"]
    compare["test"] = [tests.get(k, ("",))[0] for k in metric_names]
    compare["p_value"] = [f"{tests[k][1]:.3g}" if k in tests else "" for k in metric_names]
    compare.loc[compare["metric"] == "roc_auc", "test"] = f"bootstrap 95% CI [{auc_ci[0]:+.4f}, {auc_ci[1]:+.4f}]"
    mde_accuracy = mde(ma["tp"] + ma["tn"], ma["n"], mb["tp"] + mb["tn"], mb["n"])
    mde_recall = mde(ma["tp"], ma["tp"] + ma["fn"], mb["tp"], mb["tp"] + mb["fn"])

    confusion = pd.DataFrame([{"variant": n, **{k: m[k] for k in ("model_version", "n", "tn", "fp", "fn", "tp")}}
                              for n, m in (("A", ma), ("B", mb))])
    decision = (f"B (v{mb['model_version']}) переводится в Production" if promote
                else f"B (v{mb['model_version']}) в Production не переводится, остаётся A (v{ma['model_version']})")

    report = f"""# Результаты A/B теста

Запросов в логе: {len(df) + missing}, с фидбеком: {len(df)}, без фидбека: {missing}.
Порог классификации {config.THRESHOLD:.2f} = COST_PER_CALL / REVENUE_PER_DEPOSIT = {config.COST_PER_CALL:g} / {config.REVENUE_PER_DEPOSIT:g}.

## Деление трафика

{md_table(split)}

## Матрицы ошибок

{md_table(confusion)}

![confusion](img/ab_confusion.png)
![roc](img/ab_roc.png)

## Метрики

{md_table(compare)}

Прибыль на 1000 запросов считается как TP * {config.REVENUE_PER_DEPOSIT:g} - (TP + FP) * {config.COST_PER_CALL:g}, делённое на число запросов варианта.
User engagement не считается: в данных одна строка на звонок, сессий и повторных обращений клиента нет.

При этих объёмах групп тест с alpha = {ALPHA} и мощностью 0.8 находит разницу accuracy от {mde_accuracy * 100:.1f} п.п.
и разницу recall от {mde_recall * 100:.1f} п.п.

## Решение

Правило: B идёт в Production, если прибыль на запрос у B выше при p < {ALPHA} и recall B не ниже A значимо.
Прибыль выше значимо: {profit_better}. Recall значимо ниже: {recall_worse}.

{decision}.
"""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "ab_report.md").write_text(report)
    (config.REPORTS_DIR / "ab_metrics.json").write_text(json.dumps(
        {"A": ma, "B": mb, "p_values": {k: v[1] for k, v in tests.items()},
         "auc_diff_ci": list(auc_ci), "mde": {"accuracy": mde_accuracy, "recall": mde_recall},
         "promote": promote}, indent=2, default=float))
    print(report)

    if apply:
        from src import registry

        (registry.promote if promote else registry.reject)(str(mb["model_version"]))


if __name__ == "__main__":
    main(apply="--apply" in sys.argv)
