import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config

BINS = 10
# пустой бин дал бы log(0), поэтому доли снизу ограничены
EPS = 1e-4


def psi(ref, cur):
    if ref.dtype == object or ref.nunique() <= BINS:
        ref_share = ref.value_counts(normalize=True)
        cur_share = cur.value_counts(normalize=True)
        # значения, которых не было в reference, получают долю EPS и сильно поднимают PSI
        index = ref_share.index.union(cur_share.index)
        ref_share = ref_share.reindex(index, fill_value=0).to_numpy()
        cur_share = cur_share.reindex(index, fill_value=0).to_numpy()
    else:
        cuts = np.unique(np.quantile(ref, np.linspace(0, 1, BINS + 1)[1:-1]))
        edges = np.r_[-np.inf, cuts, np.inf]
        ref_share = np.histogram(ref, edges)[0] / len(ref)
        cur_share = np.histogram(cur, edges)[0] / len(cur)
    ref_share = np.clip(ref_share, EPS, None)
    cur_share = np.clip(cur_share, EPS, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def check_drift(reference_path, current_path, threshold=config.PSI_THRESHOLD):
    """Считает PSI и KS по признакам и сохраняет отчёт в logs/drift."""
    ref = pd.read_csv(reference_path)
    cur = pd.read_csv(current_path)
    features = [c for c in ref.columns if c != config.TARGET and c not in config.DRIFT_IGNORE]

    stats = {}
    for col in features:
        stats[col] = {"psi": round(psi(ref[col], cur[col]), 4)}
        if ref[col].dtype != object:
            ks = ks_2samp(ref[col], cur[col])
            stats[col]["ks_stat"] = round(float(ks.statistic), 4)
            stats[col]["ks_pvalue"] = float(ks.pvalue)

    worst = max(stats, key=lambda c: stats[c]["psi"])
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "reference": str(reference_path),
        "current": str(current_path),
        "n_reference": len(ref),
        "n_current": len(cur),
        "threshold": threshold,
        "max_psi": stats[worst]["psi"],
        "max_psi_feature": worst,
        "drift": stats[worst]["psi"] > threshold,
        "features": stats,
    }
    out_dir = config.LOGS_DIR / "drift"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"drift_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    report["report_path"] = str(path)
    return report


if __name__ == "__main__":
    report = check_drift(sys.argv[1], sys.argv[2])
    for col, row in sorted(report["features"].items(), key=lambda kv: -kv[1]["psi"]):
        print(f"{col:16} psi={row['psi']:<8} ks_p={row.get('ks_pvalue', '-')}")
    print(f"drift={report['drift']} max_psi={report['max_psi']} ({report['max_psi_feature']})")
