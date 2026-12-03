import pandas as pd

from src.config import DATA_DIR, RANDOM_SEED, TARGET

# Файл UCI отсортирован по дате звонка, режем по номеру строки.
# До 24 000 идут май-октябрь 2008 (euribor3m около 4.9), дальше до 36 000
# октябрь 2008 - май 2009 (euribor3m падает до 1.3), остаток до ноября 2010.
REFERENCE_END = 24_000
DRIFT_END = 36_000
NO_DRIFT_SHARE = 0.2


def main():
    df = pd.read_csv(DATA_DIR / "raw" / "bank-additional-full.csv", sep=";")
    # duration известна только после звонка, UCI советует не использовать её в реальной модели
    df = df.drop(columns="duration")
    df.columns = [c.replace(".", "_") for c in df.columns]
    df[TARGET] = (df[TARGET] == "yes").astype(int)

    reference = df.iloc[:REFERENCE_END]
    no_drift = reference.sample(frac=NO_DRIFT_SHARE, random_state=RANDOM_SEED)
    batches = {
        "reference": reference.drop(no_drift.index),
        "batch_no_drift": no_drift,
        "batch_drift": df.iloc[REFERENCE_END:DRIFT_END],
        "ab_period": df.iloc[DRIFT_END:],
    }

    out_dir = DATA_DIR / "batches"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in batches.items():
        part.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} rows, positive share {part[TARGET].mean():.3f}")
    (DATA_DIR / "incoming").mkdir(exist_ok=True)


if __name__ == "__main__":
    main()
