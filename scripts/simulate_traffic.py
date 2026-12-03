import sys
from collections import Counter
from datetime import datetime

import pandas as pd
import requests

from src import config

PHASES = [0.3, 0.5]


def archive_logs():
    # Роутер дописывает в те же файлы, и analyze_ab смешал бы новый тест с предыдущим.
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    for name in ("predictions.csv", "feedback.csv"):
        path = config.LOGS_DIR / name
        if path.exists():
            (config.LOGS_DIR / "archive").mkdir(exist_ok=True)
            path.rename(config.LOGS_DIR / "archive" / f"{stamp}_{name}")


def main(path):
    archive_logs()
    # Строки перемешаны, чтобы обе фазы получили одинаковый состав клиентов. В исходном
    # порядке фаза 50/50 пришлась бы на 2010 год, где доля подписок выше, и сравнение
    # A и B по всему тесту смешалось бы с разницей между периодами.
    df = pd.read_csv(path).sample(frac=1, random_state=config.RANDOM_SEED)
    labels = df.pop(config.TARGET).tolist()
    records = df.to_dict("records")
    user_ids = [f"client_{i}" for i in df.index]

    session = requests.Session()
    phase_size = -(-len(records) // len(PHASES))
    for n, b_share in enumerate(PHASES):
        session.post(f"{config.ROUTER_URL}/config", json={"b_share": b_share}).raise_for_status()
        routed = Counter()
        part = slice(n * phase_size, (n + 1) * phase_size)
        for user_id, features, actual in zip(user_ids[part], records[part], labels[part]):
            resp = session.post(f"{config.ROUTER_URL}/predict", json={"user_id": user_id, "features": features})
            resp.raise_for_status()
            answer = resp.json()
            session.post(f"{config.ROUTER_URL}/feedback", json={"request_id": answer["request_id"], "actual": actual})
            routed[answer["variant"]] += 1
        print(f"b_share={b_share}: {dict(routed)}")


if __name__ == "__main__":
    main(sys.argv[1])
