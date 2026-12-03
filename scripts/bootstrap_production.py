"""Обучает первую модель на reference и сразу ставит её в Production."""
from src import config, registry
from src.train import train

if __name__ == "__main__":
    run_id = train(config.DATA_DIR / "batches" / "reference.csv")
    version = registry.register(run_id)
    registry.promote(version)
    print(f"{config.MODEL_NAME} v{version} -> Production")
