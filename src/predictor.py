"""Carrega o regressor treinado e prediz peso a partir do vetor de features."""
from pathlib import Path

import xgboost as xgb

from src.train import FEATURE_COLUMNS


class WeightPredictor:
    def __init__(self, model_path: str):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Modelo não encontrado em {model_path}. Rode 'python -m src.train' "
                "depois de coletar o dataset com tools/collect_dataset.py."
            )
        self.model = xgb.XGBRegressor()
        self.model.load_model(model_path)

    def predizer(self, features: dict) -> float:
        vetor = [[features[col] for col in FEATURE_COLUMNS]]
        return float(self.model.predict(vetor)[0])
