"""Carrega o regressor treinado e prediz peso a partir do vetor de features.

Enquanto não houver dataset suficiente para treinar o XGBoost (ver
src/train.py), cai para a fórmula de Schaeffer (src/heuristic_weight.py) —
menos precisa, mas dá um peso utilizável em campo desde já em vez de travar
o pipeline inteiro."""
from pathlib import Path

import xgboost as xgb

from src.heuristic_weight import carregar_correcao, estimar_peso_schaeffer
from src.train import FEATURE_COLUMNS


class WeightPredictor:
    def __init__(self, model_path: str, correcao_path: str | None = None):
        self.model = None
        # Correção das medidas treinada com fita métrica (src/train_morfometria.py).
        self.correcao = carregar_correcao(correcao_path)
        if Path(model_path).exists():
            self.model = xgb.XGBRegressor()
            self.model.load_model(model_path)
        else:
            print(
                f"[predictor] Modelo treinado não encontrado em {model_path} — "
                "usando fórmula de Schaeffer (aproximada) até haver dataset "
                "suficiente. Rode 'python -m src.train' depois de coletar "
                "amostras com tools/collect_dataset.py."
            )

    @property
    def metodo(self) -> str:
        if self.model is not None:
            return "modelo_treinado"
        if self.correcao:
            return "formula_schaeffer_medidas_calibradas"
        return "formula_schaeffer_aproximada"

    def predizer(self, features: dict) -> float:
        if self.model is not None:
            vetor = [[features[col] for col in FEATURE_COLUMNS]]
            return float(self.model.predict(vetor)[0])
        return estimar_peso_schaeffer(features, self.correcao)
