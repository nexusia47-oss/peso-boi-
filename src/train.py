"""Treina o regressor XGBoost que converte medidas morfométricas em peso (kg).

Uso:
    python -m src.train

Lê o CSV gerado por tools/collect_dataset.py e salva o modelo treinado em
model.weight_regressor (ver config.yaml).
"""
import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402

FEATURE_COLUMNS = [
    "comp_lateral_cm",
    "alt_lateral_cm",
    "area_lateral_cm2",
    "larg_superior_cm",
    "comp_superior_cm",
    "area_superior_cm2",
]
TARGET_COLUMN = "peso_real_kg"


def main():
    config = load_config()
    csv_path = Path(config["dataset"]["csv_path"])
    model_path = Path(config["model"]["weight_regressor"])

    if not csv_path.exists():
        print(f"Dataset não encontrado em {csv_path}. Rode tools/collect_dataset.py antes.")
        return

    df = pd.read_csv(csv_path)

    if len(df) < 5:
        print(
            f"Apenas {len(df)} registro(s) no dataset — não dá para separar treino/teste ainda "
            "(mínimo de 5). Colete mais algumas capturas com tools/collect_dataset.py antes de treinar."
        )
        return

    if len(df) < 20:
        print(
            f"Apenas {len(df)} registros no dataset. Recomenda-se pelo menos ~100 bois "
            "diferentes para o modelo generalizar bem. Continuando mesmo assim."
        )

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    regressor = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )
    regressor.fit(X_train, y_train)

    preds = regressor.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print(f"Erro Médio Absoluto (MAE) no conjunto de teste: {mae:.2f} kg")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    regressor.save_model(str(model_path))
    print(f"Modelo salvo em {model_path}")


if __name__ == "__main__":
    main()
