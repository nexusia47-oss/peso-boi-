"""Treina o regressor XGBoost que converte medidas morfométricas em peso (kg).

Uso:
    python -m src.train

Lê o CSV gerado pela coleta (tools/collect_dataset.py, painel web ou app
DatumAgro na pesagem no tronco) e salva o modelo em model.weight_regressor
(ver config.yaml).

O erro é medido em animais que o modelo nunca viu: as pesagens de um mesmo
boi ficam todas no treino ou todas no teste. Misturar infla a precisão,
porque o modelo "reconhece" o boi em vez de aprender a pesar. O resultado é
comparado com a fórmula de Schaeffer nos mesmos animais: o modelo só é salvo
se errar menos que ela.
"""
import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.dataset import ORIGENS_ACEITAS, PESO_MAX_KG, PESO_MIN_KG  # noqa: E402
from src.heuristic_weight import carregar_correcao, estimar_peso_schaeffer  # noqa: E402

FEATURE_COLUMNS = [
    "comp_lateral_cm",
    "alt_lateral_cm",
    "area_lateral_cm2",
    "larg_superior_cm",
    "comp_superior_cm",
    "area_superior_cm2",
]
TARGET_COLUMN = "peso_real_kg"

MIN_ANIMAIS = 5
ANIMAIS_RECOMENDADOS = 100


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Só linhas que servem de gabarito: peso de balança, dentro da faixa,
    medidas presentes. Cada linha ganha um 'grupo' (o animal)."""
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).copy()
    df = df[df[TARGET_COLUMN].between(PESO_MIN_KG, PESO_MAX_KG)]
    if "origem_peso" in df.columns:
        origem = df["origem_peso"].fillna("").astype(str).str.upper()
        df = df[origem.isin(ORIGENS_ACEITAS)]
    # Sem brinco (captura pelo painel), cada linha conta como um animal.
    animal = df["animal_id"].fillna("").astype(str) if "animal_id" in df.columns else pd.Series("", index=df.index)
    df["grupo"] = animal.where(animal != "", "linha-" + df.index.astype(str))
    return df


def avaliar(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42, correcao: dict | None = None):
    """Treina em parte dos animais e mede nos outros. Devolve
    (modelo, mae_modelo, mae_schaeffer, n_animais_teste)."""
    split = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx_treino, idx_teste = next(split.split(df, groups=df["grupo"]))
    treino, teste = df.iloc[idx_treino], df.iloc[idx_teste]

    modelo = _novo_modelo().fit(treino[FEATURE_COLUMNS], treino[TARGET_COLUMN])
    mae_modelo = mean_absolute_error(teste[TARGET_COLUMN], modelo.predict(teste[FEATURE_COLUMNS]))
    # Compara com a fórmula como ela roda hoje (com a correção de fita, se houver).
    schaeffer = [estimar_peso_schaeffer(r, correcao) for r in teste[FEATURE_COLUMNS].to_dict("records")]
    mae_schaeffer = mean_absolute_error(teste[TARGET_COLUMN], schaeffer)
    return modelo, mae_modelo, mae_schaeffer, teste["grupo"].nunique()


def _novo_modelo():
    return xgb.XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )


def main():
    config = load_config()
    csv_path = Path(config["dataset"]["csv_path"])
    model_path = Path(config["model"]["weight_regressor"])

    if not csv_path.exists():
        print(f"Dataset não encontrado em {csv_path}. Colete amostras antes.")
        return

    df = preparar(pd.read_csv(csv_path))
    n_animais = df["grupo"].nunique()
    print(f"{len(df)} amostra(s) válidas de {n_animais} animal(is).")

    if n_animais < MIN_ANIMAIS:
        print(f"Mínimo de {MIN_ANIMAIS} animais diferentes para medir o erro. Continue coletando.")
        return
    if n_animais < ANIMAIS_RECOMENDADOS:
        print(f"Recomenda-se ~{ANIMAIS_RECOMENDADOS} animais para o modelo generalizar. Continuando mesmo assim.")

    correcao = carregar_correcao(config["model"].get("correcao_medidas"))
    _, mae_modelo, mae_schaeffer, n_teste = avaliar(df, correcao=correcao)
    print(f"Erro médio em {n_teste} animal(is) fora do treino:")
    print(f"  modelo treinado:     {mae_modelo:.1f} kg")
    print(f"  fórmula Schaeffer:   {mae_schaeffer:.1f} kg")

    if mae_modelo >= mae_schaeffer:
        print("O modelo não superou a fórmula; nada foi salvo. Colete mais animais e treine de novo.")
        return

    # Aprovado: treina de novo com todos os animais para aproveitar os dados.
    modelo = _novo_modelo().fit(df[FEATURE_COLUMNS], df[TARGET_COLUMN])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    modelo.save_model(str(model_path))
    print(f"Modelo salvo em {model_path}. Reinicie o servidor para passar a usá-lo.")


if __name__ == "__main__":
    main()
