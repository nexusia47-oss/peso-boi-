"""Treina a correção das medidas da imagem com medidas reais de fita métrica.

Uso:
    python -m src.train_morfometria

Serve para a fase sem balança: no tronco, mede-se com fita o perímetro
torácico e o comprimento corporal (paleta ao ísquio) e o painel grava junto
com as fotos. A silhueta só dá altura e largura; o perímetro é aproximado por
uma elipse, e essa é a maior fonte de erro da fórmula de Schaeffer. Aqui se
aprende uma reta  medida_real = a * medida_imagem + b  para cada medida.

Uma reta, e não um modelo mais flexível: com poucas dezenas de bois, algo
maior decora os animais em vez de corrigir a câmera. O erro é medido em bois
fora do ajuste (validação cruzada por animal) e comparado com a medida sem
correção; a correção só é salva se errar menos.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.heuristic_weight import medidas_imagem  # noqa: E402
from src.train import FEATURE_COLUMNS  # noqa: E402

MIN_ANIMAIS = 5
ANIMAIS_RECOMENDADOS = 30

# medida -> coluna com o valor real da fita
MEDIDAS = {
    "perimetro": "perimetro_toracico_fita_cm",
    "comprimento": "comprimento_fita_cm",
}


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta as medidas estimadas pela imagem e o grupo (animal)."""
    df = df.dropna(subset=FEATURE_COLUMNS).copy()
    estimadas = [medidas_imagem(r) for r in df[FEATURE_COLUMNS].to_dict("records")]
    df["perimetro_imagem_cm"] = [p for p, _ in estimadas]
    df["comprimento_imagem_cm"] = [c for _, c in estimadas]
    animal = df["animal_id"].fillna("").astype(str) if "animal_id" in df.columns else pd.Series("", index=df.index)
    df["grupo"] = animal.where(animal != "", "linha-" + df.index.astype(str))
    return df


def ajustar_reta(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    a, b = np.polyfit(x, y, 1)
    return float(a), float(b)


def avaliar(df: pd.DataFrame, medida: str) -> dict | None:
    """Validação cruzada por animal. None se não há bois suficientes com essa
    medida de fita."""
    coluna_fita = MEDIDAS[medida]
    if coluna_fita not in df.columns:
        return None
    dados = df.dropna(subset=[coluna_fita])
    n_animais = dados["grupo"].nunique()
    if n_animais < MIN_ANIMAIS:
        return None

    x = dados[f"{medida}_imagem_cm"].to_numpy(float)
    y = dados[coluna_fita].to_numpy(float)
    erros_corrigido, erros_imagem = [], []
    for treino, teste in GroupKFold(n_splits=min(5, n_animais)).split(x, y, dados["grupo"]):
        a, b = ajustar_reta(x[treino], y[treino])
        erros_corrigido.extend(np.abs(a * x[teste] + b - y[teste]))
        erros_imagem.extend(np.abs(x[teste] - y[teste]))

    a, b = ajustar_reta(x, y)
    return {
        "a": a,
        "b": b,
        "n_animais": int(n_animais),
        "erro_medio_cm": float(np.mean(erros_corrigido)),
        "erro_sem_correcao_cm": float(np.mean(erros_imagem)),
    }


def main():
    config = load_config()
    csv_path = Path(config["dataset"]["csv_path"])
    destino = Path(config["model"]["correcao_medidas"])

    if not csv_path.exists():
        print(f"Dataset não encontrado em {csv_path}. Colete amostras com fita antes.")
        return

    df = preparar(pd.read_csv(csv_path))
    correcao = {}
    for medida in MEDIDAS:
        r = avaliar(df, medida)
        if r is None:
            print(f"{medida}: menos de {MIN_ANIMAIS} animais medidos com fita. Continue coletando.")
            continue
        aviso = "" if r["n_animais"] >= ANIMAIS_RECOMENDADOS else f" (recomenda-se ~{ANIMAIS_RECOMENDADOS})"
        print(f"{medida}: {r['n_animais']} animais{aviso}")
        print(f"  erro sem correção:  {r['erro_sem_correcao_cm']:.1f} cm")
        print(f"  erro com correção:  {r['erro_medio_cm']:.1f} cm")
        if r["erro_medio_cm"] < r["erro_sem_correcao_cm"]:
            correcao[medida] = r
        else:
            print("  a correção não melhorou; esta medida fica sem correção.")

    if not correcao:
        print("Nada salvo.")
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(correcao, indent=2), encoding="utf-8")
    print(f"Correção salva em {destino}. Reinicie o servidor para passar a usá-la.")


if __name__ == "__main__":
    main()
