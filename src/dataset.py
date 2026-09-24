"""Lógica de captura de amostra (imagens + medidas + peso real) compartilhada
entre tools/collect_dataset.py (CLI) e web/app.py (painel), pra não ter duas
implementações que podem divergir."""
import csv
import time
from pathlib import Path

import cv2

from src.features import medir_vista, montar_vetor_features
from src.heuristic_weight import medidas_imagem
from src.segmentation import BoiSegmenter

CSV_COLUMNS = [
    "timestamp",
    "arquivo_lateral",
    "arquivo_superior",
    "comp_lateral_cm",
    "alt_lateral_cm",
    "area_lateral_cm2",
    "larg_superior_cm",
    "comp_superior_cm",
    "area_superior_cm2",
    "peso_real_kg",
    # Quem é o animal e de onde veio o peso: o treino separa treino/teste por
    # animal (senão o mesmo boi nos dois lados infla a precisão) e só aceita
    # peso de balança.
    "animal_id",
    "raca",
    "sexo",
    "origem_peso",
    # Calibração usada na medida: se a câmera for recalibrada depois, dá para
    # saber quais linhas foram medidas com o fator antigo.
    "cm_por_px_lateral",
    "cm_por_px_superior",
    # Medidas reais com fita métrica no tronco (gabarito das medidas da
    # imagem; ver src/train_morfometria.py). Vazias quando não medidas.
    "perimetro_toracico_fita_cm",
    "comprimento_fita_cm",
]

# Pesos fora disso são erro de digitação/leitura (bezerro recém-nascido ~25 kg,
# touro muito pesado ~1.300 kg).
PESO_MIN_KG = 20.0
PESO_MAX_KG = 1500.0

# De onde o peso pode vir para virar gabarito de treino. CAMERA nunca: o
# modelo aprenderia com as próprias estimativas.
ORIGENS_ACEITAS = {"BALANCA", "RFID", "PAINEL"}

# Faixas plausíveis de medida com fita (bezerro pequeno a touro grande).
PERIMETRO_MIN_CM, PERIMETRO_MAX_CM = 60.0, 300.0
COMPRIMENTO_MIN_CM, COMPRIMENTO_MAX_CM = 40.0, 250.0


def garantir_csv(csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            cabecalho = next(csv.reader(f), None)
        if cabecalho == CSV_COLUMNS:
            return
        # Formato antigo: guarda de lado em vez de misturar colunas.
        csv_path.rename(csv_path.with_name(f"{csv_path.stem}.antigo-{int(time.time())}.csv"))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(CSV_COLUMNS)


def capturar_amostra(
    frame_lat,
    frame_sup,
    segmenter: BoiSegmenter,
    calib_lat: dict,
    calib_sup: dict,
    imagens_dir: Path,
    csv_path: Path,
    peso_real: float | None,
    meta: dict | None = None,
) -> dict | None:
    """Segmenta, mede, salva as imagens e grava uma linha no CSV.
    peso_real: None quando só as medidas de fita foram tomadas (sem balança).
    meta: animal_id, raca, sexo, origem_peso, perimetro_toracico_fita_cm,
    comprimento_fita_cm (opcionais).
    Retorna um dict com os dados salvos, ou None se a captura falhou
    (segmentação/medição não conseguiu isolar o animal)."""
    mask_lat = segmenter.segment(frame_lat)
    mask_sup = segmenter.segment(frame_sup)
    if mask_lat is None or mask_sup is None:
        return None

    medidas_lat = medir_vista(mask_lat, calib_lat["cm_per_px_x"], calib_lat["cm_per_px_y"])
    medidas_sup = medir_vista(mask_sup, calib_sup["cm_per_px_x"], calib_sup["cm_per_px_y"])
    if medidas_lat is None or medidas_sup is None:
        return None

    features = montar_vetor_features(medidas_lat, medidas_sup)
    meta = {k: str(v or "") for k, v in (meta or {}).items()}

    ts = int(time.time() * 1000)  # ms: evita colisão de nome se duas capturas caírem no mesmo segundo
    arq_lat = imagens_dir / f"{ts}_lateral.jpg"
    arq_sup = imagens_dir / f"{ts}_superior.jpg"
    cv2.imwrite(str(arq_lat), frame_lat)
    cv2.imwrite(str(arq_sup), frame_sup)

    garantir_csv(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            [
                ts,
                arq_lat.name,
                arq_sup.name,
                features["comp_lateral_cm"],
                features["alt_lateral_cm"],
                features["area_lateral_cm2"],
                features["larg_superior_cm"],
                features["comp_superior_cm"],
                features["area_superior_cm2"],
                "" if peso_real is None else peso_real,
                meta.get("animal_id", ""),
                meta.get("raca", ""),
                meta.get("sexo", ""),
                meta.get("origem_peso", ""),
                _cm_por_px(calib_lat),
                _cm_por_px(calib_sup),
                meta.get("perimetro_toracico_fita_cm", ""),
                meta.get("comprimento_fita_cm", ""),
            ]
        )

    return {
        "timestamp": ts,
        "arquivo_lateral": arq_lat.name,
        "arquivo_superior": arq_sup.name,
        **features,
        "peso_real_kg": peso_real,
        **meta,
    }


def _cm_por_px(calib: dict) -> str:
    return f"{calib['cm_per_px_x']}x{calib['cm_per_px_y']}"


def ler_ultimas_amostras(csv_path: Path, limite: int = 20) -> list[dict]:
    if not csv_path.exists():
        return []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    linhas = linhas[-limite:][::-1]  # mais recentes primeiro
    for linha in linhas:
        # Perímetro que a imagem estima, para comparar na tela com o da fita.
        try:
            medidas = {k: float(linha[k]) for k in ("alt_lateral_cm", "comp_superior_cm", "comp_lateral_cm")}
            linha["perimetro_imagem_cm"] = round(medidas_imagem(medidas)[0], 1)
        except (KeyError, TypeError, ValueError):
            linha["perimetro_imagem_cm"] = ""
    return linhas
