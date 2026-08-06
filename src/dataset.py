"""Lógica de captura de amostra (imagens + medidas + peso real) compartilhada
entre tools/collect_dataset.py (CLI) e web/app.py (painel), pra não ter duas
implementações que podem divergir."""
import csv
import time
from pathlib import Path

import cv2

from src.features import medir_vista, montar_vetor_features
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
]


def garantir_csv(csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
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
    peso_real: float,
) -> dict | None:
    """Segmenta, mede, salva as imagens e grava uma linha no CSV.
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
                peso_real,
            ]
        )

    return {
        "timestamp": ts,
        "arquivo_lateral": arq_lat.name,
        "arquivo_superior": arq_sup.name,
        **features,
        "peso_real_kg": peso_real,
    }


def ler_ultimas_amostras(csv_path: Path, limite: int = 20) -> list[dict]:
    if not csv_path.exists():
        return []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    return linhas[-limite:][::-1]  # mais recentes primeiro
