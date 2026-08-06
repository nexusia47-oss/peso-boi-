"""Extração de medidas morfométricas (em cm) a partir da máscara binária do boi."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ViewMeasurements:
    largura_cm: float
    altura_cm: float
    area_cm2: float
    centroide_px: tuple[float, float]


def medir_vista(mask: np.ndarray, cm_per_px_x: float, cm_per_px_y: float) -> ViewMeasurements | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    maior = max(contours, key=cv2.contourArea)
    area_px = cv2.contourArea(maior)

    momentos = cv2.moments(maior)
    if momentos["m00"] == 0:
        return None
    cx = momentos["m10"] / momentos["m00"]
    cy = momentos["m01"] / momentos["m00"]

    # Retângulo rotacionado (não o bounding box reto): se o animal estiver
    # levemente de través em relação à câmera, boundingRect superestimaria
    # largura/altura por incluir a diagonal inteira.
    (_, _), (lado_a_px, lado_b_px), _ = cv2.minAreaRect(maior)
    maior_lado_px, menor_lado_px = max(lado_a_px, lado_b_px), min(lado_a_px, lado_b_px)
    # A rotação mistura os eixos x/y da imagem, então não dá pra aplicar
    # cm_per_px_x e cm_per_px_y separadamente com precisão: usa a média.
    cm_por_px = (cm_per_px_x + cm_per_px_y) / 2.0

    return ViewMeasurements(
        largura_cm=maior_lado_px * cm_por_px,
        altura_cm=menor_lado_px * cm_por_px,
        area_cm2=area_px * cm_per_px_x * cm_per_px_y,
        centroide_px=(cx, cy),
    )


def montar_vetor_features(lateral: ViewMeasurements, superior: ViewMeasurements) -> dict:
    """Combina as duas vistas no mesmo formato de colunas usado no treino
    (ver src/train.py e tools/collect_dataset.py)."""
    return {
        "comp_lateral_cm": lateral.largura_cm,
        "alt_lateral_cm": lateral.altura_cm,
        "area_lateral_cm2": lateral.area_cm2,
        "larg_superior_cm": superior.largura_cm,
        "comp_superior_cm": superior.altura_cm,
        "area_superior_cm2": superior.area_cm2,
    }
