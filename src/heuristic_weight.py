"""Estimativa de peso por fórmula zootécnica (Schaeffer), usada como base
razoável enquanto não há dataset suficiente para treinar o regressor XGBoost
(ver src/train.py — precisa de pelo menos 5 amostras pra rodar, e ~100 pra
generalizar bem).

Fórmula de Schaeffer, validada na literatura para bovinos/ovinos/caprinos:
    PV (kg) = PT² (cm) * CC (cm) / 10838
onde PT = perímetro torácico (circunferência do tórax, logo atrás da
paleta) e CC = comprimento corporal (da paleta ao íscio).

O pipeline não mede PT diretamente — não há fita métrica, só a silhueta nas
duas câmeras — então ele é aproximado tratando a seção do tórax como uma
elipse cujos semieixos são a altura do animal na vista lateral e a largura
na vista superior, com o perímetro da elipse calculado pela aproximação de
Ramanujan. É uma aproximação grosseira (assume que a silhueta capturada é
majoritariamente o tronco, sem cabeça/pernas destacando muito a medida) —
não é substituto do regressor treinado com pesagens reais. Troque para o
XGBoost (WeightPredictor carrega automaticamente) assim que
models/modelo_peso_boi.json existir.
"""
import math


def _perimetro_elipse_cm(semi_eixo_a_cm: float, semi_eixo_b_cm: float) -> float:
    a, b = semi_eixo_a_cm, semi_eixo_b_cm
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def estimar_peso_schaeffer(features: dict) -> float:
    """Recebe o mesmo vetor de features usado pelo XGBoost (ver
    src/features.py: montar_vetor_features) e devolve o peso estimado em kg."""
    comprimento_corporal_cm = features["comp_lateral_cm"]
    altura_cm = features["alt_lateral_cm"]
    largura_cm = features["comp_superior_cm"]

    perimetro_toracico_cm = _perimetro_elipse_cm(altura_cm / 2, largura_cm / 2)
    return (perimetro_toracico_cm ** 2) * comprimento_corporal_cm / 10838
