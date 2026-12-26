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
import json
import math
from pathlib import Path


def _perimetro_elipse_cm(semi_eixo_a_cm: float, semi_eixo_b_cm: float) -> float:
    a, b = semi_eixo_a_cm, semi_eixo_b_cm
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def medidas_imagem(features: dict) -> tuple[float, float]:
    """(perímetro torácico, comprimento corporal) em cm, estimados só pela
    silhueta, sem correção."""
    perimetro = _perimetro_elipse_cm(features["alt_lateral_cm"] / 2, features["comp_superior_cm"] / 2)
    return perimetro, features["comp_lateral_cm"]


def medidas_corrigidas(features: dict, correcao: dict | None) -> tuple[float, float]:
    """Medidas da imagem ajustadas pela correção treinada com fita métrica
    (src/train_morfometria.py). Sem correção, devolve as da imagem."""
    perimetro, comprimento = medidas_imagem(features)
    if correcao:
        if "perimetro" in correcao:
            a, b = correcao["perimetro"]["a"], correcao["perimetro"]["b"]
            perimetro = a * perimetro + b
        if "comprimento" in correcao:
            a, b = correcao["comprimento"]["a"], correcao["comprimento"]["b"]
            comprimento = a * comprimento + b
    return perimetro, comprimento


def estimar_peso_schaeffer(features: dict, correcao: dict | None = None) -> float:
    """Recebe o mesmo vetor de features usado pelo XGBoost (ver
    src/features.py: montar_vetor_features) e devolve o peso estimado em kg."""
    perimetro_toracico_cm, comprimento_corporal_cm = medidas_corrigidas(features, correcao)
    return (perimetro_toracico_cm ** 2) * comprimento_corporal_cm / 10838


def carregar_correcao(caminho: str | None) -> dict | None:
    """Lê a correção de medidas salva por src/train_morfometria.py, se existir."""
    if not caminho or not Path(caminho).exists():
        return None
    return json.loads(Path(caminho).read_text(encoding="utf-8"))


def estimar_peso_vista_unica(largura_cm: float, altura_cm: float) -> float:
    """Estimativa BEM grosseira usando só 1 câmera (sem a vista superior).

    Sem a vista de cima não há nenhuma medida real de largura corporal —
    aqui ela é CHUTADA como uma fração fixa (0.45) da altura lateral, só
    para ter algum número na tela durante teste de campo com 1 câmera só.
    Esse fator 0.45 não foi medido nem validado em nenhum boi real: é só um
    palpite de proporção corporal pra não deixar a conta sem nenhum valor de
    largura. Troque para estimar_peso_schaeffer() (com as duas câmeras) ou
    para o XGBoost assim que a segunda câmera estiver disponível — não use
    este número para decisão real (dose de remédio, venda, etc.)."""
    largura_corporal_chutada_cm = altura_cm * 0.45
    perimetro_toracico_cm = _perimetro_elipse_cm(altura_cm / 2, largura_corporal_chutada_cm / 2)
    return (perimetro_toracico_cm ** 2) * largura_cm / 10838
