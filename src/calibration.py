"""Cálculo puro da calibração pixel -> cm a partir de 4 cliques.

Compartilhado entre tools/calibrate.py (CLI, clique com mouse do OpenCV) e
web/app.py (clique na imagem do navegador) — mesma matemática, duas formas
de coletar os pontos.
"""


def calcular_cm_por_px(
    pontos: list[tuple[float, float]], largura_real_cm: float, altura_real_cm: float
) -> tuple[float, float] | None:
    """`pontos` na ordem sup-esq, sup-dir, inf-dir, inf-esq, em pixels da
    resolução original da câmera. Retorna (cm_per_px_x, cm_per_px_y), ou
    None se os pontos estiverem degenerados (ordem errada/cliques quase
    coincidentes)."""
    if len(pontos) != 4:
        return None

    top_left, top_right, bottom_right, bottom_left = pontos
    largura_px = ((top_right[0] - top_left[0]) + (bottom_right[0] - bottom_left[0])) / 2
    altura_px = ((bottom_left[1] - top_left[1]) + (bottom_right[1] - top_right[1])) / 2

    if largura_px < 1 or altura_px < 1:
        return None

    return largura_real_cm / largura_px, altura_real_cm / altura_px
