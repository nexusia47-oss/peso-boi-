"""Detecta se o boi está parado/posicionado o suficiente para disparar a medição.

Evita calcular peso com o animal em movimento (medidas distorcidas/borradas)
ou disparar múltiplas leituras para o mesmo animal enquanto ele atravessa a caixa.
"""
from collections import deque

import cv2
import numpy as np


class StabilityTracker:
    def __init__(self, frames_required: int = 10, max_centroid_shift_px: float = 5.0):
        self.frames_required = frames_required
        self.max_centroid_shift_px = max_centroid_shift_px
        self._historico: deque[tuple[float, float]] = deque(maxlen=frames_required)
        self._ja_disparou = False

    def atualizar(self, centroide_px: tuple[float, float]) -> bool:
        """Alimenta o rastreador com o centroide do frame atual.
        Retorna True quando o animal está estável e a medição deve ser disparada
        (uma única vez por permanência do animal na caixa)."""
        self._historico.append(centroide_px)

        if len(self._historico) < self.frames_required:
            return False

        xs = [p[0] for p in self._historico]
        ys = [p[1] for p in self._historico]
        deslocamento = max(max(xs) - min(xs), max(ys) - min(ys))

        if deslocamento > self.max_centroid_shift_px:
            self._ja_disparou = False
            return False

        if self._ja_disparou:
            return False

        self._ja_disparou = True
        return True

    def resetar(self):
        """Chame quando o animal sair da caixa, liberando a próxima medição."""
        self._historico.clear()
        self._ja_disparou = False


class MotionStabilityChecker:
    """Indicador de estabilidade por fluxo óptico denso (Farneback), calculado
    diretamente sobre o frame bruto — não depende de segmentação ter funcionado.

    Usado em tools/collect_dataset.py para dar feedback visual ao operador
    ("parado"/"em movimento") antes de ele decidir capturar. Complementa,
    mas não substitui, o StabilityTracker (que decide quando o main.py
    dispara a medição automática a partir do centroide da máscara).
    """

    def __init__(self, threshold: float = 0.8, history_size: int = 10, roi: tuple[int, int, int, int] | None = None):
        self.threshold = threshold
        self.history_size = history_size
        self.roi = roi
        self._prev_gray: np.ndarray | None = None
        self._historico_movimento: deque[float] = deque(maxlen=history_size)

    def is_stable(self, frame: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if self.roi:
            x_min, y_min, x_max, y_max = self.roi
            gray = gray[y_min:y_max, x_min:x_max]

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return False

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None,
            pyr_scale=0.5, levels=1, winsize=15,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
        )
        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        self._historico_movimento.append(float(np.mean(magnitude)))
        self._prev_gray = gray

        if len(self._historico_movimento) < self.history_size:
            return False
        return float(np.mean(self._historico_movimento)) < self.threshold

    def reset(self):
        self._prev_gray = None
        self._historico_movimento.clear()
