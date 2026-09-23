"""Segmentação do boi em cada frame.

Usa YOLOv8-seg — por padrão os pesos pré-treinados no COCO (baixados
automaticamente pelo ultralytics na primeira execução), que já reconhecem a
classe "cow" sem precisar de dataset/treino próprio. Quando houver um modelo
customizado treinado pra essas câmeras/curral, basta trocar
model.segmentation_weights no config.yaml.

Se o carregamento falhar por qualquer motivo (nome de peso inválido, sem
internet para baixar o modelo padrão na primeira vez, etc.), cai para um
fallback por threshold/contorno, que serve para validar o pipeline de
captura/calibração mas não tem robustez suficiente para produção.
"""
import cv2
import numpy as np


class BoiSegmenter:
    _AREA_MINIMA_FALLBACK_PX = 5000

    def __init__(self, weights_path: str | None, class_name: str = "cow", conf: float = 0.5):
        self.class_name = class_name
        self.conf = conf
        self._yolo = None
        if weights_path:
            try:
                from ultralytics import YOLO  # import tardio: evita custo se não usado

                self._yolo = YOLO(weights_path)
            except Exception as e:
                print(
                    f"[segmentation] Não foi possível carregar pesos YOLO "
                    f"'{weights_path}' ({e}); usando fallback por threshold."
                )

    def segment(self, frame: np.ndarray) -> np.ndarray | None:
        """Retorna uma máscara binária (uint8, 0/255) do maior animal detectado,
        ou None se nada foi encontrado."""
        if self._yolo is not None:
            return self._segment_yolo(frame)
        return self._segment_fallback(frame)

    def _segment_yolo(self, frame: np.ndarray) -> np.ndarray | None:
        results = self._yolo.predict(frame, conf=self.conf, verbose=False)[0]
        if results.masks is None or len(results.masks.data) == 0:
            return None

        names = results.names
        best_mask = None
        best_area = 0
        for mask_tensor, cls_idx in zip(results.masks.data, results.boxes.cls):
            cls_name = names[int(cls_idx)]
            if cls_name != self.class_name:
                continue
            mask = mask_tensor.cpu().numpy()
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
            mask = (mask > 0.5).astype(np.uint8) * 255
            area = int(np.sum(mask > 0))
            if area > best_area:
                best_area = area
                best_mask = mask
        return best_mask

    @staticmethod
    def _segment_fallback(frame: np.ndarray) -> np.ndarray | None:
        """Segmentação grosseira por threshold, útil apenas para testar o
        pipeline antes de existir um modelo YOLO treinado. Assume fundo
        homogêneo (fundo claro/escuro contínuo), como dentro de uma caixa
        fechada com iluminação controlada."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Bilateral preserva bordas do corpo do animal melhor que Gaussian blur,
        # que borraria demais a silhueta com a textura do couro.
        blurred = cv2.bilateralFilter(gray, 9, 75, 75)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < BoiSegmenter._AREA_MINIMA_FALLBACK_PX:
            return None  # provavelmente ruído/parte do brete, não o animal

        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)
        return mask
