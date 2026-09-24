"""Estado compartilhado do painel web.

Uma thread de background lê as duas câmeras continuamente, roda segmentação
+ estabilidade + medidas, e deixa os frames anotados (JPEG) e o status prontos
pra qualquer requisição HTTP consumir sem bloquear nem competir pela câmera.
"""
import os
import threading
import time
from pathlib import Path

import cv2

from src.config import load_config, update_calibration, update_env
from src.dataset import capturar_amostra, garantir_csv, ler_ultimas_amostras
from src.features import ViewMeasurements, medir_vista, montar_vetor_features
from src.predictor import WeightPredictor
from src.segmentation import BoiSegmenter
from src.stability import MotionStabilityChecker
from src.streaming import SyncedCameraPair

_INTERVALO_LOOP_S = 0.03  # ~30 atualizações/s no máximo
# Quando o app pede a amostra, a balança acabou de estabilizar; o boi costuma
# estar parado, mas dá um pouco de folga antes de desistir.
_ESPERA_ESTAVEL_S = 3.0
# Valor de fábrica do config.yaml: sinal de que ninguém calibrou a câmera.
_CM_POR_PX_PADRAO = 0.25


class CapturaRecusada(Exception):
    """Amostra de treino recusada; a mensagem vai pronta para o usuário."""


def _calibracao_padrao(calib: dict) -> bool:
    return calib["cm_per_px_x"] == _CM_POR_PX_PADRAO and calib["cm_per_px_y"] == _CM_POR_PX_PADRAO


class PainelState:
    def __init__(self):
        self.config = load_config()
        self.csv_path = Path(self.config["dataset"]["csv_path"])
        self.imagens_dir = Path(self.config["dataset"]["images_dir"])
        self.imagens_dir.mkdir(parents=True, exist_ok=True)
        garantir_csv(self.csv_path)

        self.segmenter = BoiSegmenter(
            weights_path=self.config["model"]["segmentation_weights"],
            class_name=self.config["model"]["animal_class_name"],
        )
        self.predictor = WeightPredictor(
            self.config["model"]["weight_regressor"],
            self.config["model"].get("correcao_medidas"),
        )

        self._estabilidade_lat = MotionStabilityChecker()
        self._estabilidade_sup = MotionStabilityChecker()

        self._lock = threading.Lock()
        self._jpeg_lat: bytes | None = None
        self._jpeg_sup: bytes | None = None
        self._frame_lat = None
        self._frame_sup = None
        self._status = {"conectado": False, "estavel": False, "medidas_lat": None, "medidas_sup": None}

        self.cams: SyncedCameraPair | None = None
        self._running = True
        self._thread = threading.Thread(target=self._loop_com_reconexao, daemon=True)
        self._thread.start()

    def _loop_com_reconexao(self):
        while self._running:
            try:
                self.cams = SyncedCameraPair(
                    self.config["cameras"]["lateral"]["rtsp_url"],
                    self.config["cameras"]["superior"]["rtsp_url"],
                ).start()
            except RuntimeError as e:
                with self._lock:
                    self._status["conectado"] = False
                    self._status["erro"] = str(e)
                time.sleep(5)
                continue

            with self._lock:
                self._status["conectado"] = True
                self._status.pop("erro", None)
            self._loop()  # só retorna se reconectar_cameras() pedir para recomeçar

    def _loop(self):
        while self._running:
            cams = self.cams  # captura local: evita corrida com reconectar_cameras()
            if cams is None:
                return  # sinaliza pro _loop_com_reconexao abrir uma nova conexão
            ok, frame_lat, frame_sup = cams.read()
            if not ok:
                time.sleep(0.05)
                continue

            # Chamadas separadas de propósito: is_stable() tem efeito colateral
            # (atualiza o fluxo óptico interno) e um "and" encadeado pularia a
            # atualização da segunda câmera sempre que a primeira desse False.
            estavel_lat = self._estabilidade_lat.is_stable(frame_lat)
            estavel_sup = self._estabilidade_sup.is_stable(frame_sup)
            estavel = estavel_lat and estavel_sup

            calib_lat = self.config["calibration"]["lateral"]
            calib_sup = self.config["calibration"]["superior"]

            mask_lat = self.segmenter.segment(frame_lat)
            mask_sup = self.segmenter.segment(frame_sup)
            medidas_lat = medir_vista(mask_lat, calib_lat["cm_per_px_x"], calib_lat["cm_per_px_y"]) if mask_lat is not None else None
            medidas_sup = medir_vista(mask_sup, calib_sup["cm_per_px_x"], calib_sup["cm_per_px_y"]) if mask_sup is not None else None

            display_lat = _anotar(frame_lat, mask_lat, medidas_lat, estavel)
            display_sup = _anotar(frame_sup, mask_sup, medidas_sup, estavel)
            ok_lat, buf_lat = cv2.imencode(".jpg", display_lat)
            ok_sup, buf_sup = cv2.imencode(".jpg", display_sup)

            with self._lock:
                self._frame_lat, self._frame_sup = frame_lat, frame_sup
                if ok_lat:
                    self._jpeg_lat = buf_lat.tobytes()
                if ok_sup:
                    self._jpeg_sup = buf_sup.tobytes()
                self._status.update(
                    conectado=True,
                    estavel=estavel,
                    medidas_lat=_medidas_dict(medidas_lat),
                    medidas_sup=_medidas_dict(medidas_sup),
                )

            time.sleep(_INTERVALO_LOOP_S)

    def jpeg_lateral(self) -> bytes | None:
        with self._lock:
            return self._jpeg_lat

    def jpeg_superior(self) -> bytes | None:
        with self._lock:
            return self._jpeg_sup

    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def capturar(self, peso_real: float | None, meta: dict | None = None) -> dict | None:
        """Grava uma amostra de treino (fotos + medidas + peso real).
        Lança CapturaRecusada quando a amostra sairia ruim para o treino."""
        calib_lat = self.config["calibration"]["lateral"]
        calib_sup = self.config["calibration"]["superior"]
        if _calibracao_padrao(calib_lat) or _calibracao_padrao(calib_sup):
            raise CapturaRecusada(
                "Câmeras ainda não calibradas: calibre a lateral e a superior "
                "no painel antes de coletar amostras de treino."
            )

        frames = self._aguardar_estavel(_ESPERA_ESTAVEL_S)
        if frames is None:
            raise CapturaRecusada("Animal em movimento: amostra não gravada.")
        frame_lat, frame_sup = frames

        resultado = capturar_amostra(
            frame_lat, frame_sup, self.segmenter, calib_lat, calib_sup,
            self.imagens_dir, self.csv_path, peso_real, meta,
        )
        if resultado is not None:
            self._estabilidade_lat.reset()
            self._estabilidade_sup.reset()
        return resultado

    def _aguardar_estavel(self, timeout_s: float):
        """Frames do instante em que as duas câmeras estão paradas, esperando
        até timeout_s. Foto borrada vira medida errada e envenena o treino."""
        limite = time.monotonic() + timeout_s
        while True:
            with self._lock:
                if self._status.get("estavel") and self._frame_lat is not None and self._frame_sup is not None:
                    return self._frame_lat, self._frame_sup
            if time.monotonic() >= limite:
                return None
            time.sleep(0.1)

    def medir_peso(self) -> dict | None:
        """Estima o peso a partir dos frames mais recentes das duas câmeras,
        sem gravar nada em disco/CSV (diferente de capturar(), que é para
        coleta de dataset). Usado pelo endpoint que o app aciona sob demanda
        (seja o painel rodando numa VPS na nuvem, seja num notebook na rede
        local do curral — o endpoint é o mesmo nos dois casos, só muda pra
        qual IP o app aponta)."""
        with self._lock:
            frame_lat, frame_sup = self._frame_lat, self._frame_sup
        if frame_lat is None or frame_sup is None:
            return None

        calib_lat = self.config["calibration"]["lateral"]
        calib_sup = self.config["calibration"]["superior"]

        mask_lat = self.segmenter.segment(frame_lat)
        mask_sup = self.segmenter.segment(frame_sup)
        if mask_lat is None or mask_sup is None:
            return None

        medidas_lat = medir_vista(mask_lat, calib_lat["cm_per_px_x"], calib_lat["cm_per_px_y"])
        medidas_sup = medir_vista(mask_sup, calib_sup["cm_per_px_x"], calib_sup["cm_per_px_y"])
        if medidas_lat is None or medidas_sup is None:
            return None

        features = montar_vetor_features(medidas_lat, medidas_sup)
        peso_kg = self.predictor.predizer(features)
        metodo = self.predictor.metodo

        return {
            "peso_kg": round(peso_kg, 1),
            "metodo": metodo,
            **{k: round(v, 1) for k, v in features.items()},
        }

    def historico(self, limite: int = 20) -> list[dict]:
        return ler_ultimas_amostras(self.csv_path, limite)

    def configuracao_publica(self) -> dict:
        """Config sem credenciais, pro front-end mostrar/editar com segurança."""
        return {
            "calibration": self.config["calibration"],
            "cameras": {
                "lateral": {
                    "host": os.environ.get("CAM_LATERAL_HOST", ""),
                    "user": os.environ.get("CAM_LATERAL_USER", ""),
                },
                "superior": {
                    "host": os.environ.get("CAM_SUPERIOR_HOST", ""),
                    "user": os.environ.get("CAM_SUPERIOR_USER", ""),
                },
            },
        }

    def atualizar_calibracao(self, view: str, cm_per_px_x: float, cm_per_px_y: float):
        update_calibration(view, cm_per_px_x, cm_per_px_y)
        self.config = load_config()  # recarrega em memória (não precisa reiniciar)

    def reconectar_cameras(self, env_updates: dict):
        """Atualiza credenciais/host das câmeras no .env e força a thread de
        background a abrir novas conexões com a URL nova."""
        update_env(env_updates)
        self.config = load_config()
        with self._lock:
            self._status["conectado"] = False
        if self.cams is not None:
            self.cams.stop()
        self.cams = None  # sinaliza pro _loop_com_reconexao sair e reconectar

    def parar(self):
        self._running = False
        self._thread.join(timeout=2)
        if self.cams is not None:
            self.cams.stop()


def _anotar(frame, mask, medidas: ViewMeasurements | None, estavel: bool):
    display = frame.copy()
    if mask is not None:
        overlay = display.copy()
        overlay[mask > 0] = (0, 255, 0)
        display = cv2.addWeighted(overlay, 0.3, display, 0.7, 0)
    if medidas is not None:
        texto = f"{medidas.largura_cm:.0f}cm x {medidas.altura_cm:.0f}cm"
        cv2.putText(display, texto, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    status_txt = "ESTAVEL" if estavel else "MOVIMENTO"
    cor = (0, 255, 0) if estavel else (0, 0, 255)
    cv2.putText(display, status_txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2)
    return display


def _medidas_dict(medidas: ViewMeasurements | None):
    if medidas is None:
        return None
    return {
        "largura_cm": round(medidas.largura_cm, 1),
        "altura_cm": round(medidas.altura_cm, 1),
        "area_cm2": round(medidas.area_cm2, 1),
    }
