"""Captura contínua e sincronizada dos streams RTSP das duas câmeras IP
(qualquer marca compatível com RTSP padrão — Hikvision, Dahua/Intelbras, etc.).

Cada câmera roda em uma thread própria lendo o frame mais recente para a
memória, evitando que o buffer interno do OpenCV acumule atraso de rede.

Como o servidor roda na nuvem e as câmeras ficam na fazenda (RTSP atravessando
a internet via IP público/VPN), quedas transitórias de conexão são esperadas.
A thread detecta falhas seguidas e reabre a conexão automaticamente.
"""
import logging
import os
import threading
import time

import cv2

logger = logging.getLogger(__name__)

# RTSP por UDP (padrão do FFmpeg) perde os pacotes de vídeo nessa rede: a
# conexão "abre" (handshake de controle por TCP funciona) mas read() nunca
# recebe frame, até travar nos 30s de timeout interno do OpenCV. Forçar TCP
# resolve (confirmado em campo 2026-11-07: abria em 30-60s e falhava -> com
# isso, abre e lê em ~1.5s). Precisa estar setado antes do primeiro
# cv2.VideoCapture(...) do processo.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

_FALHAS_PARA_RECONECTAR = 10  # ~5s de falha seguida (0.5s de sleep por falha)
_RECONNECT_BACKOFF_S = 3
_CONNECT_TIMEOUT_S = 5  # ver _abrir_com_timeout: por que isso é necessário


def _abrir_com_timeout(url: str, timeout_s: float) -> cv2.VideoCapture | None:
    """cv2.VideoCapture(url) trava indefinidamente com o backend FFmpeg quando
    o host é inalcançável — CAP_PROP_OPEN_TIMEOUT_MSEC existe na API mas não
    respeita o limite de forma confiável nesse backend (confirmado na prática:
    trava por mais de 40s mesmo com o timeout setado em 3s). Rodar a conexão
    numa thread separada e dar join com timeout é o único jeito confiável de
    não travar o processo inteiro esperando uma câmera fora do ar."""
    resultado: dict[str, cv2.VideoCapture] = {}

    def _abrir():
        resultado["cap"] = cv2.VideoCapture(url)

    t = threading.Thread(target=_abrir, daemon=True)
    t.start()
    t.join(timeout_s)

    cap = resultado.get("cap")
    if cap is not None and cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        return cap
    return None  # se a thread ainda estiver presa em background, fica órfã (daemon) e é descartada


class RTSPStream:
    def __init__(self, rtsp_url: str, name: str = "camera", connect_retries: int = 5):
        self.rtsp_url = rtsp_url
        self.name = name
        self.cap = self._abrir_com_retry(connect_retries)
        self.ret = False
        self.frame = None
        self.started = False
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def _abrir_com_retry(self, retries: int) -> cv2.VideoCapture:
        for tentativa in range(1, retries + 1):
            cap = _abrir_com_timeout(self.rtsp_url, _CONNECT_TIMEOUT_S)
            if cap is not None:
                return cap
            logger.warning("Falha ao conectar em '%s' (tentativa %d/%d)", self.name, tentativa, retries)
            time.sleep(_RECONNECT_BACKOFF_S)
        raise RuntimeError(f"Não foi possível conectar à câmera '{self.name}' ({self.rtsp_url}) após {retries} tentativas")

    def _reconectar_indefinidamente(self):
        """Tenta reabrir a conexão até conseguir ou até stop() ser chamado."""
        while self.started:
            cap = _abrir_com_timeout(self.rtsp_url, _CONNECT_TIMEOUT_S)
            if cap is not None:
                self.cap = cap
                return
            logger.warning("Câmera '%s' ainda sem resposta, tentando de novo em %ds...", self.name, _RECONNECT_BACKOFF_S)
            time.sleep(_RECONNECT_BACKOFF_S)

    def start(self) -> "RTSPStream":
        if self.started:
            return self
        self.started = True
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()
        return self

    def _update(self):
        falhas_seguidas = 0
        while self.started:
            ret, frame = self.cap.read()
            with self._lock:
                self.ret, self.frame = ret, frame

            if ret:
                falhas_seguidas = 0
                time.sleep(0.01)
                continue

            falhas_seguidas += 1
            time.sleep(0.5)
            if falhas_seguidas >= _FALHAS_PARA_RECONECTAR:
                logger.warning("Câmera '%s' sem resposta, reconectando...", self.name)
                self._reconectar()
                falhas_seguidas = 0

    def _reconectar(self):
        self.cap.release()
        self._reconectar_indefinidamente()

    def read(self):
        with self._lock:
            frame = self.frame.copy() if self.frame is not None else None
            return self.ret, frame

    def stop(self):
        self.started = False
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.cap.release()


class SyncedCameraPair:
    """Conveniência para ler o par lateral/superior em conjunto."""

    def __init__(self, lateral_url: str, superior_url: str):
        # Se a superior falhar ao conectar, precisamos liberar a lateral
        # (já aberta) antes de propagar o erro — senão o handle de vídeo
        # fica vazado a cada nova tentativa em main.py._conectar_cameras.
        self.lateral = RTSPStream(lateral_url, name="lateral")
        try:
            self.superior = RTSPStream(superior_url, name="superior")
        except Exception:
            self.lateral.stop()
            raise

    def start(self) -> "SyncedCameraPair":
        self.lateral.start()
        self.superior.start()
        return self

    def read(self):
        ret_l, frame_l = self.lateral.read()
        ret_s, frame_s = self.superior.read()
        ok = ret_l and ret_s and frame_l is not None and frame_s is not None
        return ok, frame_l, frame_s

    def stop(self):
        self.lateral.stop()
        self.superior.stop()
