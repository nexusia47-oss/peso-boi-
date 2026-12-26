"""Visualização ao vivo de UMA câmera só, por navegador — pra ajustar ângulo
e foco no campo sem precisar da segunda câmera nem da balança.

Reconecta sozinho (mesma lógica do RTSPStream usado no resto do projeto):
se a câmera cair/reiniciar, a página continua aberta e volta a mostrar
imagem assim que ela voltar, sem precisar recarregar.

Uso:
    python tools/live_single.py --view lateral --port 8020
Abra http://IP-DESTE-NOTEBOOK:8020 no navegador.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.streaming import RTSPStream  # noqa: E402

app = FastAPI()
_cam: RTSPStream | None = None
_view = "lateral"


def _jpeg_atual() -> bytes | None:
    if _cam is None:
        return None
    ok, frame = _cam.read()
    if not ok or frame is None:
        return None
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None


def _mjpeg():
    while True:
        jpeg = _jpeg_atual()
        if jpeg is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        else:
            time.sleep(0.3)  # camera fora do ar: nao martela reconexao a 30fps
        time.sleep(0.03)


@app.get("/", response_class=HTMLResponse)
def home():
    return f"""<!doctype html><html lang=pt-BR><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'>
<title>PesoBoi - {_view}</title>
<body style="margin:0;background:#111;display:flex;align-items:center;
justify-content:center;min-height:100vh">
<img src="/stream" style="max-width:100vw;max-height:100vh;object-fit:contain">
</body></html>"""


@app.get("/stream")
def stream():
    return StreamingResponse(_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


def _conectar_com_retry(rtsp_url: str, view: str):
    """Tenta pra sempre: a câmera pode estar fora do ar bem na hora em que
    este script sobe (ex.: reiniciando após mexer no ângulo). Roda numa
    thread separada pra não travar o servidor web enquanto isso."""
    global _cam
    while True:
        try:
            _cam = RTSPStream(rtsp_url, name=view).start()
            print(f"Conectado em '{view}'.")
            return
        except RuntimeError as e:
            print(f"Câmera fora do ar ainda ({e}). Tentando de novo em 5s...")
            time.sleep(5)


def main():
    global _view
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--view", choices=["lateral", "superior"], default="lateral")
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args()
    _view = args.view

    config = load_config()
    rtsp_url = config["cameras"][args.view]["rtsp_url"]

    import threading
    threading.Thread(target=_conectar_com_retry, args=(rtsp_url, args.view), daemon=True).start()

    print(f"Ao vivo em http://0.0.0.0:{args.port}  (view={args.view})")
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
