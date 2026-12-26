"""Pré-visualização ao vivo usando o modelo CUSTOMIZADO treinado hoje com
fotos reais dessa câmera (runs/detect/data/treino_boi/v1/weights/best.pt),
em vez do YOLO genérico do COCO (que nunca reconheceu o animal nesse
ângulo). Desenha um retângulo verde em volta de cada boi detectado, com a
confiança da detecção.

Resultado do treino (60 épocas, 523 imagens revisadas manualmente):
Precision=0.93, Recall=0.92, mAP50=0.96 — bem acima do fallback por
threshold ou do YOLO pré-treinado nessa câmera.

Uso:
    python tools/preview_treinado.py --view lateral
Aperte 'q' para sair.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.streaming import RTSPStream  # noqa: E402

MODELO_CUSTOMIZADO = Path(__file__).resolve().parent.parent / "runs/detect/data/treino_boi/v1/weights/best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--view", choices=["lateral", "superior"], required=True)
    parser.add_argument("--conf", type=float, default=0.4, help="confiança mínima pra desenhar a caixa (0-1)")
    args = parser.parse_args()

    if not MODELO_CUSTOMIZADO.exists():
        print(f"Modelo customizado não encontrado em {MODELO_CUSTOMIZADO}")
        print("Rode o treino primeiro (ver runs/detect/data/treino_boi/v1/).")
        return

    config = load_config()
    rtsp_url = config["cameras"][args.view]["rtsp_url"]

    modelo = YOLO(str(MODELO_CUSTOMIZADO))
    cam = RTSPStream(rtsp_url, name=args.view).start()

    print(f"Modelo customizado carregado: {MODELO_CUSTOMIZADO}")
    print("Pressione 'q' para sair.\n")

    try:
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            # Mesma correção de orientação confirmada em campo pras outras ferramentas.
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            resultados = modelo.predict(frame, conf=args.conf, verbose=False)[0]
            display = frame.copy()

            if resultados.boxes is not None:
                for box, conf in zip(resultados.boxes.xyxy, resultados.boxes.conf):
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(display, f"boi {float(conf):.0%}", (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow(f"PesoBoi (modelo treinado) - {args.view}", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
