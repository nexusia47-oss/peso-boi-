"""Salva frames da câmera continuamente em disco durante o teste de campo,
para servir de material bruto pra anotar e treinar um modelo customizado
depois (o YOLO pré-treinado no COCO não reconhece o animal nesse ângulo de
câmera — confirmado em campo em 2026-10-23, nem com confiança baixa).

Isto SÓ salva imagens. Não treina nada sozinho: treinar exige anotar onde
está o animal em cada imagem (bounding box/máscara) antes, o que é um
trabalho separado, feito depois da coleta.

Uso:
    python tools/coletar_imagens_campo.py --view lateral
Aperte 'q' para parar.
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.streaming import RTSPStream  # noqa: E402

_INTERVALO_MIN_S = 1.0  # no máximo 1 imagem salva por segundo, pra não lotar o disco


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--view", choices=["lateral", "superior"], required=True)
    args = parser.parse_args()

    config = load_config()
    rtsp_url = config["cameras"][args.view]["rtsp_url"]

    cam = RTSPStream(rtsp_url, name=args.view).start()

    img_dir = Path(config["dataset"]["images_dir"]).parent / f"imagens_campo_{datetime.now():%Y%m%d_%H%M%S}"
    img_dir.mkdir(parents=True, exist_ok=True)

    print(f"Coleta de imagens iniciada ({args.view}). Pasta: {img_dir}")
    print("Pressione 'q' para parar.\n")

    contador = 0
    ultimo_salvo = 0.0

    try:
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            # Mesma correção de orientação confirmada em campo pras outras ferramentas.
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            agora = time.time()
            if agora - ultimo_salvo >= _INTERVALO_MIN_S:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                cv2.imwrite(str(img_dir / f"{ts}.jpg"), frame)
                contador += 1
                ultimo_salvo = agora

            display = frame.copy()
            cv2.putText(display, f"Imagens salvas: {contador}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(f"Coleta de imagens - {args.view}", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()
        print(f"\nTotal de imagens salvas: {contador}")
        print(f"Pasta: {img_dir}")


if __name__ == "__main__":
    main()
