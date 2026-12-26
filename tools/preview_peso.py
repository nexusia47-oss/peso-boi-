"""Pré-visualização de UMA câmera já mostrando o peso estimado na tela —
para teste de campo rápido com só 1 câmera (sem a segunda vista, sem
balança, sem gravar dataset).

IMPORTANTE: sem a vista superior, o peso mostrado é uma aproximação BEM
grosseira (ver src/heuristic_weight.estimar_peso_vista_unica) — a largura
corporal é chutada a partir da altura, não medida. Serve só para validar
que câmera + segmentação + conta estão rodando, não para confiar no
número. Ligue a segunda câmera e use main.py/web/app.py para uma
estimativa de verdade.

Uso:
    python tools/preview_peso.py --view lateral
    python tools/preview_peso.py --view superior
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.features import medir_vista  # noqa: E402
from src.heuristic_weight import estimar_peso_vista_unica  # noqa: E402
from src.segmentation import BoiSegmenter  # noqa: E402
from src.stability import MotionStabilityChecker  # noqa: E402
from src.streaming import RTSPStream  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--view", choices=["lateral", "superior"], required=True)
    args = parser.parse_args()

    config = load_config()
    rtsp_url = config["cameras"][args.view]["rtsp_url"]
    calib = config["calibration"][args.view]

    cam = RTSPStream(rtsp_url, name=args.view).start()
    segmenter = BoiSegmenter(
        weights_path=config["model"]["segmentation_weights"],
        class_name=config["model"]["animal_class_name"],
    )
    estabilidade = MotionStabilityChecker()

    print("Pré-visualização com peso (1 câmera, aproximação grosseira). Pressione 'q' para sair.")

    try:
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            estavel = estabilidade.is_stable(frame)
            mask = segmenter.segment(frame)
            display = frame.copy()

            if mask is not None:
                overlay = display.copy()
                overlay[mask > 0] = (0, 255, 0)
                display = cv2.addWeighted(overlay, 0.35, display, 0.65, 0)

                medidas = medir_vista(mask, calib["cm_per_px_x"], calib["cm_per_px_y"])
                if medidas is not None:
                    peso_kg = estimar_peso_vista_unica(medidas.largura_cm, medidas.altura_cm)
                    texto_medidas = (
                        f"L={medidas.largura_cm:.1f}cm  "
                        f"A={medidas.altura_cm:.1f}cm  "
                        f"Area={medidas.area_cm2 / 10000:.2f}m2"
                    )
                    cv2.putText(display, texto_medidas, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    cv2.putText(
                        display,
                        f"Peso (aprox. 1 camera): {peso_kg:.0f} kg",
                        (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 165, 255),
                        2,
                    )

            status_txt = "ESTAVEL" if estavel else "MOVIMENTO"
            cor = (0, 255, 0) if estavel else (0, 0, 255)
            cv2.putText(display, status_txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2)

            cv2.imshow(f"PesoBoi (1 camera) - {args.view}", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
