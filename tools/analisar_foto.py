"""Analisa UMA foto: identifica o boi, contorna o corpo em cor e tira as
medidas da silhueta (comprimento, altura, área). É o primeiro passo do
fluxo "tira a foto e o sistema te dá o peso" — falta só o regressor
treinado com peso real de balança para virar peso em kg de verdade; por
enquanto mostra as medidas em cm (usando a calibração de config.yaml) que
alimentam esse regressor.

Uso:
    python tools/analisar_foto.py caminho/da/foto.jpg --view lateral
Salva <nome>_contornado.jpg ao lado da foto original.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.features import medir_vista  # noqa: E402

_COR_CONTORNO = (0, 215, 255)  # laranja/amarelo, bem visivel sobre o boi
_MODELO_PADRAO = "runs/segment/data/treino_tronco_real/v7-2/weights/best.pt"
_IOU_PADRAO = 0.5  # mais baixo que o default (0.7) para fundir caixas duplicadas no mesmo animal


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("foto")
    parser.add_argument("--view", choices=["lateral", "superior"], default="lateral",
                         help="de qual camera e essa foto, para usar a calibracao certa")
    parser.add_argument("--modelo", default=_MODELO_PADRAO)
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--iou", type=float, default=_IOU_PADRAO)
    args = parser.parse_args()

    frame = cv2.imread(args.foto)
    if frame is None:
        print(f"Não consegui abrir {args.foto}")
        return

    config = load_config()
    calib = config["calibration"][args.view]

    model = YOLO(args.modelo)
    r = model.predict(source=frame, verbose=False, conf=args.conf, iou=args.iou)[0]

    if len(r.boxes) == 0:
        print("Nenhum animal identificado nessa foto.")
        saida = Path(args.foto).with_name(Path(args.foto).stem + "_contornado.jpg")
        cv2.imwrite(str(saida), frame)
        return

    display = frame.copy()
    for i, (b, m) in enumerate(zip(r.boxes, r.masks)):
        conf = float(b.conf[0])
        mask_poly = (m.xy[0]).astype(np.int32)

        # contorno colorido + preenchimento leve, para "circular" o animal
        overlay = display.copy()
        cv2.fillPoly(overlay, [mask_poly], _COR_CONTORNO)
        display = cv2.addWeighted(overlay, 0.3, display, 0.7, 0)
        cv2.polylines(display, [mask_poly], True, _COR_CONTORNO, 4)

        # mascara binaria para as medidas (mesma funcao usada no resto do projeto)
        mask_bin = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask_bin, [mask_poly], 255)
        medidas = medir_vista(mask_bin, calib["cm_per_px_x"], calib["cm_per_px_y"])

        x1, y1 = mask_poly.min(axis=0)
        if medidas is not None:
            texto = f"#{i+1} conf={conf:.2f}  L={medidas.largura_cm:.0f}cm A={medidas.altura_cm:.0f}cm Area={medidas.area_cm2/10000:.2f}m2"
            print(texto)
        else:
            texto = f"#{i+1} conf={conf:.2f}  (sem medida: camera nao calibrada ainda)"
            print(texto)
        cv2.putText(display, texto, (int(x1), max(20, int(y1) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, _COR_CONTORNO, 2)

    saida = Path(args.foto).with_name(Path(args.foto).stem + "_contornado.jpg")
    cv2.imwrite(str(saida), display)
    print(f"\nSalvo: {saida}")


if __name__ == "__main__":
    main()
