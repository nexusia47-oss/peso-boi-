"""Conta quantos bois passaram na frente de 1 câmera e registra o peso
aproximado de cada um (teste de campo, sem balança, sem segunda câmera).

IMPORTANTE: o peso é uma estimativa BEM grosseira (ver
src/heuristic_weight.estimar_peso_vista_unica) — serve para ter uma ordem
de grandeza e validar que a contagem está funcionando, não para decisão
real. Salva um CSV em data/ só com essa contagem de campo — não é o
dataset de treino (esse exige peso real de balança, ver
tools/collect_dataset.py).

Uso:
    python tools/contar_bois.py --view lateral
Aperte 'q' para parar.
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.features import medir_vista  # noqa: E402
from src.heuristic_weight import estimar_peso_vista_unica  # noqa: E402
from src.segmentation import BoiSegmenter  # noqa: E402
from src.streaming import RTSPStream  # noqa: E402

_FALHAS_PARA_CONSIDERAR_SAIDA = 15  # ~0.5s sem detectar nada = animal saiu
_FRAMES_MINIMOS_PARA_CONTAR = 5  # evita contar ruido breve/falso positivo como animal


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

    csv_path = Path(config["dataset"]["csv_path"]).parent / f"contagem_campo_{datetime.now():%Y%m%d_%H%M%S}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["numero", "timestamp", "peso_aproximado_kg", "largura_cm", "altura_cm", "area_cm2"])

    video_path = csv_path.with_suffix(".mp4")
    video_writer = None  # criado só quando o primeiro frame chegar (precisa do tamanho real)

    print(f"Contagem de campo iniciada ({args.view}). CSV: {csv_path}")
    print(f"Vídeo sendo gravado em: {video_path}")
    print("Pressione 'q' para parar e ver o resumo.\n")

    contador = 0
    falhas_seguidas = 0
    frames_com_animal = 0
    melhor_medidas = None  # medidas do frame com maior área vistas durante esta passagem
    ultimo_peso_exibido = None

    def _finalizar_passagem():
        nonlocal contador, ultimo_peso_exibido, melhor_medidas, frames_com_animal
        if melhor_medidas is None or frames_com_animal < _FRAMES_MINIMOS_PARA_CONTAR:
            melhor_medidas = None
            frames_com_animal = 0
            return
        contador += 1
        peso_kg = estimar_peso_vista_unica(melhor_medidas.largura_cm, melhor_medidas.altura_cm)
        ultimo_peso_exibido = peso_kg
        agora = datetime.now().isoformat()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [contador, agora, round(peso_kg, 1), round(melhor_medidas.largura_cm, 1),
                 round(melhor_medidas.altura_cm, 1), round(melhor_medidas.area_cm2, 1)]
            )
        print(f"Boi #{contador} capturado — peso aproximado: {peso_kg:.0f} kg")
        melhor_medidas = None
        frames_com_animal = 0

    try:
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            # Esta câmera específica manda o stream girado 90° (confirmado
            # visualmente em campo em 2026-10-23: pessoa deitada de lado no
            # frame cru). Corrigido aqui em vez de na config da câmera porque
            # mexer na interface web dela tem derrubado a conexão hoje.
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            if video_writer is None:
                altura_frame, largura_frame = frame.shape[:2]
                video_writer = cv2.VideoWriter(
                    str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (largura_frame, altura_frame)
                )

            mask = segmenter.segment(frame)
            display = frame.copy()
            medidas = None

            if mask is not None:
                overlay = display.copy()
                overlay[mask > 0] = (0, 255, 0)
                display = cv2.addWeighted(overlay, 0.35, display, 0.65, 0)
                medidas = medir_vista(mask, calib["cm_per_px_x"], calib["cm_per_px_y"])

            if medidas is None:
                falhas_seguidas += 1
                if falhas_seguidas >= _FALHAS_PARA_CONSIDERAR_SAIDA:
                    _finalizar_passagem()  # animal saiu de quadro: conta e registra a melhor leitura
                    falhas_seguidas = 0
            else:
                falhas_seguidas = 0
                frames_com_animal += 1
                # guarda a leitura com maior área (silhueta mais completa/próxima da câmera)
                if melhor_medidas is None or medidas.area_cm2 > melhor_medidas.area_cm2:
                    melhor_medidas = medidas

            cv2.putText(display, f"Bois contados: {contador}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            if melhor_medidas is not None:
                cv2.putText(display, f"ANIMAL EM QUADRO ({frames_com_animal} frames)", (10, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if ultimo_peso_exibido is not None:
                cv2.putText(display, f"Ultimo peso (aprox.): {ultimo_peso_exibido:.0f} kg", (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

            video_writer.write(display)

            cv2.imshow(f"Contagem PesoBoi - {args.view}", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()
        if video_writer is not None:
            video_writer.release()
        print(f"\nTotal de bois contados: {contador}")
        print(f"CSV salvo em: {csv_path}")
        print(f"Vídeo salvo em: {video_path}")


if __name__ == "__main__":
    main()
