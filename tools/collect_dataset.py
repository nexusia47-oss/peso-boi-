"""Ferramenta de coleta de dataset (imagem + medidas + peso real da balança).

Para cada boi que passar pela caixa e for pesado na balança:
1. Rode este script.
2. Ele mostra ao vivo as duas câmeras.
3. Pressione ESPAÇO quando o boi estiver bem posicionado e parado.
4. Digite o peso real (kg) lido na balança quando solicitado.
5. O script salva as duas imagens em data/imagens/ e adiciona uma linha
   no CSV (data/dataset_pesagem.csv) com as medidas extraídas + peso real.

Esse CSV é o que o src/train.py usa para treinar o modelo XGBoost.
"""
import csv
import sys
import time
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.features import medir_vista, montar_vetor_features  # noqa: E402
from src.segmentation import BoiSegmenter  # noqa: E402
from src.stability import MotionStabilityChecker  # noqa: E402
from src.streaming import SyncedCameraPair  # noqa: E402

CSV_COLUMNS = [
    "timestamp",
    "arquivo_lateral",
    "arquivo_superior",
    "comp_lateral_cm",
    "alt_lateral_cm",
    "area_lateral_cm2",
    "larg_superior_cm",
    "comp_superior_cm",
    "area_superior_cm2",
    "peso_real_kg",
]


def _garantir_csv(csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_COLUMNS)


def main():
    config = load_config()
    csv_path = Path(config["dataset"]["csv_path"])
    imagens_dir = Path(config["dataset"]["images_dir"])
    imagens_dir.mkdir(parents=True, exist_ok=True)
    _garantir_csv(csv_path)

    cams = SyncedCameraPair(
        config["cameras"]["lateral"]["rtsp_url"],
        config["cameras"]["superior"]["rtsp_url"],
    ).start()

    segmenter = BoiSegmenter(
        weights_path=config["model"]["segmentation_weights"],
        class_name=config["model"]["animal_class_name"],
    )

    calib_lat = config["calibration"]["lateral"]
    calib_sup = config["calibration"]["superior"]

    estabilidade_lat = MotionStabilityChecker()
    estabilidade_sup = MotionStabilityChecker()

    print("Pressione ESPAÇO para capturar o boi atual (parado e posicionado), 'q' para sair.")

    try:
        while True:
            ok, frame_lat, frame_sup = cams.read()
            if not ok:
                time.sleep(0.01)  # evita busy-loop consumindo CPU à toa durante reconexão
                continue

            # Chamadas separadas (não "and" encadeado): is_stable() tem efeito
            # colateral (atualiza o fluxo óptico interno), e o short-circuit
            # pularia a atualização da câmera superior sempre que a lateral
            # estivesse instável, corrompendo a comparação de frames dela.
            estavel_lat = estabilidade_lat.is_stable(frame_lat)
            estavel_sup = estabilidade_sup.is_stable(frame_sup)
            estavel = estavel_lat and estavel_sup

            display_lat = frame_lat.copy()
            texto = "ESTAVEL - pode capturar" if estavel else "Movimento detectado, aguarde..."
            cor = (0, 255, 0) if estavel else (0, 0, 255)
            cv2.putText(display_lat, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2)

            cv2.imshow("Lateral", display_lat)
            cv2.imshow("Superior", frame_sup)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                if not estavel:
                    print("Animal ainda em movimento, aguarde estabilizar antes de capturar.")
                    continue
                capturou = _capturar(frame_lat, frame_sup, segmenter, calib_lat, calib_sup, imagens_dir, csv_path)
                if capturou:
                    estabilidade_lat.reset()
                    estabilidade_sup.reset()
    finally:
        cams.stop()
        cv2.destroyAllWindows()


def _capturar(frame_lat, frame_sup, segmenter, calib_lat, calib_sup, imagens_dir: Path, csv_path: Path) -> bool:
    mask_lat = segmenter.segment(frame_lat)
    mask_sup = segmenter.segment(frame_sup)

    if mask_lat is None or mask_sup is None:
        print("Não foi possível segmentar o boi em uma das vistas. Tente novamente.")
        return False

    medidas_lat = medir_vista(mask_lat, calib_lat["cm_per_px_x"], calib_lat["cm_per_px_y"])
    medidas_sup = medir_vista(mask_sup, calib_sup["cm_per_px_x"], calib_sup["cm_per_px_y"])

    if medidas_lat is None or medidas_sup is None:
        print("Falha ao calcular medidas. Tente novamente.")
        return False

    features = montar_vetor_features(medidas_lat, medidas_sup)

    peso_str = input("Peso real na balança (kg): ").strip()
    try:
        peso_real = float(peso_str.replace(",", "."))
    except ValueError:
        print("Peso inválido, descartando esta captura.")
        return False

    ts = int(time.time() * 1000)  # ms: evita colisão de nome se duas capturas caírem no mesmo segundo
    arq_lat = imagens_dir / f"{ts}_lateral.jpg"
    arq_sup = imagens_dir / f"{ts}_superior.jpg"
    cv2.imwrite(str(arq_lat), frame_lat)
    cv2.imwrite(str(arq_sup), frame_sup)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                ts,
                arq_lat.name,
                arq_sup.name,
                features["comp_lateral_cm"],
                features["alt_lateral_cm"],
                features["area_lateral_cm2"],
                features["larg_superior_cm"],
                features["comp_superior_cm"],
                features["area_superior_cm2"],
                peso_real,
            ]
        )

    print(f"Registro salvo (peso={peso_real} kg).\n")
    return True


if __name__ == "__main__":
    main()
