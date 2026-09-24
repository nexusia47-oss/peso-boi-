"""Ferramenta de coleta de dataset (imagem + medidas + peso real da balança).

Para cada boi que passar pela caixa e for pesado na balança:
1. Rode este script.
2. Ele mostra ao vivo as duas câmeras.
3. Pressione ESPAÇO quando o boi estiver bem posicionado e parado.
4. Digite o peso real (kg) lido na balança e o brinco quando solicitado.
5. O script salva as duas imagens em data/imagens/ e adiciona uma linha
   no CSV (data/dataset_pesagem.csv) com as medidas extraídas + peso real.

Esse CSV é o que o src/train.py usa para treinar o modelo XGBoost.

Alternativa: web/app.py oferece a mesma captura só que por um painel no
navegador (útil pra ver as duas câmeras e o histórico de pesagens ao vivo).
"""
import sys
import time
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.dataset import capturar_amostra, garantir_csv  # noqa: E402
from src.segmentation import BoiSegmenter  # noqa: E402
from src.stability import MotionStabilityChecker  # noqa: E402
from src.streaming import SyncedCameraPair  # noqa: E402


def main():
    config = load_config()
    csv_path = Path(config["dataset"]["csv_path"])
    imagens_dir = Path(config["dataset"]["images_dir"])
    imagens_dir.mkdir(parents=True, exist_ok=True)
    garantir_csv(csv_path)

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

                peso_str = input("Peso real na balança (kg): ").strip()
                try:
                    peso_real = float(peso_str.replace(",", "."))
                except ValueError:
                    print("Peso inválido, descartando esta captura.")
                    continue

                # Brinco separa treino/teste por animal; sem ele cada captura conta como um boi.
                brinco = input("Brinco do animal (Enter se não tiver): ").strip()

                resultado = capturar_amostra(
                    frame_lat, frame_sup, segmenter, calib_lat, calib_sup, imagens_dir, csv_path, peso_real,
                    {"animal_id": brinco, "origem_peso": "PAINEL"},
                )
                if resultado is None:
                    print("Não foi possível segmentar/medir o animal em uma das vistas. Tente novamente.")
                    continue

                print(f"Registro salvo (peso={peso_real} kg).\n")
                estabilidade_lat.reset()
                estabilidade_sup.reset()
    finally:
        cams.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
