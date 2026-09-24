"""Loop principal: captura as duas câmeras, segmenta o boi, espera ele ficar
parado/posicionado, calcula o peso e envia o resultado (HTTP ou serial).

Uso:
    python main.py
"""
import time

from src.config import load_config
from src.features import medir_vista, montar_vetor_features
from src.output import WeightOutput
from src.predictor import WeightPredictor
from src.segmentation import BoiSegmenter
from src.stability import StabilityTracker
from src.streaming import SyncedCameraPair

_RECONEXAO_INICIAL_BACKOFF_S = 10
_FALHAS_SEGMENTACAO_PARA_RESETAR = 5


def _conectar_cameras(config: dict) -> SyncedCameraPair:
    """Tenta conectar indefinidamente. Se a câmera estiver fora do ar bem no
    momento em que o container sobe (ex.: reinício simultâneo, blip de rede),
    isso evita que o processo inteiro morra e dependa do restart policy do
    orquestrador (que tem um número limitado de tentativas)."""
    while True:
        try:
            return SyncedCameraPair(
                config["cameras"]["lateral"]["rtsp_url"],
                config["cameras"]["superior"]["rtsp_url"],
            ).start()
        except RuntimeError as e:
            print(f"[main] Falha ao conectar nas câmeras ainda na inicialização: {e}")
            print(f"[main] Tentando de novo em {_RECONEXAO_INICIAL_BACKOFF_S}s...")
            time.sleep(_RECONEXAO_INICIAL_BACKOFF_S)


def main():
    config = load_config()

    cams = _conectar_cameras(config)

    segmenter = BoiSegmenter(
        weights_path=config["model"]["segmentation_weights"],
        class_name=config["model"]["animal_class_name"],
    )
    predictor = WeightPredictor(
        config["model"]["weight_regressor"],
        config["model"].get("correcao_medidas"),
    )
    output = WeightOutput(config["output"])

    tracker = StabilityTracker(
        frames_required=config["stability"]["frames_required"],
        max_centroid_shift_px=config["stability"]["max_centroid_shift_px"],
    )

    calib_lat = config["calibration"]["lateral"]
    calib_sup = config["calibration"]["superior"]

    print("Sistema de pesagem iniciado. Aguardando animal na caixa...")

    falhas_segmentacao_seguidas = 0

    try:
        while True:
            ok, frame_lat, frame_sup = cams.read()
            if not ok:
                time.sleep(0.01)  # evita busy-loop consumindo CPU à toa durante reconexão
                continue

            mask_lat = segmenter.segment(frame_lat)
            mask_sup = segmenter.segment(frame_sup)

            medidas_lat = medir_vista(mask_lat, calib_lat["cm_per_px_x"], calib_lat["cm_per_px_y"]) if mask_lat is not None else None
            medidas_sup = medir_vista(mask_sup, calib_sup["cm_per_px_x"], calib_sup["cm_per_px_y"]) if mask_sup is not None else None

            if medidas_lat is None or medidas_sup is None:
                # Tolera algumas falhas isoladas de segmentação (comuns no
                # fallback por threshold, com ruído/sombra) sem jogar fora o
                # progresso de estabilidade acumulado — só reseta de verdade
                # depois de várias falhas seguidas, sinal de que o animal
                # realmente saiu do quadro.
                falhas_segmentacao_seguidas += 1
                if falhas_segmentacao_seguidas >= _FALHAS_SEGMENTACAO_PARA_RESETAR:
                    tracker.resetar()
                continue

            falhas_segmentacao_seguidas = 0

            deve_medir = tracker.atualizar(medidas_lat.centroide_px)
            if not deve_medir:
                continue

            features = montar_vetor_features(medidas_lat, medidas_sup)
            peso_kg = predictor.predizer(features)

            print(f"Peso estimado: {peso_kg:.1f} kg")
            enviado = output.enviar(peso_kg)
            print("Enviado com sucesso." if enviado else "Falha no envio, verifique o log acima.")

    except KeyboardInterrupt:
        print("\nEncerrando...")
    finally:
        cams.stop()
        output.close()


if __name__ == "__main__":
    main()
