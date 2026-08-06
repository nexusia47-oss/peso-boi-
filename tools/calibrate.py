"""Ferramenta interativa de calibração espacial (pixel -> cm).

Uso:
    python tools/calibrate.py --view lateral --largura-real 100 --altura-real 50

Passos:
1. Coloque um objeto de dimensão conhecida (ex.: uma placa de MDF de
   100 x 50 cm) exatamente no ponto por onde o boi vai passar.
2. Rode este script apontando para a câmera desejada (lateral ou superior).
3. Clique nos 4 cantos do objeto na imagem, na ordem:
   canto superior-esquerdo, superior-direito, inferior-direito, inferior-esquerdo.
4. O script calcula cm_per_px_x e cm_per_px_y e já atualiza o config.yaml.
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402

_pontos: list[tuple[int, int]] = []  # sempre em resolução original da câmera

_MAX_LARGURA_EXIBICAO = 1280
_MAX_ALTURA_EXIBICAO = 720


def _calcular_escala_exibicao(largura: int, altura: int) -> float:
    """Fator para a janela caber na tela do notebook sem cortar a imagem.
    Nunca amplia (cap em 1.0) — só reduz imagens grandes (ex.: 3MP/4MP)."""
    return min(1.0, _MAX_LARGURA_EXIBICAO / largura, _MAX_ALTURA_EXIBICAO / altura)


def _on_click(event, x, y, flags, escala):
    if event == cv2.EVENT_LBUTTONDOWN and len(_pontos) < 4:
        # Converte de volta para a resolução original: os cálculos de cm/px
        # devem usar os pixels reais da câmera, não os da janela reduzida.
        ponto_real = (int(x / escala), int(y / escala))
        _pontos.append(ponto_real)
        print(f"Ponto {len(_pontos)}: {ponto_real} (resolução original)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--view", choices=["lateral", "superior"], required=True)
    parser.add_argument("--largura-real", type=float, required=True, help="Largura real do objeto em cm")
    parser.add_argument("--altura-real", type=float, required=True, help="Altura real do objeto em cm")
    args = parser.parse_args()

    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    config = load_config(config_path)  # com credenciais já resolvidas, só para conectar na câmera
    rtsp_url = config["cameras"][args.view]["rtsp_url"]

    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        print(f"Erro ao conectar na câmera '{args.view}'. Verifique a URL RTSP.")
        return

    for _ in range(5):
        cap.read()  # descarta frames iniciais: RTSP recém-aberto costuma vir defasado
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("Não foi possível capturar um frame da câmera.")
        return

    altura_frame, largura_frame = frame.shape[:2]
    escala = _calcular_escala_exibicao(largura_frame, altura_frame)
    if escala < 1.0:
        print(f"Imagem {largura_frame}x{altura_frame} reduzida para exibição ({escala:.2f}x); "
              "os cliques continuam sendo calculados na resolução original.")

    janela = f"Calibracao - {args.view} (clique nos 4 cantos do objeto, 'q' para sair)"
    cv2.namedWindow(janela)
    cv2.setMouseCallback(janela, _on_click, escala)

    while True:
        display = cv2.resize(frame, (0, 0), fx=escala, fy=escala) if escala != 1.0 else frame.copy()
        for i, p in enumerate(_pontos):
            p_exibicao = (int(p[0] * escala), int(p[1] * escala))
            cv2.circle(display, p_exibicao, 5, (0, 255, 0), -1)
            cv2.putText(display, str(i + 1), (p_exibicao[0] + 8, p_exibicao[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(janela, display)

        key = cv2.waitKey(20) & 0xFF
        if key == ord("q") or len(_pontos) == 4:
            break

    cv2.destroyAllWindows()

    if len(_pontos) != 4:
        print("Calibração cancelada: 4 pontos não foram marcados.")
        return

    top_left, top_right, bottom_right, bottom_left = _pontos
    largura_px = ((top_right[0] - top_left[0]) + (bottom_right[0] - bottom_left[0])) / 2
    altura_px = ((bottom_left[1] - top_left[1]) + (bottom_right[1] - top_right[1])) / 2

    if largura_px < 1 or altura_px < 1:
        print(
            "Pontos inválidos: distância entre os cliques ficou perto de zero ou negativa. "
            "Provavelmente a ordem não foi sup-esq → sup-dir → inf-dir → inf-esq. "
            "Rode de novo com cuidado na ordem dos cliques."
        )
        return

    cm_per_px_x = args.largura_real / largura_px
    cm_per_px_y = args.altura_real / altura_px

    print(f"\ncm_per_px_x = {cm_per_px_x:.5f}")
    print(f"cm_per_px_y = {cm_per_px_y:.5f}")

    import yaml

    # Reescreve a partir do YAML bruto (não do config já resolvido), para não
    # gravar credenciais em texto puro por cima dos placeholders ${VAR}.
    with open(config_path, "r", encoding="utf-8") as f:
        config_bruto = yaml.safe_load(f)

    config_bruto["calibration"][args.view]["cm_per_px_x"] = round(cm_per_px_x, 5)
    config_bruto["calibration"][args.view]["cm_per_px_y"] = round(cm_per_px_y, 5)

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_bruto, f, allow_unicode=True, sort_keys=False)

    print(f"\nconfig.yaml atualizado com a calibração da vista '{args.view}'.")


if __name__ == "__main__":
    main()
