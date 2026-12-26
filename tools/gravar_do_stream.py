"""Grava em vídeo o stream MJPEG já aberto por tools/live_single.py, sem
abrir uma segunda conexão RTSP com a câmera (ela só aceita uma por vez).

Grava em blocos (arquivos separados a cada --bloco-s segundos) em vez de um
arquivo só: se o processo morrer sem avisar (já aconteceu uma vez nesta
sessão — ficou um .mp4 de 13GB sem o índice final, ilegível), só se perde o
bloco que estava aberto na hora, não a gravação inteira.

Uso:
    python tools/gravar_do_stream.py --url http://localhost:8020/stream --saida-dir data/gravacoes_curral
Ctrl+C para parar.
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8020/stream")
    parser.add_argument("--saida-dir", required=True)
    parser.add_argument("--fps", type=float, default=8.0, help="fps nominal do arquivo de saida")
    parser.add_argument("--bloco-s", type=float, default=300.0, help="duracao de cada arquivo, em segundos")
    args = parser.parse_args()

    saida_dir = Path(args.saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    inicio_bloco = 0.0
    contador_total = 0
    contador_bloco = 0
    inicio_geral = time.time()

    def novo_bloco():
        nonlocal writer, inicio_bloco, contador_bloco
        if writer is not None:
            writer.release()
            print(f"Bloco fechado: {contador_bloco} frames.")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        caminho = saida_dir / f"curral_{ts}.mp4"
        writer = None  # criado no primeiro frame (precisa do tamanho)
        inicio_bloco = time.time()
        contador_bloco = 0
        return caminho

    caminho_atual = novo_bloco()
    print(f"Gravando de {args.url} em blocos de {args.bloco_s:.0f}s dentro de {saida_dir}. Ctrl+C para parar.")

    try:
        while True:
            buffer = b""
            try:
                with requests.get(args.url, stream=True, timeout=(5, 60)) as resp:
                    for chunk in resp.iter_content(chunk_size=4096):
                        buffer += chunk
                        start = buffer.find(b"\xff\xd8")
                        end = buffer.find(b"\xff\xd9", start)
                        if start != -1 and end != -1:
                            jpg = buffer[start:end + 2]
                            buffer = buffer[end + 2:]
                            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                            if frame is None:
                                continue

                            if time.time() - inicio_bloco >= args.bloco_s:
                                caminho_atual = novo_bloco()

                            if writer is None:
                                h, w = frame.shape[:2]
                                writer = cv2.VideoWriter(str(caminho_atual), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                                print(f"Novo bloco: {caminho_atual.name} ({w}x{h})")

                            writer.write(frame)
                            contador_total += 1
                            contador_bloco += 1
                            if contador_total % 100 == 0:
                                decorrido = time.time() - inicio_geral
                                print(f"{contador_total} frames no total ({decorrido:.0f}s)")
            except requests.exceptions.RequestException as e:
                print(f"Stream caiu ({e}). Reconectando em 2s...")
                time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
            print(f"Ultimo bloco fechado: {contador_bloco} frames.")
        decorrido = time.time() - inicio_geral
        print(f"\nFim. {contador_total} frames em {decorrido:.0f}s -> {saida_dir}")


if __name__ == "__main__":
    main()
