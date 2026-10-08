"""Roda um ciclo de auto-aprimoramento (ver src/retreino.py).

Uso:  python -m servidor.retreinar [--forcar]
O systemd chama de hora em hora (deploy/pesoboi-retreino.timer); sem
amostra nova, termina em segundos sem treinar.
"""
import json
import sys

from servidor.app import DADOS_DIR, MODELOS_DIR
from src.retreino import retreinar


def main():
    resumo = retreinar(DADOS_DIR, MODELOS_DIR, forcar="--forcar" in sys.argv)
    print(json.dumps(resumo, ensure_ascii=False))


if __name__ == "__main__":
    main()
