"""Registra pesos reais lidos na balança, sem câmera e sem rede.

Pra usar enquanto as câmeras não estão na rede, ou quando a balança fica num
ponto físico separado do tronco. Cada peso digitado aqui vira uma linha em
data/pesagens_balanca.csv (animal_id, data, peso_kg, origem=BALANCA) — o
mesmo formato que src/retreino.rotular() já sabe ligar, pelo brinco e pela
data, às passagens que a câmera gravar depois (janela de alguns dias).

Uso:
    python tools/registrar_peso.py
Digite o brinco e o peso a cada boi pesado. Enter vazio no brinco encerra.
"""
import csv
import sys
from datetime import date
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.dataset import PESO_MAX_KG, PESO_MIN_KG  # noqa: E402

_COLUNAS = ["animal_id", "data", "peso_kg", "origem"]


def _garantir_csv(caminho: Path):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    if not caminho.exists():
        with open(caminho, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(_COLUNAS)


def main():
    caminho = Path(__file__).resolve().parent.parent / "data" / "pesagens_balanca.csv"
    _garantir_csv(caminho)

    print("Registro de peso da balança (sem câmera). Enter vazio no brinco para sair.")
    print(f"Salvando em: {caminho}\n")

    total = 0
    while True:
        brinco = input("Brinco do animal: ").strip()
        if not brinco:
            break

        peso_str = input("Peso real na balança (kg): ").strip()
        try:
            peso = float(peso_str.replace(",", "."))
        except ValueError:
            print("Peso inválido, não salvo. Tente de novo.\n")
            continue
        if not (PESO_MIN_KG <= peso <= PESO_MAX_KG):
            print(f"Peso fora da faixa aceita ({PESO_MIN_KG:.0f}–{PESO_MAX_KG:.0f} kg), não salvo.\n")
            continue

        hoje = date.today().isoformat()
        with open(caminho, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([brinco, hoje, f"{peso:g}", "BALANCA"])
        total += 1
        print(f"Salvo: {brinco}, {peso:g} kg, {hoje}. (total nesta sessão: {total})\n")

    print(f"\nFim. {total} pesagem(ns) registrada(s) em {caminho}")


if __name__ == "__main__":
    main()
