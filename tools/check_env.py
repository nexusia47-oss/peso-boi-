"""Check de pré-voo: valida .env/config.yaml e testa se as câmeras estão
alcançáveis na rede ANTES de subir o painel ou tentar calibrar.

Uso:
    python tools/check_env.py
"""
import os
import socket
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

_ROOT = Path(__file__).resolve().parent.parent
_TIMEOUT_S = 3


def _testar_porta(host: str, porta: int = 554) -> bool:
    try:
        with socket.create_connection((host, porta), timeout=_TIMEOUT_S):
            return True
    except OSError:
        return False


def main():
    print("=== Check de pré-voo: peso-boi ===\n")
    ok_geral = True

    env_path = _ROOT / ".env"
    if not env_path.exists():
        print(f"❌ Não existe {env_path}. Copie .env.example para .env e preencha os valores.")
        return
    print(f"✅ {env_path} encontrado.")

    try:
        from src.config import load_config
        config = load_config()
    except RuntimeError as e:
        print(f"❌ Falha ao carregar config.yaml/.env: {e}")
        return
    print("✅ config.yaml + .env carregados sem variável faltando.\n")

    hosts = {}
    for view in ("lateral", "superior"):
        host = os.environ.get(f"CAM_{view.upper()}_HOST", "")
        hosts[view] = host
        if not host:
            print(f"❌ CAM_{view.upper()}_HOST não definido no .env.")
            ok_geral = False
            continue

        print(f"🔌 Testando '{view}' ({host}:554)...", end=" ", flush=True)
        if _testar_porta(host):
            print("OK, porta RTSP respondendo.")
        else:
            print("SEM RESPOSTA (porta 554 não abriu — confira IP, rede e se a câmera está ligada).")
            ok_geral = False

    if hosts.get("lateral") and hosts["lateral"] == hosts.get("superior"):
        print(
            "\n⚠️  ATENÇÃO: lateral e superior estão com o MESMO host "
            f"({hosts['lateral']}). Isso é normal se você só tem 1 câmera física "
            "ainda — serve pra validar rede/painel/CSV, mas as duas vistas vão "
            "trazer a MESMA imagem. Não use esses dados pra validar a morfometria "
            "(comp_lateral_cm/larg_superior_cm não vão fazer sentido físico), só "
            "a mecânica do pipeline."
        )

    print("\n" + ("=" * 40))
    if ok_geral:
        print("✅ Tudo certo. Pode subir o painel: uvicorn web.app:app --host 0.0.0.0 --port 8000")
    else:
        print("❌ Corrija os pontos acima antes de subir o painel.")


if __name__ == "__main__":
    main()
