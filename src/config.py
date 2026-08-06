"""Carregamento da configuração central (config.yaml).

Valores sensíveis (credenciais de câmera, endpoint de saída) não ficam no
config.yaml versionado: usa-se a sintaxe ${NOME_DA_VAR} no YAML e o valor
real vem de um arquivo .env (não commitado) ou de variáveis de ambiente
já exportadas no servidor/container.
"""
import os
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH = _ROOT / "config.yaml"
_ENV_VAR_PATTERN = re.compile(r"\$\{(\w+)\}")

load_dotenv(_ROOT / ".env")


def _resolver_env(valor):
    if isinstance(valor, str):
        def _sub(match):
            nome = match.group(1)
            if nome not in os.environ:
                raise RuntimeError(
                    f"Variável de ambiente '{nome}' referenciada no config.yaml não está definida "
                    "(defina em um arquivo .env na raiz do projeto ou como variável de ambiente)."
                )
            return os.environ[nome]

        return _ENV_VAR_PATTERN.sub(_sub, valor)
    if isinstance(valor, dict):
        return {k: _resolver_env(v) for k, v in valor.items()}
    if isinstance(valor, list):
        return [_resolver_env(v) for v in valor]
    return valor


def load_config(path: Path | str = _CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        bruto = yaml.safe_load(f)
    return _resolver_env(bruto)


def update_calibration(view: str, cm_per_px_x: float, cm_per_px_y: float, config_path: Path | str = _CONFIG_PATH):
    """Atualiza só as linhas cm_per_px_x/cm_per_px_y da seção calibration[view]
    do config.yaml, editando o texto diretamente em vez de reserializar o YAML
    inteiro — yaml.safe_dump apagaria todos os comentários e aspas do arquivo."""
    config_path = Path(config_path)
    linhas = config_path.read_text(encoding="utf-8").splitlines()

    dentro_calibration = False
    dentro_view = False
    indent_calibration = 0
    indent_view = 0

    for i, linha in enumerate(linhas):
        stripped = linha.strip()
        indent = len(linha) - len(linha.lstrip(" "))

        if stripped == "calibration:":
            dentro_calibration = True
            indent_calibration = indent
            continue

        if dentro_calibration and dentro_view is False and indent <= indent_calibration and stripped and not stripped.startswith("#"):
            dentro_calibration = False

        if dentro_calibration and stripped == f"{view}:":
            dentro_view = True
            indent_view = indent
            continue

        if dentro_view and indent <= indent_view and stripped:
            dentro_view = False
            if indent <= indent_calibration:
                dentro_calibration = False

        if dentro_view and stripped.startswith("cm_per_px_x:"):
            linhas[i] = " " * indent + f"cm_per_px_x: {round(cm_per_px_x, 5)}"
        elif dentro_view and stripped.startswith("cm_per_px_y:"):
            linhas[i] = " " * indent + f"cm_per_px_y: {round(cm_per_px_y, 5)}"

    config_path.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def update_env(updates: dict, env_path: Path | str = _ROOT / ".env"):
    """Atualiza (ou adiciona) variáveis no .env preservando as demais linhas,
    e recarrega os.environ para os novos valores valerem imediatamente
    (sem precisar reiniciar o processo)."""
    env_path = Path(env_path)
    linhas = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []

    restantes = dict(updates)
    novas_linhas = []
    for linha in linhas:
        chave = linha.split("=", 1)[0].strip() if "=" in linha and not linha.strip().startswith("#") else None
        if chave in restantes:
            novas_linhas.append(f"{chave}={restantes.pop(chave)}")
        else:
            novas_linhas.append(linha)
    for chave, valor in restantes.items():
        novas_linhas.append(f"{chave}={valor}")

    env_path.write_text("\n".join(novas_linhas) + "\n", encoding="utf-8")
    load_dotenv(env_path, override=True)
