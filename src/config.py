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
