"""Servidor de treino do PesoBoi: recebe as amostras dos notebooks dos
currais, guarda, e entrega o modelo aprovado pelo retreino.

Uso:
    uvicorn servidor.app:app --host 127.0.0.1 --port 8200

Não mexe com câmera nem com YOLO: só CSV, fotos e o modelo XGBoost.
Todas as rotas (menos /ping) exigem  Authorization: Bearer <PESOBOI_SERVIDOR_TOKEN>.

Arquivos (PESOBOI_DADOS_DIR, padrão ./servidor_dados):
    amostras.csv        uma linha por amostra recebida (colunas de src/dataset.py)
    imagens/            <amostra_id>_lateral.jpg e _superior.jpg
    pesagens.csv        pesos de balança enviados à parte (animal_id, data, peso_kg, origem)
    modelos/atual.json  versão em uso; modelos/vNNNN/ cada versão; historico.jsonl
"""
import csv
import json
import os
import re
import secrets
import sys
import threading
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

_RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(_RAIZ))
load_dotenv(_RAIZ / ".env")
from src.dataset import CSV_COLUMNS, PESO_MAX_KG, PESO_MIN_KG, garantir_csv  # noqa: E402
from src.retreino import versao_atual  # noqa: E402

DADOS_DIR = Path(os.environ.get("PESOBOI_DADOS_DIR", _RAIZ / "servidor_dados"))
MODELOS_DIR = DADOS_DIR / "modelos"
AMOSTRAS_CSV = DADOS_DIR / "amostras.csv"
PESAGENS_CSV = DADOS_DIR / "pesagens.csv"
IMAGENS_DIR = DADOS_DIR / "imagens"
COLUNAS_PESAGEM = ["animal_id", "data", "peso_kg", "origem"]

_FOTO_MAX_BYTES = 8 * 1024 * 1024
_ID_VALIDO = re.compile(r"^[0-9a-f]{32}$")
_VERSAO_VALIDA = re.compile(r"^v\d{4}$")
_CAMPOS_NUMERICOS = [
    "comp_lateral_cm", "alt_lateral_cm", "area_lateral_cm2",
    "larg_superior_cm", "comp_superior_cm", "area_superior_cm2",
]

app = FastAPI(title="PesoBoi - servidor de treino")
_lock = threading.Lock()
_ids_recebidos: set[str] | None = None


def exigir_token(authorization: str | None = Header(default=None)) -> None:
    esperado = os.environ.get("PESOBOI_SERVIDOR_TOKEN", "")
    if not esperado:
        raise HTTPException(503, "PESOBOI_SERVIDOR_TOKEN não configurado no servidor.")
    recebido = (authorization or "").removeprefix("Bearer ").strip()
    if not secrets.compare_digest(recebido.encode(), esperado.encode()):
        raise HTTPException(401, "Token ausente ou inválido.")


def _ids() -> set[str]:
    """IDs já gravados (carregados uma vez; o reenvio do notebook não duplica)."""
    global _ids_recebidos
    if _ids_recebidos is None:
        _ids_recebidos = set()
        if AMOSTRAS_CSV.exists():
            with open(AMOSTRAS_CSV, newline="", encoding="utf-8") as f:
                _ids_recebidos = {l.get("amostra_id", "") for l in csv.DictReader(f)}
    return _ids_recebidos


@app.get("/ping")
def ping():
    return {"ok": True}


@app.post("/api/amostras", dependencies=[Depends(exigir_token)])
async def receber_amostra(
    dados: str = Form(...),
    lateral: UploadFile = File(...),
    superior: UploadFile = File(...),
):
    try:
        linha = json.loads(dados)
        assert isinstance(linha, dict)
    except (ValueError, AssertionError):
        raise HTTPException(400, "Campo 'dados' precisa ser um objeto JSON.")
    amostra_id = str(linha.get("amostra_id", ""))
    if not _ID_VALIDO.match(amostra_id):
        raise HTTPException(400, "amostra_id inválido.")
    for campo in _CAMPOS_NUMERICOS:
        try:
            float(linha[campo])
        except (KeyError, TypeError, ValueError):
            raise HTTPException(400, f"Medida '{campo}' ausente ou não numérica.")

    with _lock:
        if amostra_id in _ids():
            return {"amostra_id": amostra_id, "duplicada": True}

    fotos = {}
    for nome, arquivo in (("lateral", lateral), ("superior", superior)):
        conteudo = await arquivo.read(_FOTO_MAX_BYTES + 1)
        if len(conteudo) > _FOTO_MAX_BYTES:
            raise HTTPException(413, f"Foto {nome} maior que 8 MB.")
        if not conteudo.startswith(b"\xff\xd8"):
            raise HTTPException(400, f"Foto {nome} não é JPEG.")
        fotos[nome] = conteudo

    with _lock:
        if amostra_id in _ids():  # outro envio igual chegou enquanto lia as fotos
            return {"amostra_id": amostra_id, "duplicada": True}
        IMAGENS_DIR.mkdir(parents=True, exist_ok=True)
        for nome, conteudo in fotos.items():
            (IMAGENS_DIR / f"{amostra_id}_{nome}.jpg").write_bytes(conteudo)
        linha["arquivo_lateral"] = f"{amostra_id}_lateral.jpg"
        linha["arquivo_superior"] = f"{amostra_id}_superior.jpg"
        garantir_csv(AMOSTRAS_CSV)
        with open(AMOSTRAS_CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["" if linha.get(c) is None else linha.get(c) for c in CSV_COLUMNS])
        _ids().add(amostra_id)
    return {"amostra_id": amostra_id, "duplicada": False}


class Pesagem(BaseModel):
    animal_id: str = Field(min_length=1, max_length=64)
    data: date
    peso_kg: float = Field(ge=PESO_MIN_KG, le=PESO_MAX_KG)
    origem: str = "BALANCA"


@app.post("/api/pesagens", dependencies=[Depends(exigir_token)])
def receber_pesagens(pesagens: list[Pesagem]):
    """Pesos de balança registrados fora do tronco com câmera (ex.: exportados
    do DatumAgro). O retreino liga cada um às passagens do mesmo brinco."""
    if any(p.origem.upper() not in {"BALANCA", "RFID"} for p in pesagens):
        raise HTTPException(400, "Só peso de balança serve de gabarito.")
    with _lock:
        existentes = set()
        if PESAGENS_CSV.exists():
            with open(PESAGENS_CSV, newline="", encoding="utf-8") as f:
                existentes = {tuple(l) for l in list(csv.reader(f))[1:]}
        novas = [(p.animal_id.strip(), p.data.isoformat(), f"{p.peso_kg:g}", p.origem.upper()) for p in pesagens]
        novas = [n for n in dict.fromkeys(novas) if n not in existentes]
        DADOS_DIR.mkdir(parents=True, exist_ok=True)
        novo_arquivo = not PESAGENS_CSV.exists()
        with open(PESAGENS_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if novo_arquivo:
                w.writerow(COLUNAS_PESAGEM)
            w.writerows(novas)
    return {"recebidas": len(pesagens), "novas": len(novas)}


@app.get("/api/modelo", dependencies=[Depends(exigir_token)])
def modelo_atual():
    atual = versao_atual(MODELOS_DIR)
    if atual is None:
        raise HTTPException(404, "Ainda não há modelo aprovado.")
    return atual


@app.get("/api/modelo/{versao}/{arquivo}", dependencies=[Depends(exigir_token)])
def baixar_arquivo_modelo(versao: str, arquivo: str):
    if not _VERSAO_VALIDA.match(versao) or arquivo not in {"modelo_peso_boi.json", "correcao_medidas.json"}:
        raise HTTPException(404, "Arquivo não encontrado.")
    caminho = MODELOS_DIR / versao / arquivo
    if not caminho.exists():
        raise HTTPException(404, "Arquivo não encontrado.")
    return FileResponse(caminho, media_type="application/json")


@app.get("/api/status", dependencies=[Depends(exigir_token)])
def status(ciclos: int = 10):
    """Quantas amostras e bois, e os últimos ciclos de retreino (o painel do
    notebook mostra isso)."""
    n_amostras = max(len(_ids()) - ("" in _ids()), 0)
    historico = []
    caminho = MODELOS_DIR / "historico.jsonl"
    if caminho.exists():
        historico = [json.loads(l) for l in caminho.read_text(encoding="utf-8").splitlines()[-ciclos:]][::-1]
    return {"amostras_recebidas": n_amostras, "versao_atual": versao_atual(MODELOS_DIR), "ultimos_ciclos": historico}
