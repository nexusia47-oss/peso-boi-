"""Painel web: câmeras ao vivo, configuração e histórico de pesagens.

Uso:
    uvicorn web.app:app --host 0.0.0.0 --port 8000

Depois acesse http://<ip-do-notebook>:8000 — também dá pra abrir do celular
na mesma rede local (Wi-Fi/roteador do teste de bancada).
"""
import os
import secrets
import sys
import time
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.calibration import calcular_cm_por_px  # noqa: E402
from src.dataset import (  # noqa: E402
    COMPRIMENTO_MAX_CM,
    COMPRIMENTO_MIN_CM,
    ORIGENS_ACEITAS,
    PERIMETRO_MAX_CM,
    PERIMETRO_MIN_CM,
    PESO_MAX_KG,
    PESO_MIN_KG,
)
from web.state import CapturaRecusada, PainelState  # noqa: E402

app = FastAPI(title="Peso Boi - Painel")
_estado: PainelState | None = None

_INDEX_HTML = Path(__file__).parent / "static" / "index.html"


def exigir_token(authorization: str | None = Header(default=None)) -> None:
    """Protege as rotas que medem, gravam dataset ou alteram câmeras/calibração.

    Falha fechado: sem PESOBOI_API_TOKEN no .env, essas rotas recusam tudo —
    melhor o teste parar com mensagem clara do que o servidor ficar aberto
    para qualquer um na rede (ou na internet, se rodar numa VPS)."""
    esperado = os.environ.get("PESOBOI_API_TOKEN", "")
    if not esperado:
        raise HTTPException(
            status_code=503,
            detail="PESOBOI_API_TOKEN não configurado no .env do servidor.",
        )
    recebido = (authorization or "").removeprefix("Bearer ").strip()
    if not secrets.compare_digest(recebido.encode(), esperado.encode()):
        raise HTTPException(status_code=401, detail="Token do PesoBoi ausente ou inválido.")


def get_estado() -> PainelState:
    if _estado is None:
        raise HTTPException(status_code=503, detail="Painel ainda inicializando, tente de novo em instantes.")
    return _estado


@app.on_event("startup")
def _iniciar():
    global _estado
    _estado = PainelState()


@app.on_event("shutdown")
def _parar():
    if _estado is not None:
        _estado.parar()


@app.get("/")
def pagina_inicial():
    return FileResponse(_INDEX_HTML)


def _mjpeg(obter_jpeg):
    while True:
        jpeg = obter_jpeg()
        if jpeg is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )
        time.sleep(0.03)


@app.get("/stream/lateral")
def stream_lateral():
    estado = get_estado()
    return StreamingResponse(_mjpeg(estado.jpeg_lateral), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/stream/superior")
def stream_superior():
    estado = get_estado()
    return StreamingResponse(_mjpeg(estado.jpeg_superior), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/status")
def status():
    return get_estado().status()


@app.get("/api/historico")
def historico(limite: int = 20):
    return get_estado().historico(limite)


@app.get("/api/config")
def obter_config():
    return get_estado().configuracao_publica()


class MedicaoRequest(BaseModel):
    # Opcional. Ecoado de volta e lembrado como "boi no tronco" para a
    # captura automática (ver web/state.py).
    animal_id: str | None = None


@app.post("/api/medir", dependencies=[Depends(exigir_token)])
def medir(req: MedicaoRequest = MedicaoRequest()):
    """Estima o peso agora, a partir dos frames mais recentes das câmeras.
    Não grava no CSV de dataset (ver /api/capturar para isso). Pensado para
    o app chamar sob demanda — funciona igual rodando na nuvem (VPS) ou
    numa rede local (notebook no curral), só muda o IP/endpoint que o app
    chama."""
    resultado = get_estado().medir_peso(req.animal_id)
    if resultado is None:
        raise HTTPException(
            status_code=422,
            detail="Não foi possível segmentar/medir o animal nas duas câmeras agora. Tente de novo.",
        )
    if req.animal_id:
        resultado["animal_id"] = req.animal_id
    return resultado


class CapturaRequest(BaseModel):
    # Peso de balança e/ou medidas de fita: sem balança, dá para coletar só a
    # fita (treina as medidas; o peso continua vindo da fórmula).
    peso_real_kg: float | None = Field(default=None, ge=PESO_MIN_KG, le=PESO_MAX_KG)
    perimetro_toracico_cm: float | None = Field(default=None, ge=PERIMETRO_MIN_CM, le=PERIMETRO_MAX_CM)
    comprimento_cm: float | None = Field(default=None, ge=COMPRIMENTO_MIN_CM, le=COMPRIMENTO_MAX_CM)
    # Enviados pelo app DatumAgro na pesagem no tronco.
    animal_id: str | None = None
    raca: str | None = None
    sexo: str | None = None
    origem_peso: str = "PAINEL"


@app.post("/api/capturar", dependencies=[Depends(exigir_token)])
def capturar(req: CapturaRequest):
    if req.peso_real_kg is None and req.perimetro_toracico_cm is None and req.comprimento_cm is None:
        raise HTTPException(
            status_code=400,
            detail="Informe o peso da balança ou as medidas da fita (perímetro/comprimento).",
        )
    origem = req.origem_peso.upper() if req.peso_real_kg is not None else ""
    if req.peso_real_kg is not None and origem not in ORIGENS_ACEITAS:
        raise HTTPException(
            status_code=400,
            detail=f"Peso de origem {origem} não serve de gabarito: só peso de balança.",
        )
    meta = {
        "animal_id": req.animal_id, "raca": req.raca, "sexo": req.sexo, "origem_peso": origem,
        "perimetro_toracico_fita_cm": req.perimetro_toracico_cm,
        "comprimento_fita_cm": req.comprimento_cm,
        "origem_amostra": "MANUAL",
    }
    try:
        resultado = get_estado().capturar(req.peso_real_kg, meta)
    except CapturaRecusada as e:
        raise HTTPException(status_code=409, detail=str(e))
    if resultado is None:
        raise HTTPException(
            status_code=422,
            detail="Não foi possível segmentar/medir o animal nas duas câmeras. Tente de novo.",
        )
    return resultado


class CalibracaoRequest(BaseModel):
    view: str
    pontos: list[tuple[float, float]]  # [sup-esq, sup-dir, inf-dir, inf-esq], em px da resolução original
    largura_real_cm: float
    altura_real_cm: float


@app.post("/api/calibrar", dependencies=[Depends(exigir_token)])
def calibrar(req: CalibracaoRequest):
    if req.view not in ("lateral", "superior"):
        raise HTTPException(status_code=400, detail="view precisa ser 'lateral' ou 'superior'")

    resultado = calcular_cm_por_px(req.pontos, req.largura_real_cm, req.altura_real_cm)
    if resultado is None:
        raise HTTPException(
            status_code=422,
            detail="Pontos inválidos (distância perto de zero/negativa — confira a ordem dos cliques).",
        )

    cm_per_px_x, cm_per_px_y = resultado
    get_estado().atualizar_calibracao(req.view, cm_per_px_x, cm_per_px_y)
    return {"cm_per_px_x": round(cm_per_px_x, 5), "cm_per_px_y": round(cm_per_px_y, 5)}


class CamerasRequest(BaseModel):
    lateral_host: str | None = None
    lateral_user: str | None = None
    lateral_pass: str | None = None
    superior_host: str | None = None
    superior_user: str | None = None
    superior_pass: str | None = None


@app.post("/api/cameras", dependencies=[Depends(exigir_token)])
def atualizar_cameras(req: CamerasRequest):
    campos = {
        "CAM_LATERAL_HOST": req.lateral_host,
        "CAM_LATERAL_USER": req.lateral_user,
        "CAM_LATERAL_PASS": req.lateral_pass,
        "CAM_SUPERIOR_HOST": req.superior_host,
        "CAM_SUPERIOR_USER": req.superior_user,
        "CAM_SUPERIOR_PASS": req.superior_pass,
    }
    updates = {k: v for k, v in campos.items() if v}  # ignora vazios: mantém valor atual
    if not updates:
        raise HTTPException(status_code=400, detail="Nenhum campo preenchido.")

    get_estado().reconectar_cameras(updates)
    return {"ok": True, "campos_atualizados": list(updates.keys())}


class AnimalAtualRequest(BaseModel):
    animal_id: str = Field(min_length=1, max_length=64)


@app.post("/api/animal_atual", dependencies=[Depends(exigir_token)])
def animal_atual(req: AnimalAtualRequest):
    """Informa o brinco do boi que entrou no tronco (painel ou leitor RFID)."""
    get_estado().lembrar_animal(req.animal_id)
    return {"ok": True}


@app.get("/api/servidor")
def servidor_treino():
    """Situação do envio ao servidor de treino e da versão do modelo."""
    return get_estado().status_servidor()
