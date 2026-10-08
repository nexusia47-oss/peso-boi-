"""Auto-aprimoramento: retreina com tudo o que as câmeras já viram e só troca
o modelo em uso quando o novo erra menos.

Uso (no servidor, pelo timer do systemd):
    python -m servidor.retreinar

Cada passagem de boi pelo tronco vira uma amostra (fotos + medidas). Uma
amostra só ensina alguma coisa quando tem o peso verdadeiro do animal:
  - na hora, quando o app manda o peso da balança (origem BALANCA/RFID/PAINEL);
  - depois, quando o mesmo brinco é pesado na balança em até JANELA_DIAS dias
    antes ou depois (rotular()). O boi ganha ~0,5-1 kg/dia, então o erro
    dessa ligação fica em poucos quilos.
O peso que a própria câmera estimou NUNCA vira gabarito: o modelo aprenderia
os próprios erros.

O erro é medido por validação cruzada por animal (cada boi fica inteiro fora
do treino em uma das rodadas) e comparado com a fórmula de Schaeffer nos
mesmos bois. A versão nova é promovida se: erra menos que a fórmula e não
piora mais que TOLERANCIA_PIORA em relação à versão em uso.
"""
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.dataset import ORIGENS_ACEITAS
from src.heuristic_weight import estimar_peso_schaeffer
from src.train import FEATURE_COLUMNS, MIN_ANIMAIS, TARGET_COLUMN, _novo_modelo, medir_erro, preparar
from src import train_morfometria

JANELA_DIAS = 3
# A estimativa da versão anterior veio de outros (e menos) bois; aceita uma
# pequena variação para não travar a evolução por ruído da medida.
TOLERANCIA_PIORA = 0.10

ARQ_MODELO = "modelo_peso_boi.json"
ARQ_CORRECAO = "correcao_medidas.json"


def rotular(amostras: pd.DataFrame, pesagens: pd.DataFrame | None = None,
            janela_dias: float = JANELA_DIAS) -> pd.DataFrame:
    """Dá peso de balança às amostras sem peso, pelo brinco e pela data.

    Pesagens válidas = amostras que já vieram com peso de balança + a tabela
    `pesagens` (colunas animal_id, data, peso_kg; data ISO). Para cada amostra
    sem peso e com brinco, usa a pesagem do mesmo brinco mais próxima no
    tempo, se estiver dentro da janela. Marca a coluna `rotulo` com
    'balanca' (veio com peso), 'vinculado' (ganhou agora) ou ''."""
    df = amostras.copy()
    for col in ("animal_id", "origem_peso"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    df["_quando"] = pd.to_datetime(pd.to_numeric(df["timestamp"], errors="coerce"), unit="ms")
    peso = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    com_peso = peso.notna() & df["origem_peso"].str.upper().isin(ORIGENS_ACEITAS)
    df["rotulo"] = np.where(com_peso, "balanca", "")

    referencias = [pd.DataFrame({
        "animal_id": df.loc[com_peso, "animal_id"],
        "_quando": df.loc[com_peso, "_quando"],
        "peso": peso[com_peso],
    })]
    if pesagens is not None and len(pesagens):
        referencias.append(pd.DataFrame({
            "animal_id": pesagens["animal_id"].fillna("").astype(str),
            "_quando": pd.to_datetime(pesagens["data"], errors="coerce"),
            "peso": pd.to_numeric(pesagens["peso_kg"], errors="coerce"),
        }))
    ref = pd.concat(referencias, ignore_index=True).dropna()
    ref = ref[ref["animal_id"] != ""]

    janela = pd.Timedelta(days=janela_dias)
    sem_peso = df.index[~com_peso & (df["animal_id"] != "") & df["_quando"].notna()]
    por_animal = {a: g for a, g in ref.groupby("animal_id")}
    for i in sem_peso:
        candidatos = por_animal.get(df.at[i, "animal_id"])
        if candidatos is None:
            continue
        distancia = (candidatos["_quando"] - df.at[i, "_quando"]).abs()
        j = distancia.idxmin()
        if distancia[j] <= janela:
            df.at[i, TARGET_COLUMN] = candidatos.at[j, "peso"]
            df.at[i, "origem_peso"] = "BALANCA"
            df.at[i, "rotulo"] = "vinculado"
    return df.drop(columns="_quando")


def avaliar_cv(df: pd.DataFrame, correcao: dict | None = None):
    """Validação cruzada por animal. df já passou por preparar().
    Devolve (erro_modelo, erro_schaeffer) no formato de medir_erro()."""
    n_animais = df["grupo"].nunique()
    previsto = np.zeros(len(df))
    for treino, teste in GroupKFold(n_splits=min(5, n_animais)).split(df, groups=df["grupo"]):
        modelo = _novo_modelo().fit(df.iloc[treino][FEATURE_COLUMNS], df.iloc[treino][TARGET_COLUMN])
        previsto[teste] = modelo.predict(df.iloc[teste][FEATURE_COLUMNS])
    schaeffer = [estimar_peso_schaeffer(r, correcao) for r in df[FEATURE_COLUMNS].to_dict("records")]
    return medir_erro(df[TARGET_COLUMN], previsto), medir_erro(df[TARGET_COLUMN], schaeffer)


def treinar_correcao(amostras: pd.DataFrame) -> dict:
    """Correção das medidas pela fita (ver src/train_morfometria.py). Só entram
    as medidas em que a correção errou menos que a imagem crua."""
    df = train_morfometria.preparar(amostras)
    correcao = {}
    for medida in train_morfometria.MEDIDAS:
        r = train_morfometria.avaliar(df, medida)
        if r is not None and r["erro_medio_cm"] < r["erro_sem_correcao_cm"]:
            correcao[medida] = r
    return correcao


def _ler_csv(caminho: Path) -> pd.DataFrame | None:
    if not caminho.exists():
        return None
    # on_bad_lines: o servidor pode estar gravando a última linha agora.
    return pd.read_csv(caminho, on_bad_lines="skip", dtype={"animal_id": str})


def _sha256(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def versao_atual(modelos_dir: Path) -> dict | None:
    caminho = modelos_dir / "atual.json"
    return json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else None


def _impressao(df_rotulado: pd.DataFrame, n_amostras: int) -> str:
    """Muda quando chega amostra nova ou um peso novo é vinculado: evita
    retreinar à toa a cada execução do timer."""
    rotulados = df_rotulado[df_rotulado["rotulo"] != ""]
    base = f"{n_amostras}|{len(rotulados)}|{rotulados[TARGET_COLUMN].sum():.1f}"
    return hashlib.sha256(base.encode()).hexdigest()[:16]


def retreinar(dados_dir: Path, modelos_dir: Path, forcar: bool = False) -> dict:
    """Um ciclo completo. Devolve o resumo gravado em historico.jsonl."""
    dados_dir, modelos_dir = Path(dados_dir), Path(modelos_dir)
    modelos_dir.mkdir(parents=True, exist_ok=True)
    resumo = {"quando": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    amostras = _ler_csv(dados_dir / "amostras.csv")
    if amostras is None or amostras.empty:
        resumo["resultado"] = "sem_amostras"
        return _registrar(modelos_dir, resumo)

    rotulado = rotular(amostras, _ler_csv(dados_dir / "pesagens.csv"))
    resumo.update(
        n_amostras=int(len(rotulado)),
        n_com_peso=int((rotulado["rotulo"] != "").sum()),
        n_vinculadas=int((rotulado["rotulo"] == "vinculado").sum()),
    )
    impressao = _impressao(rotulado, len(rotulado))
    estado_path = modelos_dir / "ultimo_ciclo.json"
    if not forcar and estado_path.exists() and json.loads(estado_path.read_text())["impressao"] == impressao:
        resumo["resultado"] = "nada_novo"
        return resumo  # não polui o histórico
    estado_path.write_text(json.dumps({"impressao": impressao}), encoding="utf-8")

    atual = versao_atual(modelos_dir)
    pasta_atual = modelos_dir / atual["versao"] if atual else None

    correcao = treinar_correcao(rotulado)
    correcao_mudou = bool(correcao) and (
        pasta_atual is None or not (pasta_atual / ARQ_CORRECAO).exists()
        or json.loads((pasta_atual / ARQ_CORRECAO).read_text()) != correcao
    )
    resumo["correcao_medidas"] = {k: round(v["erro_medio_cm"], 1) for k, v in correcao.items()}

    df = preparar(rotulado)
    n_animais = int(df["grupo"].nunique())
    resumo["n_animais_com_peso"] = n_animais
    modelo_novo = None
    if n_animais < MIN_ANIMAIS:
        resumo["modelo"] = f"aguardando: {n_animais} de {MIN_ANIMAIS} animais com peso de balança"
    else:
        erro_modelo, erro_schaeffer = avaliar_cv(df, correcao or None)
        resumo["erro_modelo"] = _arred(erro_modelo)
        resumo["erro_formula"] = _arred(erro_schaeffer)
        mae_anterior = (atual or {}).get("metricas", {}).get("mae_kg")
        if erro_modelo["mae_kg"] >= erro_schaeffer["mae_kg"]:
            resumo["modelo"] = "reprovado: não erra menos que a fórmula"
        elif mae_anterior is not None and erro_modelo["mae_kg"] > mae_anterior * (1 + TOLERANCIA_PIORA):
            resumo["modelo"] = f"reprovado: piorou (erro {erro_modelo['mae_kg']:.1f} kg contra {mae_anterior:.1f} kg da versão em uso)"
        else:
            modelo_novo = _novo_modelo().fit(df[FEATURE_COLUMNS], df[TARGET_COLUMN])
            resumo["modelo"] = "aprovado"

    if modelo_novo is None and not correcao_mudou:
        resumo["resultado"] = "mantida_versao_atual"
        return _registrar(modelos_dir, resumo)

    numero = int(atual["versao"].lstrip("v")) + 1 if atual else 1
    versao = f"v{numero:04d}"
    pasta = modelos_dir / versao
    pasta.mkdir()
    if modelo_novo is not None:
        modelo_novo.save_model(str(pasta / ARQ_MODELO))
        metricas = {**_arred(erro_modelo), "n_animais": n_animais, "n_amostras": int(len(df))}
    else:
        # Só a correção mudou: mantém o modelo (e as métricas) da versão em uso.
        metricas = (atual or {}).get("metricas", {})
        if pasta_atual is not None and (pasta_atual / ARQ_MODELO).exists():
            shutil.copy2(pasta_atual / ARQ_MODELO, pasta / ARQ_MODELO)
    if correcao:
        (pasta / ARQ_CORRECAO).write_text(json.dumps(correcao, indent=2), encoding="utf-8")
    elif pasta_atual is not None and (pasta_atual / ARQ_CORRECAO).exists():
        shutil.copy2(pasta_atual / ARQ_CORRECAO, pasta / ARQ_CORRECAO)

    publicado = {
        "versao": versao,
        "criado_em": resumo["quando"],
        "metricas": metricas,
        "arquivos": {p.name: _sha256(p) for p in sorted(pasta.glob("*.json"))},
    }
    (pasta / "metricas.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp = modelos_dir / "atual.json.tmp"
    tmp.write_text(json.dumps(publicado, indent=2), encoding="utf-8")
    tmp.replace(modelos_dir / "atual.json")  # troca atômica: o notebook nunca lê meio arquivo
    resumo["resultado"] = f"publicada_{versao}"
    return _registrar(modelos_dir, resumo)


def _arred(erro: dict) -> dict:
    return {k: round(v, 1) for k, v in erro.items()}


def _registrar(modelos_dir: Path, resumo: dict) -> dict:
    with open(modelos_dir / "historico.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(resumo, ensure_ascii=False) + "\n")
    return resumo
