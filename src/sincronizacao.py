"""Sincroniza o notebook do curral com o servidor de treino.

A cada `intervalo_s`:
  1. envia as amostras ainda não enviadas (fotos + medidas);
  2. baixa o modelo aprovado se o servidor tiver versão nova, confere o
     sha256 e troca os arquivos em models/ de uma vez;
  3. guarda o resumo do servidor para o painel mostrar.

Sem internet, cada ciclo falha em silêncio e tenta de novo depois: nada se
perde, porque a amostra só sai da fila quando o servidor confirma.
"""
import csv
import hashlib
import json
import threading
import time
from pathlib import Path

import requests

_ENVIOS_POR_CICLO = 200
_TIMEOUT_S = 30


class Sincronizador:
    def __init__(self, url: str, token: str, csv_path: Path, imagens_dir: Path,
                 destinos_modelo: dict[str, Path], ao_atualizar_modelo=None,
                 intervalo_s: float = 300, enviados_path: Path | None = None):
        self.url = url.rstrip("/")
        self.csv_path = Path(csv_path)
        self.imagens_dir = Path(imagens_dir)
        # nome do arquivo no servidor -> caminho local (o do config.yaml)
        self.destinos_modelo = {k: Path(v) for k, v in destinos_modelo.items()}
        self.ao_atualizar_modelo = ao_atualizar_modelo
        self.intervalo_s = intervalo_s
        self.enviados_path = Path(enviados_path or self.csv_path.parent / "enviados.txt")
        self.versao_path = next(iter(self.destinos_modelo.values())).parent / "versao_servidor.json"
        self.sessao = requests.Session()
        self.sessao.headers["Authorization"] = f"Bearer {token}"
        self.status = {"online": None, "pendentes": None, "ultimo_ciclo": None, "erro": None, "servidor": None}
        self._thread = None
        self._parar = threading.Event()

    # ---------- envio ----------
    def _enviados(self) -> set[str]:
        if not self.enviados_path.exists():
            return set()
        return set(self.enviados_path.read_text(encoding="utf-8").split())

    def pendentes(self) -> list[dict]:
        if not self.csv_path.exists():
            return []
        enviados = self._enviados()
        with open(self.csv_path, newline="", encoding="utf-8") as f:
            return [l for l in csv.DictReader(f) if l.get("amostra_id") and l["amostra_id"] not in enviados]

    def enviar_pendentes(self) -> int:
        enviadas = 0
        for linha in self.pendentes()[:_ENVIOS_POR_CICLO]:
            lat = self.imagens_dir / linha["arquivo_lateral"]
            sup = self.imagens_dir / linha["arquivo_superior"]
            if not (lat.exists() and sup.exists()):
                continue  # foto apagada à mão: não há o que enviar
            with open(lat, "rb") as fl, open(sup, "rb") as fs:
                r = self.sessao.post(
                    f"{self.url}/api/amostras",
                    data={"dados": json.dumps(linha)},
                    files={"lateral": (lat.name, fl, "image/jpeg"), "superior": (sup.name, fs, "image/jpeg")},
                    timeout=_TIMEOUT_S,
                )
            if r.status_code != 200:
                # 4xx: a amostra tem defeito e nunca vai passar; 5xx: tenta no próximo ciclo.
                if 400 <= r.status_code < 500 and r.status_code not in (401, 408, 429):
                    self._marcar_enviada(linha["amostra_id"])
                    continue
                r.raise_for_status()
            self._marcar_enviada(linha["amostra_id"])
            enviadas += 1
        return enviadas

    def _marcar_enviada(self, amostra_id: str):
        self.enviados_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.enviados_path, "a", encoding="utf-8") as f:
            f.write(amostra_id + "\n")

    # ---------- modelo ----------
    def versao_local(self) -> str | None:
        if not self.versao_path.exists():
            return None
        return json.loads(self.versao_path.read_text(encoding="utf-8")).get("versao")

    def atualizar_modelo(self) -> str | None:
        """Devolve a versão nova instalada, ou None se nada mudou."""
        r = self.sessao.get(f"{self.url}/api/modelo", timeout=_TIMEOUT_S)
        if r.status_code == 404:
            return None  # servidor ainda sem modelo aprovado
        r.raise_for_status()
        publicado = r.json()
        versao = publicado["versao"]
        if versao == self.versao_local():
            return None

        baixados = {}
        for nome, sha in publicado["arquivos"].items():
            if nome not in self.destinos_modelo:
                continue
            arq = self.sessao.get(f"{self.url}/api/modelo/{versao}/{nome}", timeout=_TIMEOUT_S)
            arq.raise_for_status()
            if hashlib.sha256(arq.content).hexdigest() != sha:
                raise ValueError(f"{nome} da versão {versao} chegou corrompido")
            baixados[nome] = arq.content
        # Só troca depois de baixar e conferir tudo: nunca fica meio modelo.
        for nome, conteudo in baixados.items():
            destino = self.destinos_modelo[nome]
            destino.parent.mkdir(parents=True, exist_ok=True)
            tmp = destino.with_suffix(".baixando")
            tmp.write_bytes(conteudo)
            tmp.replace(destino)
        self.versao_path.write_text(json.dumps(publicado, indent=2), encoding="utf-8")
        if self.ao_atualizar_modelo:
            self.ao_atualizar_modelo()
        return versao

    # ---------- ciclo ----------
    def ciclo(self) -> dict:
        try:
            enviadas = self.enviar_pendentes()
            nova = self.atualizar_modelo()
            resumo = self.sessao.get(f"{self.url}/api/status", params={"ciclos": 3}, timeout=_TIMEOUT_S)
            resumo.raise_for_status()
            self.status.update(online=True, erro=None, servidor=resumo.json(),
                               enviadas_no_ciclo=enviadas, modelo_instalado=nova)
        except (requests.RequestException, ValueError) as e:
            self.status.update(online=False, erro=str(e)[:200])
        self.status.update(pendentes=len(self.pendentes()), ultimo_ciclo=time.strftime("%Y-%m-%d %H:%M:%S"),
                           versao_local=self.versao_local())
        return dict(self.status)

    def iniciar(self):
        def _loop():
            while not self._parar.is_set():
                self.ciclo()
                self._parar.wait(self.intervalo_s)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()
        return self

    def parar(self):
        self._parar.set()
