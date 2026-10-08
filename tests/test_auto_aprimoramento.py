"""Auto-aprimoramento: captura automática, envio ao servidor, vínculo com a
balança, retreino com promoção só quando melhora, e modelo de volta ao
notebook.

Rodar: python -m unittest discover -s tests -t .
"""
import hashlib
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src import dataset
from src.retreino import rotular, retreinar
from src.train import FEATURE_COLUMNS

CALIB = {"cm_per_px_x": 0.5, "cm_per_px_y": 0.5}
T0 = 1_790_000_000_000  # ms
DIA = 86_400_000


def _amostra(animal, ts, peso=None, origem="", escala=1.0, **extra):
    base = dict(zip(FEATURE_COLUMNS, [150, 130, 16000, 50, 150, 6000]))
    return {**{k: v * escala for k, v in base.items()}, "timestamp": ts, "animal_id": animal,
            "peso_real_kg": peso, "origem_peso": origem, **extra}


class RotularTest(unittest.TestCase):
    def test_passagem_ganha_peso_da_balanca_do_mesmo_brinco_na_janela(self):
        df = rotular(pd.DataFrame([
            _amostra("BOI-1", T0),                                  # câmera, sem peso
            _amostra("BOI-1", T0 + DIA, 480, "BALANCA"),            # balança no dia seguinte
            _amostra("BOI-1", T0 + 10 * DIA),                       # longe demais
            _amostra("BOI-2", T0),                                  # outro boi
            _amostra("", T0),                                       # sem brinco
        ]))
        self.assertEqual(list(df["rotulo"]), ["vinculado", "balanca", "", "", ""])
        self.assertEqual(df.loc[0, "peso_real_kg"], 480)

    def test_usa_a_pesagem_mais_proxima_e_a_tabela_de_pesagens(self):
        pesagens = pd.DataFrame([
            {"animal_id": "BOI-1", "data": "2026-09-21", "peso_kg": 400},
            {"animal_id": "BOI-1", "data": "2026-09-23", "peso_kg": 410},
        ])
        ts = int(pd.Timestamp("2026-09-23 10:00").value // 1_000_000)
        df = rotular(pd.DataFrame([_amostra("BOI-1", ts)]), pesagens)
        self.assertEqual(df.loc[0, "peso_real_kg"], 410)

    def test_peso_da_camera_nunca_vira_gabarito(self):
        df = rotular(pd.DataFrame([
            _amostra("BOI-1", T0),
            _amostra("BOI-1", T0 + 1000, 999, "CAMERA"),
        ]))
        self.assertEqual(list(df["rotulo"]), ["", ""])


def _rebanho(n_animais, seed=0, ruido_kg=5.0):
    """Bois sintéticos: o peso real depende das medidas de um jeito que a
    fórmula não captura (ela erra), mas o modelo consegue aprender."""
    rng = np.random.default_rng(seed)
    linhas = []
    for i in range(n_animais):
        escala = rng.uniform(0.8, 1.2)
        peso = 450 * escala ** 2.2 + rng.normal(0, ruido_kg)
        brinco = f"BOI-{seed}-{i}"
        linhas.append(_amostra(brinco, T0, escala=escala, amostra_id=os.urandom(16).hex()))
        linhas.append(_amostra(brinco, T0 + DIA, peso, "BALANCA", escala=escala * 1.01,
                               amostra_id=os.urandom(16).hex()))
    return pd.DataFrame(linhas)


class RetreinarTest(unittest.TestCase):
    def setUp(self):
        self.dados = Path(tempfile.mkdtemp())
        self.modelos = self.dados / "modelos"

    def _gravar(self, df):
        df.reindex(columns=dataset.CSV_COLUMNS).to_csv(self.dados / "amostras.csv", index=False)

    def test_poucos_bois_nao_publica(self):
        self._gravar(_rebanho(3))
        r = retreinar(self.dados, self.modelos)
        self.assertIn("aguardando", r["modelo"])
        self.assertFalse((self.modelos / "atual.json").exists())

    def test_publica_quando_bate_a_formula_e_nao_retreina_sem_novidade(self):
        self._gravar(_rebanho(40))
        r = retreinar(self.dados, self.modelos)
        self.assertEqual(r["resultado"], "publicada_v0001", r)
        self.assertEqual(r["n_vinculadas"], 40)  # as passagens da véspera ganharam peso
        atual = json.loads((self.modelos / "atual.json").read_text())
        arq = self.modelos / "v0001" / "modelo_peso_boi.json"
        self.assertEqual(atual["arquivos"]["modelo_peso_boi.json"], hashlib.sha256(arq.read_bytes()).hexdigest())
        self.assertLess(atual["metricas"]["mae_kg"], r["erro_formula"]["mae_kg"])

        self.assertEqual(retreinar(self.dados, self.modelos)["resultado"], "nada_novo")

    def test_versao_que_piora_nao_substitui(self):
        self._gravar(_rebanho(40, ruido_kg=2))
        retreinar(self.dados, self.modelos)
        # Chegam muitos bois com peso trocado/errado: o erro sobe.
        ruins = _rebanho(40, seed=1, ruido_kg=2)
        ruins["peso_real_kg"] = ruins["peso_real_kg"].sample(frac=1, random_state=3).to_numpy()
        self._gravar(pd.concat([_rebanho(40, ruido_kg=2), ruins]))
        r = retreinar(self.dados, self.modelos)
        self.assertTrue(r["modelo"].startswith("reprovado"), r)
        self.assertEqual(json.loads((self.modelos / "atual.json").read_text())["versao"], "v0001")


class ServidorTest(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        import servidor.app as srv

        self.tmp = Path(tempfile.mkdtemp())
        self.patches = [
            mock.patch.object(srv, "DADOS_DIR", self.tmp),
            mock.patch.object(srv, "MODELOS_DIR", self.tmp / "modelos"),
            mock.patch.object(srv, "AMOSTRAS_CSV", self.tmp / "amostras.csv"),
            mock.patch.object(srv, "PESAGENS_CSV", self.tmp / "pesagens.csv"),
            mock.patch.object(srv, "IMAGENS_DIR", self.tmp / "imagens"),
            mock.patch.object(srv, "_ids_recebidos", None),
            mock.patch.dict(os.environ, {"PESOBOI_SERVIDOR_TOKEN": "tk"}),
        ]
        for p in self.patches:
            p.start()
        self.srv = srv
        self.api = TestClient(srv.app, headers={"Authorization": "Bearer tk"})

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def _enviar(self, amostra_id, foto=b"\xff\xd8jpeg", **extra):
        linha = {**_amostra("BOI-1", T0), "amostra_id": amostra_id, **extra}
        return self.api.post("/api/amostras", data={"dados": json.dumps(linha)},
                             files={"lateral": ("l.jpg", foto), "superior": ("s.jpg", foto)})

    def test_recebe_uma_vez_mesmo_reenviando(self):
        aid = "a" * 32
        self.assertEqual(self._enviar(aid).json()["duplicada"], False)
        self.assertEqual(self._enviar(aid).json()["duplicada"], True)
        self.assertEqual(len(pd.read_csv(self.tmp / "amostras.csv")), 1)
        self.assertTrue((self.tmp / "imagens" / f"{aid}_lateral.jpg").exists())

    def test_recusa_id_que_poderia_virar_caminho_e_arquivo_que_nao_e_foto(self):
        self.assertEqual(self._enviar("../../etc/passwd").status_code, 400)
        self.assertEqual(self._enviar("b" * 32, foto=b"<html>").status_code, 400)
        self.assertEqual(self._enviar("c" * 32, comp_lateral_cm="x").status_code, 400)

    def test_sem_token_recusa(self):
        from fastapi.testclient import TestClient

        r = TestClient(self.srv.app).get("/api/status")
        self.assertEqual(r.status_code, 401)

    def test_pesagens_sem_duplicar_e_so_balanca(self):
        p = [{"animal_id": "BOI-1", "data": "2026-09-23", "peso_kg": 410}]
        self.assertEqual(self.api.post("/api/pesagens", json=p * 2).json()["novas"], 1)
        self.assertEqual(self.api.post("/api/pesagens", json=p).json()["novas"], 0)
        r = self.api.post("/api/pesagens", json=[{**p[0], "origem": "CAMERA"}])
        self.assertEqual(r.status_code, 400)

    def test_modelo_so_aparece_depois_de_aprovado_e_nao_serve_outros_arquivos(self):
        self.assertEqual(self.api.get("/api/modelo").status_code, 404)
        self.assertEqual(self.api.get("/api/modelo/v0001/..%2F..%2Famostras.csv").status_code, 404)


class CicloCompletoTest(unittest.TestCase):
    """Notebook grava -> envia -> servidor retreina -> notebook baixa e usa."""

    def test_ida_e_volta(self):
        from fastapi.testclient import TestClient

        import servidor.app as srv
        from src.predictor import WeightPredictor
        from src.sincronizacao import Sincronizador

        servidor_dir = Path(tempfile.mkdtemp())
        notebook = Path(tempfile.mkdtemp())
        with mock.patch.object(srv, "DADOS_DIR", servidor_dir), \
                mock.patch.object(srv, "MODELOS_DIR", servidor_dir / "modelos"), \
                mock.patch.object(srv, "AMOSTRAS_CSV", servidor_dir / "amostras.csv"), \
                mock.patch.object(srv, "IMAGENS_DIR", servidor_dir / "imagens"), \
                mock.patch.object(srv, "_ids_recebidos", None), \
                mock.patch.dict(os.environ, {"PESOBOI_SERVIDOR_TOKEN": "tk"}):
            # Amostras do notebook (fotos de verdade em disco).
            import cv2

            (notebook / "imagens").mkdir()
            df = _rebanho(30)
            df["arquivo_lateral"] = [f"{i}_l.jpg" for i in range(len(df))]
            df["arquivo_superior"] = [f"{i}_s.jpg" for i in range(len(df))]
            for nome in list(df["arquivo_lateral"]) + list(df["arquivo_superior"]):
                cv2.imwrite(str(notebook / "imagens" / nome), np.zeros((20, 20, 3), np.uint8))
            df.reindex(columns=dataset.CSV_COLUMNS).to_csv(notebook / "dataset.csv", index=False)

            destino = notebook / "models" / "modelo_peso_boi.json"
            recarregou = threading.Event()
            sync = Sincronizador("http://teste", "tk", notebook / "dataset.csv", notebook / "imagens",
                                 {"modelo_peso_boi.json": destino}, ao_atualizar_modelo=recarregou.set)
            sync.sessao = TestClient(srv.app, base_url="http://teste", headers={"Authorization": "Bearer tk"})

            self.assertEqual(sync.atualizar_modelo(), None)  # servidor ainda sem modelo
            self.assertEqual(sync.enviar_pendentes(), 60)
            self.assertEqual(sync.pendentes(), [])
            self.assertEqual(sync.enviar_pendentes(), 0)  # nada reenviado

            r = retreinar(servidor_dir, servidor_dir / "modelos")
            self.assertEqual(r["resultado"], "publicada_v0001", r)

            self.assertEqual(sync.atualizar_modelo(), "v0001")
            self.assertTrue(recarregou.is_set())
            self.assertEqual(WeightPredictor(str(destino)).metodo, "modelo_treinado")
            self.assertEqual(sync.atualizar_modelo(), None)  # já está na versão


class CapturaAutomaticaTest(unittest.TestCase):
    """Uma amostra por passagem, com o brinco certo."""

    def _estado(self):
        from web.state import PainelState

        e = object.__new__(PainelState)
        e.config = {"calibration": {"lateral": CALIB, "superior": CALIB}}
        e.segmenter = mock.Mock()
        e.segmenter.segment.side_effect = lambda f: _mascara(f)
        e.predictor = mock.Mock(metodo="formula_schaeffer_aproximada")
        e.predictor.predizer.return_value = 400.0
        e.imagens_dir = Path(tempfile.mkdtemp())
        e.csv_path = e.imagens_dir / "dataset.csv"
        e._auto_intervalo_s = 0
        e._validade_brinco_s = 300
        e._passagem_capturada = False
        e._ultima_auto = 0.0
        e._quadros_sem_animal = 0
        e._movimento_desde = None
        e._animal_atual = None
        e._ultima_captura_em = 0.0
        return e

    def _quadro(self, e, tem_animal=True, estavel=True):
        from src.features import medir_vista

        frame = np.zeros((200, 300, 3), np.uint8)
        m = medir_vista(_mascara(frame), 0.5, 0.5) if tem_animal else None
        e._talvez_capturar_auto(frame, frame, m, m, estavel)

    def _linhas(self, e):
        return pd.read_csv(e.csv_path, dtype={"animal_id": str}) if e.csv_path.exists() else pd.DataFrame()

    def test_uma_por_passagem_e_brinco_nao_passa_para_o_proximo(self):
        e = self._estado()
        e.lembrar_animal("BOI-7")
        for _ in range(5):
            self._quadro(e)  # boi parado: só a primeira grava
        self.assertEqual(len(self._linhas(e)), 1)
        for _ in range(15):
            self._quadro(e, tem_animal=False)  # saiu do tronco
        self._quadro(e)  # próximo boi, sem brinco informado
        linhas = self._linhas(e)
        self.assertEqual(list(linhas["animal_id"].fillna("")), ["BOI-7", ""])
        self.assertEqual(list(linhas["origem_amostra"]), ["AUTO", "AUTO"])
        self.assertEqual(linhas["peso_estimado_kg"].iloc[0], 400.0)
        self.assertTrue(linhas["peso_real_kg"].isna().all())  # estimativa nunca vira gabarito

    def test_sem_calibrar_nao_grava(self):
        e = self._estado()
        e.config = {"calibration": {"lateral": {"cm_per_px_x": 0.25, "cm_per_px_y": 0.25},
                                    "superior": CALIB}}
        self._quadro(e)
        self.assertFalse(e.csv_path.exists())


def _mascara(frame):
    m = np.zeros(frame.shape[:2], np.uint8)
    m[50:150, 50:250] = 255
    return m


class MigracaoCsvTest(unittest.TestCase):
    def test_csv_da_versao_anterior_ganha_colunas_e_ids_sem_perder_linhas(self):
        tmp = Path(tempfile.mkdtemp()) / "d.csv"
        antigas = dataset.CSV_COLUMNS[: dataset.CSV_COLUMNS.index("amostra_id")]
        pd.DataFrame([{c: 1 for c in antigas}] * 2).to_csv(tmp, index=False)
        dataset.garantir_csv(tmp)
        df = pd.read_csv(tmp)
        self.assertEqual(list(df.columns), dataset.CSV_COLUMNS)
        self.assertEqual(df["amostra_id"].nunique(), 2)


if __name__ == "__main__":
    unittest.main()
