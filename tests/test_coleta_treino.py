"""Coleta de amostras de treino e treino do regressor.

Rodar: .venv/bin/python -m unittest discover -s tests
"""
import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import dataset  # noqa: E402
from src.train import FEATURE_COLUMNS, avaliar, preparar  # noqa: E402
from web.state import CapturaRecusada  # noqa: E402

CALIB = {"cm_per_px_x": 0.5, "cm_per_px_y": 0.5}


class SegmenterFalso:
    """Máscara retangular fixa: 200x100 px = 100x50 cm com 0,5 cm/px."""

    def segment(self, frame):
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        mask[50:150, 50:250] = 255
        return mask


class DatasetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.csv = self.tmp / "dataset.csv"

    def test_cabecalho_antigo_vai_para_arquivo_separado(self):
        self.csv.write_text("timestamp,peso_real_kg\n1,75.5\n", encoding="utf-8")
        dataset.garantir_csv(self.csv)
        with open(self.csv, encoding="utf-8") as f:
            self.assertEqual(next(csv.reader(f)), dataset.CSV_COLUMNS)
        antigos = list(self.tmp.glob("dataset.antigo-*.csv"))
        self.assertEqual(len(antigos), 1)
        self.assertIn("75.5", antigos[0].read_text(encoding="utf-8"))

    def test_amostra_grava_animal_origem_e_calibracao(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        meta = {"animal_id": "BOI-001", "raca": "NELORE", "sexo": "M", "origem_peso": "BALANCA"}
        r = dataset.capturar_amostra(frame, frame, SegmenterFalso(), CALIB, CALIB,
                                     self.tmp, self.csv, 482.5, meta)
        self.assertIsNotNone(r)
        linha = pd.read_csv(self.csv).iloc[0]
        self.assertEqual((linha["animal_id"], linha["origem_peso"], linha["peso_real_kg"]),
                         ("BOI-001", "BALANCA", 482.5))
        self.assertEqual(linha["cm_por_px_lateral"], "0.5x0.5")
        self.assertAlmostEqual(linha["comp_lateral_cm"], 100, delta=1)
        self.assertTrue((self.tmp / r["arquivo_lateral"]).exists())


def _linha(animal, peso, origem="BALANCA", escala=1.0):
    base = dict(zip(FEATURE_COLUMNS, [150, 130, 16000, 50, 150, 6000]))
    return {**{k: v * escala for k, v in base.items()},
            "peso_real_kg": peso, "animal_id": animal, "origem_peso": origem}


class PrepararTest(unittest.TestCase):
    def test_so_peso_de_balanca_dentro_da_faixa(self):
        df = preparar(pd.DataFrame([
            _linha("A", 450),
            _linha("B", 460, origem="CAMERA"),   # estimativa do próprio sistema
            _linha("C", 470, origem="MANUAL"),   # digitado: pode ser fita/chute
            _linha("D", 5),                      # erro de digitação
            _linha("", 480, origem="PAINEL"),
        ]))
        self.assertEqual(sorted(df["peso_real_kg"]), [450, 480])

    def test_mesmo_boi_nunca_fica_no_treino_e_no_teste(self):
        rng = np.random.default_rng(0)
        linhas = []
        for i in range(30):
            escala = rng.uniform(0.8, 1.2)
            for _ in range(3):  # 3 pesagens por boi
                linhas.append(_linha(f"BOI-{i}", 450 * escala ** 3, escala=escala))
        df = preparar(pd.DataFrame(linhas))
        _, mae_modelo, mae_schaeffer, n_teste = avaliar(df)
        self.assertEqual(n_teste, 6)  # 20% de 30 animais, não de 90 linhas
        self.assertGreaterEqual(mae_modelo, 0)
        self.assertGreaterEqual(mae_schaeffer, 0)


class EstadoCapturaTest(unittest.TestCase):
    """PainelState.capturar sem abrir câmeras (pula o __init__)."""

    def _estado(self, calib, estavel):
        import threading

        from web.state import PainelState

        e = object.__new__(PainelState)
        e.config = {"calibration": {"lateral": calib, "superior": calib}}
        e._lock = threading.Lock()
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        e._frame_lat = e._frame_sup = frame
        e._status = {"estavel": estavel}
        e.segmenter = SegmenterFalso()
        e.imagens_dir = Path(tempfile.mkdtemp())
        e.csv_path = e.imagens_dir / "dataset.csv"
        return e

    def test_camera_sem_calibrar_recusa(self):
        e = self._estado({"cm_per_px_x": 0.25, "cm_per_px_y": 0.25}, estavel=True)
        with self.assertRaisesRegex(CapturaRecusada, "calibradas"):
            e.capturar(450)

    def test_animal_em_movimento_recusa(self):
        import web.state as ws

        e = self._estado(CALIB, estavel=False)
        antes, ws._ESPERA_ESTAVEL_S = ws._ESPERA_ESTAVEL_S, 0.2
        try:
            with self.assertRaisesRegex(CapturaRecusada, "movimento"):
                e.capturar(450)
        finally:
            ws._ESPERA_ESTAVEL_S = antes
        self.assertFalse(e.csv_path.exists())

    def test_parado_e_calibrado_grava(self):
        from unittest import mock

        e = self._estado(CALIB, estavel=True)
        e._estabilidade_lat = mock.Mock()
        e._estabilidade_sup = mock.Mock()
        r = e.capturar(450, {"animal_id": "BOI-9", "origem_peso": "BALANCA"})
        self.assertEqual(r["animal_id"], "BOI-9")
        self.assertEqual(len(pd.read_csv(e.csv_path)), 1)


class ApiCapturaTest(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        import web.app as painel

        os.environ["PESOBOI_API_TOKEN"] = "t"
        self.painel = painel
        self.api = TestClient(painel.app)
        self.chamadas = []

        teste = self

        class EstadoFalso:
            erro = None

            def capturar(self, peso, meta):
                if self.erro:
                    raise CapturaRecusada(self.erro)
                teste.chamadas.append((peso, meta))
                return {"peso_real_kg": peso, **meta}

        self.estado = EstadoFalso()
        painel._estado = self.estado

    def tearDown(self):
        self.painel._estado = None

    def _post(self, **dados):
        return self.api.post("/api/capturar", json=dados, headers={"Authorization": "Bearer t"})

    def test_peso_da_camera_nao_vira_gabarito(self):
        r = self._post(peso_real_kg=450, origem_peso="camera")
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.chamadas, [])

    def test_peso_absurdo_recusado(self):
        self.assertEqual(self._post(peso_real_kg=4500, origem_peso="BALANCA").status_code, 422)

    def test_amostra_do_app(self):
        r = self._post(peso_real_kg=482.5, origem_peso="RFID", animal_id="BOI-001", raca="NELORE", sexo="M")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.chamadas[0][1]["origem_peso"], "RFID")

    def test_recusa_vira_409_com_mensagem(self):
        self.estado.erro = "Animal em movimento: amostra não gravada."
        r = self._post(peso_real_kg=450, origem_peso="BALANCA")
        self.assertEqual((r.status_code, r.json()["detail"]), (409, self.estado.erro))

    def test_sem_token_recusado(self):
        r = self.api.post("/api/capturar", json={"peso_real_kg": 450})
        self.assertEqual(r.status_code, 401)


if __name__ == "__main__":
    unittest.main()
