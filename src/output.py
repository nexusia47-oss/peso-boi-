"""Envio do peso calculado para o sistema externo (HTTP) ou para um
microcontrolador/Arduino conectado via serial (ex.: display, relé, painel)."""
import json
import time

import requests


class WeightOutput:
    def __init__(self, config: dict):
        self.mode = config["mode"]
        self._http_cfg = config.get("http", {})
        self._serial_cfg = config.get("serial", {})
        self._serial_conn = None

        if self.mode == "serial":
            import serial  # pyserial

            self._serial_conn = serial.Serial(
                self._serial_cfg["port"],
                self._serial_cfg["baudrate"],
                timeout=2,
            )
            time.sleep(2)  # tempo do Arduino resetar após abrir a porta serial

    def enviar(self, peso_kg: float, animal_id: str | None = None) -> bool:
        payload = {"peso_kg": round(peso_kg, 1), "timestamp": time.time()}
        if animal_id:
            payload["animal_id"] = animal_id

        if self.mode == "http":
            return self._enviar_http(payload)
        if self.mode == "serial":
            return self._enviar_serial(payload)
        raise ValueError(f"output.mode desconhecido: {self.mode}")

    def _enviar_http(self, payload: dict) -> bool:
        try:
            resp = requests.post(
                self._http_cfg["endpoint"],
                json=payload,
                timeout=self._http_cfg.get("timeout_s", 3),
            )
            resp.raise_for_status()
            return True
        except requests.RequestException as e:
            print(f"[output] Falha ao enviar via HTTP: {e}")
            return False

    def _enviar_serial(self, payload: dict) -> bool:
        try:
            linha = json.dumps(payload) + "\n"
            self._serial_conn.write(linha.encode("utf-8"))
            return True
        except Exception as e:
            print(f"[output] Falha ao enviar via serial: {e}")
            return False

    def close(self):
        if self._serial_conn is not None:
            self._serial_conn.close()
