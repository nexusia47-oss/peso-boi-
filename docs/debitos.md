# Débitos e pendências do PesoBoi (08/10/2026, com atualizações em 26/12/2026 — ver `docs/campo-e-treino.md`)

| # | O quê | Onde | Impacto |
|---|---|---|---|
| 1 | Nenhuma amostra real de **peso**; não há modelo de peso treinado nem correção de fita. (Detecção/segmentação do animal evoluiu bastante desde 08/10 — ver `docs/campo-e-treino.md` — mas isso não ajuda o peso em si, que depende de medida calibrada + balança) | `data/`, `models/` | Precisão desconhecida (`docs/precisao.md`) |
| 2 | Câmeras nunca calibradas (valor de fábrica 0,25 cm/px) | `config.yaml` | Coleta bloqueada até calibrar — **continua aberto em 26/12/2026** |
| 3 | `data/` e `models/` fora do git e sem rotina de backup | `.gitignore` | Perder o notebook = perder o trabalho de campo |
| 4 | Docker roda `main.py` (sem painel), sem porta publicada, `config.yaml` só leitura, `.env` não montado | `Dockerfile`, `docker-compose.yml` | Painel, calibração e troca de câmeras não funcionam em container |
| 5 | Sem início automático do painel ao ligar o notebook | — | Alguém precisa rodar o `uvicorn` |
| 6 | Painel em HTTP sem TLS; vídeo e `/api/status` sem token | `web/app.py` | Qualquer um na rede do curral vê as câmeras |
| 7 | Sem CI; testes só manuais | — | Regressão passa despercebida |
| 8 | `config.yaml` continua apontando pro YOLO genérico (classe `cow` do COCO) — **mesmo já existindo um detector customizado treinado** (v10, `docs/campo-e-treino.md`), a troca em produção não foi decidida/feita | `config.yaml` (`segmentation_weights`) | Grades do tronco e outros animais podem atrapalhar o recorte; o customizado ainda duplica caixa em alguns casos, então trocar não é trivial |
| 9 | Variável fictícia `NOME_DA_VAR` aparece no inventário | `src/config.py:4` (docstring) | Nenhum (só exemplo em comentário) |
| 10 | Servidor de treino não instalado (a senha SSH antiga foi recusada em 08/10/2026) e DNS `pesoboi.datumagro.com.br` não criado | `docs/servidor.md` | Sem auto-aprimoramento até instalar |
| 11 | A `.venv` do notebook quebrou: foi criada com Python 3.12 e o sistema agora tem só o 3.14 | `.venv/` | `uvicorn`/testes não rodam até recriar: `rm -rf .venv && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` |
| 12 | Sem comando para voltar o modelo a uma versão anterior | `src/retreino.py` | Rollback manual |
| 13 | Passagem sem brinco nunca ganha peso (não há leitor RFID ligado ao PesoBoi) | `web/state.py` | Só aprende com bois identificados pelo app |
| 14 | Amostra recusada pelo servidor com erro 4xx sai da fila sem aviso no painel | `src/sincronizacao.py` | Pode sumir amostra com defeito sem ninguém saber |
| 15 | Balança sem conexão eletrônica no curral de testes: indicador é lido no olho e digitado (ver `tools/registrar_peso.py`, feito pra esse caso). No app `mobile_flutter`, a conexão Bluetooth existe (`ble_scale_service.dart`/`classic_scale_service.dart`) mas falhou em campo: Classic/SPP travou pedindo PIN de pareamento do Android, BLE conectou e caiu com erro de GATT status 133 (comum, geralmente é tentar de novo ou esperar um instante após o scan antes de conectar) | App `mobile_flutter`, telas de pareamento | Sem peso real de balança, não dá pra treinar o regressor de peso (reforça o débito #1) |
| 16 | Câmera `superior` nunca configurada — `.env` ainda tem o IP de exemplo/placeholder `203.0.113.11` | `.env`, `config.yaml` | Só dá pra usar a fórmula de peso de 1 vista (chute grosseiro, `src/heuristic_weight.estimar_peso_vista_unica`) |

## Não verificado

- Conexão com as câmeras reais, segmentação no tronco real, FPS e latência.
- Coleta completa pelo app com balança Bluetooth (testada só com servidor real
  sem câmeras, que recusa por falta de calibração).
