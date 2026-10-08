# Débitos e pendências do PesoBoi (08/10/2026)

| # | O quê | Onde | Impacto |
|---|---|---|---|
| 1 | Nenhuma amostra real; não há modelo treinado nem correção de fita | `data/`, `models/` | Precisão desconhecida (`docs/precisao.md`) |
| 2 | Câmeras nunca calibradas (valor de fábrica 0,25 cm/px) | `config.yaml` | Coleta bloqueada até calibrar |
| 3 | `data/` e `models/` fora do git e sem rotina de backup | `.gitignore` | Perder o notebook = perder o trabalho de campo |
| 4 | Docker roda `main.py` (sem painel), sem porta publicada, `config.yaml` só leitura, `.env` não montado | `Dockerfile`, `docker-compose.yml` | Painel, calibração e troca de câmeras não funcionam em container |
| 5 | Sem início automático do painel ao ligar o notebook | — | Alguém precisa rodar o `uvicorn` |
| 6 | Painel em HTTP sem TLS; vídeo e `/api/status` sem token | `web/app.py` | Qualquer um na rede do curral vê as câmeras |
| 7 | Sem CI; testes só manuais | — | Regressão passa despercebida |
| 8 | YOLO genérico (classe `cow` do COCO), não treinado no curral | `config.yaml` (`segmentation_weights`) | Grades do tronco e outros animais podem atrapalhar o recorte; não verificado |
| 9 | Variável fictícia `NOME_DA_VAR` aparece no inventário | `src/config.py:4` (docstring) | Nenhum (só exemplo em comentário) |
| 10 | Servidor de treino não instalado (a senha SSH antiga foi recusada em 08/10/2026) e DNS `pesoboi.datumagro.com.br` não criado | `docs/servidor.md` | Sem auto-aprimoramento até instalar |
| 11 | A `.venv` do notebook quebrou: foi criada com Python 3.12 e o sistema agora tem só o 3.14 | `.venv/` | `uvicorn`/testes não rodam até recriar: `rm -rf .venv && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` |
| 12 | Sem comando para voltar o modelo a uma versão anterior | `src/retreino.py` | Rollback manual |
| 13 | Passagem sem brinco nunca ganha peso (não há leitor RFID ligado ao PesoBoi) | `web/state.py` | Só aprende com bois identificados pelo app |
| 14 | Amostra recusada pelo servidor com erro 4xx sai da fila sem aviso no painel | `src/sincronizacao.py` | Pode sumir amostra com defeito sem ninguém saber |

## Não verificado

- Conexão com as câmeras reais, segmentação no tronco real, FPS e latência.
- Coleta completa pelo app com balança Bluetooth (testada só com servidor real
  sem câmeras, que recusa por falta de calibração).
