# Débitos e pendências do PesoBoi (03/10/2026)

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

## Não verificado

- Conexão com as câmeras reais, segmentação no tronco real, FPS e latência.
- Coleta completa pelo app com balança Bluetooth (testada só com servidor real
  sem câmeras, que recusa por falta de calibração).
