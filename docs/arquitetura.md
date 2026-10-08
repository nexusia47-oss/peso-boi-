# Arquitetura do PesoBoi

## Onde roda

```mermaid
flowchart LR
  CamL[Câmera lateral<br/>Intelbras/Dahua] -->|cabo, RTSP| Roteador
  CamS[Câmera superior] -->|cabo, RTSP| Roteador
  Roteador -->|cabo| Notebook[Notebook<br/>painel: uvicorn web.app]
  Tablet[Tablet com DatumAgro] -->|Wi-Fi do roteador, HTTP + token| Notebook
  Navegador[Navegador na rede] -->|HTTP| Notebook
```

Tudo na rede local do curral; **não precisa de internet**. O app fala com o
notebook pelo IP dele (configurado no app em PesoBoi › endereço e token).

## Dois jeitos de rodar

| Processo | Comando | Para quê |
|---|---|---|
| Painel web (o usado com o app) | `uvicorn web.app:app --host 0.0.0.0 --port 8000` | Câmeras ao vivo, calibração, coleta, `/api/medir` e `/api/capturar` |
| Loop automático | `python main.py` | Mede sozinho quando o boi para e envia o peso por HTTP (`OUTPUT_ENDPOINT`) ou serial |

## Pipeline (por quadro)

| Etapa | Arquivo | Entrada → saída |
|---|---|---|
| Captura das duas câmeras | `src/streaming.py` (`SyncedCameraPair`) | URLs RTSP de `config.yaml` → par de quadros; reconecta se cair |
| Estabilidade | `src/stability.py` | Quadros → "parado" (fluxo óptico) |
| Segmentação | `src/segmentation.py` (`BoiSegmenter`) | Quadro → máscara do maior animal (YOLOv8-seg, classe `cow`, confiança 0,5; fallback por limiar) |
| Medidas | `src/features.py` | Máscara + calibração (cm/px) → comprimento, altura, área (retângulo rotacionado) |
| Peso | `src/predictor.py` | Medidas → kg: modelo treinado (`models/modelo_peso_boi.json`) se existir; senão Schaeffer (`src/heuristic_weight.py`) com correção de fita (`models/correcao_medidas.json`) se existir |
| Saída | `web/app.py` (`/api/medir`) ou `src/output.py` | JSON ao app, ou HTTP/serial no loop |

`/api/medir` responde `metodo`: `modelo_treinado`,
`formula_schaeffer_medidas_calibradas` ou `formula_schaeffer_aproximada`.

## Rotas do painel (`web/app.py`)

| Método | Rota | Token? | Para quê |
|---|---|---|---|
| GET | `/` | Não | Página do painel |
| GET | `/stream/lateral`, `/stream/superior` | Não | Vídeo ao vivo (MJPEG) |
| GET | `/api/status`, `/api/historico`, `/api/config` | Não | Estado, últimas amostras, configuração sem senhas |
| POST | `/api/medir` | Sim | Estima o peso agora (app) |
| POST | `/api/capturar` | Sim | Grava amostra de treino: fotos + medidas + peso de balança e/ou medidas de fita |
| POST | `/api/calibrar` | Sim | Salva cm/px de uma câmera em `config.yaml` |
| POST | `/api/cameras` | Sim | Troca host/usuário/senha das câmeras no `.env` |
| POST | `/api/animal_atual` | Sim | Informa o brinco do boi no tronco (usado pela captura automática; `/api/medir` e `/api/capturar` também informam) |
| GET | `/api/servidor` | Não | Situação do envio ao servidor de treino e versão do modelo |

## Auto-aprimoramento

Dentro do painel rodam também:
- a **captura automática** (`web/state.py`, `_talvez_capturar_auto`): uma
  amostra por boi que para no tronco, com o peso estimado e o brinco;
- o **sincronizador** (`src/sincronizacao.py`): envia as amostras ao servidor
  de treino e baixa o modelo aprovado.

O servidor de treino é outro programa (`servidor/app.py` +
`servidor/retreinar.py` → `src/retreino.py`). Ver `docs/servidor.md`.

Token: cabeçalho `Authorization: Bearer <PESOBOI_API_TOKEN>`. Sem a variável,
essas rotas recusam tudo (503).

## Dados de treino

`data/dataset_pesagem.csv` (uma linha por captura) + `data/imagens/` (fotos
lateral e superior). Colunas: medidas da imagem, `peso_real_kg`, `animal_id`,
`raca`, `sexo`, `origem_peso` (BALANCA/RFID/PAINEL; peso de câmera é
recusado), calibração usada, medidas de fita, `amostra_id`,
`origem_amostra` (AUTO/MANUAL), `peso_estimado_kg` e `metodo_estimativa`.
CSV da versão anterior ganha as colunas novas sozinho, sem perder linhas. Definição em
`src/dataset.py` (`CSV_COLUMNS`).

Treinos:
- `python -m src.train`: peso. Separa treino/teste **por animal**, compara com
  a fórmula, mostra % dentro de 1 @ e só salva se ganhar da fórmula.
- `python -m src.train_morfometria`: correção das medidas pela fita.
