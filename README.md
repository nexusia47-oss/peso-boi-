# PesoBoi

Estimativa do peso do boi por duas câmeras (lateral e superior) no tronco,
rodando num notebook na rede local do curral, sem internet. Conversa com o
app DatumAgro (botão "Pesar via câmera" e coleta de treino na Pesagem no
Tronco).

**Status:** protótipo. Existe um detector customizado treinado com imagens
reais do tronco (v10, 07/11/2026 — ver `docs/campo-e-treino.md`), mas
**nenhum modelo de peso treinado ainda**: o peso continua vindo da fórmula
de Schaeffer com medidas da imagem. **Precisão ainda não medida**: ver
`docs/precisao.md`.

Stack: Python 3.12, OpenCV, YOLOv8-seg (ultralytics), XGBoost, FastAPI/uvicorn.

## Rodar (no notebook do curral)

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env     # IPs/senhas das câmeras e PESOBOI_API_TOKEN
.venv/bin/uvicorn web.app:app --host 0.0.0.0 --port 8000
```

Painel: `http://IP-DO-NOTEBOOK:8000`.

## Documentação

| Preciso… | Leia |
|---|---|
| Instalar e configurar cada câmera (posição, altura, menus) | `docs/cameras.md` |
| Saber se a câmera acerta dentro de 1 @ | `docs/precisao.md` |
| Entender como a IA melhora sozinha; instalar o servidor de treino | `docs/servidor.md` |
| Entender as peças e as rotas | `docs/arquitetura.md` |
| Instalar, calibrar, coletar, treinar, fazer backup, trocar de notebook | `docs/operacao.md` |
| O que falta / está frágil | `docs/debitos.md` |
| Testes de campo, fix de rede RTSP, histórico de treino do detector (v1-v10) | `docs/campo-e-treino.md` |

Testes: `.venv/bin/python -m unittest discover -s tests -t .` (37, passando em
08/10/2026 com Python 3.14).

**Auto-aprimoramento:** cada boi que para no tronco vira amostra; o notebook
envia ao servidor de treino quando tem internet; o servidor retreina de hora
em hora e devolve o modelo só se ele errar menos (`docs/servidor.md`).
