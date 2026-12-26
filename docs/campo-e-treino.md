# Testes de campo e treino do detector (outubro–dezembro 2026)

Registro do que foi feito e aprendido testando o PesoBoi no tronco real,
fora do que já está em `docs/debitos.md` (08/10/2026). Datas aproximadas
pelas sessões em que cada coisa foi feita.

## O que mudou desde `docs/debitos.md`

- **A câmera lateral conecta de verdade agora.** O RTSP por UDP (padrão do
  FFmpeg) estava perdendo os pacotes de vídeo nessa rede: a conexão
  "abria" (handshake de controle por TCP funcionava) mas `read()` nunca
  recebia frame, até estourar o timeout interno de 30s do OpenCV e falhar.
  Forçar transporte TCP resolveu (`src/streaming.py`, variável de ambiente
  `OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp`, setada automaticamente
  antes do primeiro `cv2.VideoCapture`). Sem isso, toda conexão levava
  30-60s e às vezes falhava mesmo assim.
- **Existe um detector customizado treinado com imagens reais do tronco**,
  não mais só o YOLO genérico do débito #8. Ver seção "Treino do detector".
- **Gravações em vídeo têm o risco de ficar corrompidas** se o processo
  morrer sem chamar `.release()` (fica sem o índice/`moov atom`, ilegível
  depois). Aconteceu pelo menos duas vezes nesta campanha. Por isso
  `tools/gravar_do_stream.py` grava em blocos de poucos minutos, não um
  arquivo só — se cair, só perde o bloco aberto na hora.
- **A câmera, quando mexida fisicamente, pode mudar a configuração interna
  de rotação** (o texto do timestamp embutido na imagem passou de vertical
  pra horizontal numa sessão), além do ângulo físico em si. A correção de
  90° aplicada em `cv2.rotate(..., ROTATE_90_COUNTERCLOCKWISE)` continuou
  certa pra cena mesmo assim — mas vale testar de novo (ver imagem do
  frame cru) toda vez que alguém reposicionar a câmera, em vez de assumir.

## Ferramentas novas (`tools/`)

| Ferramenta | Pra que serve |
|---|---|
| `live_single.py` | Visão ao vivo de **1 câmera só** pelo navegador (MJPEG), reconecta sozinha se a câmera cair. Usado pra ajustar ângulo/foco no campo sem precisar da segunda câmera nem da balança |
| `gravar_do_stream.py` | Grava o stream MJPEG de `live_single.py` em blocos de poucos minutos, sem abrir uma segunda conexão RTSP (a câmera só aceita uma por vez) |
| `analisar_foto.py` | Roda o detector numa foto, contorna o animal em cor e tira comprimento/altura/área da silhueta — primeiro passo do fluxo "tira a foto e o sistema te dá o peso"; as medidas em cm **não são confiáveis ainda** porque a câmera não está calibrada (débito #2 continua aberto) |
| `registrar_peso.py` | Registra peso real da balança **sem câmera nenhuma** (digitado), no formato que `src/retreino.rotular()` já sabe ligar por brinco+data — pensado pra quando a balança não tiver conexão eletrônica |
| `contar_bois.py`, `coletar_imagens_campo.py`, `preview_peso.py`, `preview_treinado.py` | Ferramentas de teste de campo de 23/10/2026, existiam sem estar commitadas |

## Treino do detector (segmentação, classe única "boi")

Dataset em `data/anotacoes_tronco_real/` (fora do git, igual o resto de
`data/` — débito #3 continua valendo), anotado automaticamente: primeiro
tenta o modelo customizado da vez, cai pro YOLO genérico do COCO
(`yolov8n-seg.pt`, aceitando `cow`/`horse`/`sheep`/etc. como "boi" — a
espécie errada não importa, só a forma do contorno) quando o customizado
não acha nada.

**Histórico de versões** (pasta `runs/segment/data/treino_tronco_real/`,
uma subpasta `v1`, `v2`, ... por treino, fora do git — só os pesos finais
importam, não o histórico de treino):

- **v1–v5**: treinados com imagens dos vídeos de celular de 23/10/2026 —
  descobriu-se depois que esse material provavelmente é de **outro local
  físico** (chute/tronco diferente), então o modelo não generalizava pro
  tronco real daqui (zero detecções, inclusive no caso fácil de 1 boi
  sozinho e de perto).
- **v6–v9**: retreinados com frames do tronco de verdade (gravação ao
  vivo + vídeos minerados), limpeza de falsos positivos (um poste de
  cerca e o braço de uma pessoa ajustando a câmera chegaram a ser
  marcados como "boi" com confiança alta — corrigido removendo essas
  anotações à mão antes de retreinar, não só confiando no modelo pra
  revalidar os próprios erros).
- **v10** (07/11/2026): último treino, 539 imagens (458 treino / 81
  validação) — mAP50 caixa 0,94 / máscara 0,89, precisão ~0,91, recall
  ~0,83. É o modelo mais recente; não foi formalmente promovido a
  "padrão" no `config.yaml` (que continua apontando pro YOLO genérico,
  ver débito #8 — decisão de produção ainda não tomada).

**Problema conhecido, não resolvido:** o modelo ainda duplica a caixa no
mesmo animal quando ele é grande/está perto e a cabeça fica fora do
quadro (gera 2-3 detecções sobrepostas pra 1 boi só). Ajustar o IoU do
NMS pra 0,5 (em vez do padrão 0,7) ajuda em parte, mas não resolve todos
os casos. Precisa de mais exemplos desse ângulo específico.

## O que ainda falta (resumo, complementa `debitos.md`)

- Calibração de verdade das câmeras (débito #2) — sem isso, as medidas
  de `analisar_foto.py` e a fórmula de Schaeffer são só ilustrativas.
- **Nenhum modelo de peso treinado.** `models/` continua vazio. Peso em
  kg de verdade exige par (imagem, peso real de balança) — e a balança
  nunca conectou: tentativa via Bluetooth Classic (SPP) parou no PIN de
  pareamento; a tentativa via BLE conectou mas falhou com erro de GATT
  status 133 (clássico do Android, geralmente corrige tentando de novo
  ou esperando um instante depois do scan antes de conectar — não
  resolvido, ficou pra outro dia).
- Câmera `superior` nunca foi configurada (IP ainda é o placeholder de
  exemplo `203.0.113.11` no `.env`) — sem ela, só dá pra usar a fórmula
  de peso de 1 vista só (`estimar_peso_vista_unica`, documentada como
  "chute grosseiro, não validado").
