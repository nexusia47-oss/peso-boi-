# Como instalar e configurar cada câmera

O PesoBoi mede o boi pela **silhueta** em duas câmeras: a **lateral** (vê o
boi de lado) e a **superior** (vê o boi de cima). O peso sai dessas medidas.
Câmera mal posicionada dá medida errada, e medida errada ensina errado o
modelo. Este guia vem do que o código faz (`src/features.py`,
`src/segmentation.py`, `src/stability.py`):

- O sistema pega **o maior animal** da imagem e mede o contorno inteiro.
  Boi cortado na borda, dois bois no quadro ou gente encostada no animal
  estragam a medida.
- Só mede com **a imagem parada** (média do movimento entre quadros menor que
  0,8 px). Coisas que se mexem no quadro (árvore, lona, gente andando,
  relógio na tela) podem impedir a medida.
- Converte pixel em centímetro com **um único número por câmera** (a
  calibração). Se a câmera se mexer um pouco, todas as medidas mudam.

Valores de ângulo abaixo são típicos de câmeras Intelbras/Dahua de 2 MP;
**confira o ângulo horizontal (HFOV) no manual da sua**. Não verificado em
campo: ainda não houve instalação real (ver `docs/debitos.md`).

## 1. Material

| Item | Para quê |
|---|---|
| 2 câmeras IP com RTSP, 2 MP (1920×1080), lente fixa de 3,6 mm ou 4 mm, IP67 | Evite 2,8 mm: grande-angular demais, distorce as bordas e piora a medida |
| Switch PoE (ou 2 injetores PoE, ou fonte 12 V para cada câmera) | **Roteador comum não alimenta câmera pelo cabo** |
| Cabo de rede Cat5e/Cat6 (até 100 m por câmera) | Câmera → switch/roteador |
| Postes ou mão-francesa **separados do tronco** | O boi bate no tronco; câmera presa nele treme e descalibra |
| Placa de calibração, ex.: compensado de 100 × 50 cm pintado com bordas bem marcadas | Calibração (seção 5) |
| Fundo de cor lisa (parede pintada ou lona esticada, azul ou verde) atrás do boi na vista lateral | O contorno do boi fica nítido |

## 2. Câmera lateral

```
   vista de cima do tronco

   [poste]  ← 2,5 m →  |====== boi ======|   [fundo liso]
     📷 -------------->|                 |
                       |=================|
```

- **Altura da lente:** 1,0 a 1,2 m do chão (meio do corpo do boi), **em
  nível** (sem inclinar para cima nem para baixo).
- **Direção:** perpendicular ao tronco, apontando para o meio do lugar onde o
  boi fica parado.
- **Distância:** ~2,5 m da lateral do boi. A largura que a câmera vê é
  `2 × distância × tan(HFOV/2)`:

  | Lente (HFOV típico) | A 2,0 m vê | A 2,5 m vê | A 3,0 m vê |
  |---|---|---|---|
  | 3,6 mm (~84°) | 3,6 m | 4,5 m | 5,4 m |
  | 4 mm (~78°) | 3,2 m | 4,0 m | 4,9 m |

  Um boi adulto tem de 2,2 a 2,6 m do focinho à cauda. Queremos **pelo menos
  50 cm sobrando de cada lado**, para o boi caber inteiro mesmo parando um
  pouco à frente ou atrás.
- **Atrás do boi:** o fundo liso. Nada que se mexa (árvore, outros animais no
  curral, gente passando).
- **Sol:** a câmera não pode olhar contra o sol (contraluz deixa o boi preto e
  sem contorno). Se o curral for leste–oeste, ponha a câmera do lado em que o
  sol fica nas costas dela no horário de trabalho.

## 3. Câmera superior

```
   vista de lado

        📷  ← lente a 3,5 m do chão, olhando reto para baixo
        |
        |   ~2,2 m até o lombo
        v
   |=== boi ===|   lombo a ~1,3 m
   ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾  chão
```

- **Posição:** centralizada sobre o tronco, no meio do lugar onde o boi para.
- **Altura da lente:** 3,3 a 3,8 m do chão (2,0 a 2,5 m acima do lombo).
- **Direção:** **reta para baixo** (use um nível na base). Câmera torta faz
  um lado do boi parecer maior que o outro.
- **Giro:** o lado comprido da imagem (16:9) **ao longo do tronco**. Com 3,6
  mm a 2,2 m do lombo, vê ~4 m no comprimento e ~2 m na largura.
- Suporte firme em viga ou poste próprio, sem balançar com vento.
- Telhado/sombrite sobre o tronco ajuda: sol a pino faz sombra forte do
  próprio boi e de grades, e a sombra pode entrar no contorno.

## 4. Configuração na interface da câmera

Acesse cada câmera pelo navegador (IP de fábrica no manual; o Intelbras IP
Utility acha as câmeras na rede). Nomes de menu variam entre modelos.

| Onde (Intelbras/Dahua) | Ajuste | Por quê |
|---|---|---|
| Conta | Trocar a senha de fábrica | Segurança; a senha nova vai no `.env` |
| Rede › TCP/IP | **IP fixo**: ex. lateral `192.168.1.101`, superior `192.168.1.102`, notebook `192.168.1.100` (mesma faixa do roteador) | Se o IP mudar, o PesoBoi não acha a câmera |
| Rede › Conexão | RTSP ligado, porta **554** | O PesoBoi lê por RTSP |
| Câmera › Vídeo › Stream principal | Codificação **H.264** (não H.265), **Smart Codec/H.264+ desligado** | Mais compatível com o OpenCV |
| idem | Resolução **1920×1080**, **15 fps**, taxa **CBR 4096 kbps**, intervalo de quadro-chave (I-frame) **15** | Imagem estável sem pesar a rede |
| Câmera › Imagem › Dia/Noite | **Colorido** fixo durante o trabalho (não "automático") | A troca para infravermelho muda a imagem e atrapalha a medida |
| Câmera › Imagem › Exposição | Automática; **antiflicker 60 Hz** se houver lâmpada | Lâmpada pisca em 60 Hz no Brasil e listra a imagem |
| Câmera › Imagem | Contraluz (BLC/WDR/HLC) **desligado**, a não ser que não haja como evitar contraluz | Muda o brilho sozinho entre quadros |
| Câmera › Sobreposição (OSD) | **Desligar data/hora e nome** na imagem | O relógio muda a cada segundo e conta como "movimento" |
| Sistema › Data/hora | NTP ligado (ou a mesma hora do notebook) | Facilita conferir fotos |
| Rede › P2P/Nuvem | Desligar se não usar | Segurança |
| Detecção de movimento/IA da câmera | Pode ficar desligada | O PesoBoi não usa |

**A hora que vale é a do notebook**: é ela que vai na amostra e que o servidor
usa para ligar a passagem ao peso da balança (até 3 dias de diferença).
Mantenha a data e a hora do notebook corretas.

Teste cada câmera no VLC (Mídia › Abrir fluxo de rede):

```
rtsp://USUARIO:SENHA@192.168.1.101:554/cam/realmonitor?channel=1&subtype=0
```

Câmera Hikvision usa outro caminho: troque no `config.yaml` por
`/Streaming/Channels/101`.

## 5. Ligar no PesoBoi

1. No `.env` do notebook: `CAM_LATERAL_HOST`, `CAM_LATERAL_USER`,
   `CAM_LATERAL_PASS` e o mesmo para `CAM_SUPERIOR_*` (ou pelo painel, cartão
   "Câmeras").
2. `python tools/check_env.py` testa se as duas respondem na porta 554.
   [não executado: sem câmeras nesta máquina]
3. Abra o painel (`http://IP-DO-NOTEBOOK:8000`) e confira as duas imagens ao
   vivo. Com o tronco vazio, o selo deve ficar **ESTÁVEL**. Se não ficar, tem
   algo se mexendo no quadro.
4. Passe um boi: o contorno verde tem de cobrir o boi **inteiro** nas duas
   câmeras, sem pegar grade, sombra ou outro animal.

## 6. Calibrar (cada câmera, obrigatório)

Sem calibrar, a coleta é recusada e a captura automática não grava.

- **Lateral:** a placa **em pé, no meio do tronco**, onde fica o costado do
  boi, virada de frente para a câmera.
- **Superior:** a placa **deitada na altura do lombo** (~1,3 m; ex.: apoiada
  numa tábua atravessada no tronco), virada para cima.
- No painel: Calibração › escolha a câmera › largura e altura reais da placa
  › clique nos 4 cantos (sup-esq, sup-dir, inf-dir, inf-esq).

A medida vale para objetos **na mesma distância da placa**. Boi muito menor
ou maior que o da calibração fica um pouco mais longe/perto da câmera e a
medida erra alguns centímetros: o modelo treinado com balança corrige isso
com o tempo.

**Moveu, girou, trocou a lente ou mexeu no zoom: calibre de novo.** Cada
amostra grava a calibração usada (`cm_por_px_*`).

## 7. Conferência semanal (2 minutos)

- As duas imagens nítidas (lente sem barro, teia de aranha ou gota).
- Tronco vazio fica ESTÁVEL.
- Refaça a calibração com a placa e compare os novos `cm_per_px` com os
  anteriores (o `config.yaml` guarda os valores; anote antes). Diferença maior
  que 2% indica que a câmera se mexeu: fique com a calibração nova e veja o
  que soltou.
