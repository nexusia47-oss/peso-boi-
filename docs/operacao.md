# Operação no curral: instalar, calibrar, coletar, treinar, migrar

Comandos marcados: **[executado]** nesta máquina de desenvolvimento em
03/10/2026, ou **[não executado]** (dependem das câmeras/balança no curral).

## 1. Montagem

Posição, altura e configuração de cada câmera: `docs/cameras.md`.

- Câmeras IP lateral e superior (testado com Intelbras/Dahua; caminho RTSP
  em `config.yaml`) ligadas por cabo ao roteador; notebook ligado por cabo ao
  mesmo roteador; tablet no Wi-Fi do roteador.
- Reserve IPs fixos no roteador para as câmeras e o notebook (se o IP mudar,
  a câmera não conecta e o app não acha o notebook).
- Se o Wi-Fi não tem internet, o Android pode usar os dados móveis: desligue
  os dados do tablet durante a pesagem.

## 2. Instalar no notebook

```sh
cd "peso boi"
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # [não executado nesta sessão; a .venv já existia]
cp .env.example .env    # preencha
.venv/bin/python tools/check_env.py                                   # [não executado] testa .env e se as câmeras respondem
```

Variáveis do `.env` (`.env.example`):

| Variável | Para quê |
|---|---|
| `CAM_LATERAL_HOST`, `CAM_LATERAL_USER`, `CAM_LATERAL_PASS` | Câmera lateral (IP, usuário, senha) |
| `CAM_SUPERIOR_HOST`, `CAM_SUPERIOR_USER`, `CAM_SUPERIOR_PASS` | Câmera superior |
| `PESOBOI_API_TOKEN` | Token que o app e o painel usam. Gere com `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `OUTPUT_ENDPOINT` | Só para o `main.py` (envio automático) |

## 3. Rodar o painel

```sh
.venv/bin/uvicorn web.app:app --host 0.0.0.0 --port 8000    # [executado sem câmeras: painel abre, status "conectado": false]
```

Abra `http://IP-DO-NOTEBOOK:8000`. No app (tablet): PesoBoi › ativar,
endereço `http://IP-DO-NOTEBOOK:8000` e o mesmo token.

Para iniciar sozinho quando o notebook ligar (proposta, não configurada):
um serviço `systemd` com o comando acima e `WorkingDirectory` na pasta.

## 4. Calibrar (obrigatório antes de coletar)

A coleta é recusada enquanto alguma câmera estiver no valor de fábrica
(0,25 cm/px). [não executado]

1. Ponha um objeto de medidas conhecidas (ex.: placa de 100 × 50 cm) onde o boi
   fica parado.
2. No painel: Calibração › câmera › largura e altura reais › clique nos 4
   cantos. Ou `python tools/calibrate.py --view lateral --largura-real 100 --altura-real 50`.
3. Repita para a outra câmera. Os valores vão para `config.yaml`.
4. **Moveu ou girou a câmera? Recalibre.** As amostras antigas guardam a
   calibração usada (`cm_por_px_*` no CSV).

## 5. Coletar amostras

- **Automático:** com as câmeras calibradas, cada boi que para no tronco vira
  amostra sozinho (fotos + medidas + peso estimado). Para ela ganhar o peso
  verdadeiro, o app precisa informar o brinco e o boi precisa passar na
  balança (ver `docs/servidor.md`).

- **Sem balança, com fita** (melhora as medidas): no painel, preencha brinco,
  perímetro torácico (logo atrás da paleta) e comprimento (paleta ao ísquio)
  e toque "Capturar agora".
- **Com balança Bluetooth**: no app, tela Pesagem no Tronco com PesoBoi ativo;
  cada peso salvo da balança grava fotos + peso real automaticamente.
- **Pelo notebook, sem app**: `python tools/collect_dataset.py` (pede peso e
  brinco a cada ESPAÇO).

A coleta espera até 3 s o boi ficar parado; recusa animal em movimento, peso
fora de 20–1500 kg e peso vindo da própria câmera.

## 6. Treinar

```sh
.venv/bin/python -m src.train_morfometria   # [executado com base vazia] com ~30 bois medidos com fita
.venv/bin/python -m src.train               # [executado com base vazia] com ~100 bois pesados na balança
```

Depois de treinar, **reinicie o painel** para usar o modelo novo. Interpretação
do resultado: `docs/precisao.md`.

## 7. Backup — o mais importante

`data/` (fotos e CSV de treino) e `models/` **não estão no git**
(`.gitignore`). Esses dados são o trabalho de campo; perder o notebook sem
backup é perder tudo.

```sh
tar -czf pesoboi-dados-$(date +%F).tar.gz data models config.yaml .env    # [não executado]
```

Guarde a cópia fora do notebook (pen drive, HD externo, nuvem). O `.env` tem
senhas das câmeras: guarde em lugar protegido.

## 8. Levar para outro notebook

1. No novo: clone o repositório e instale (item 2).
2. Restaure: `tar -xzf pesoboi-dados-AAAA-MM-DD.tar.gz` dentro da pasta.
3. Se o IP do notebook mudou, atualize o endereço no app.
4. Se as câmeras mudaram de posição, recalibre (item 4).

## 9. Docker

Existe `Dockerfile` e `docker-compose.yml`, mas **não use para o painel
ainda**: o container roda `main.py` (sem painel), não publica a porta 8000,
monta `config.yaml` só para leitura (a calibração falha) e não monta o `.env`
(troca de câmeras pelo painel se perde). Ver `docs/debitos.md`.

## 10. Testes

```sh
.venv/bin/python -m unittest discover -s tests -t .    # [executado] 22 testes, todos passando
```
