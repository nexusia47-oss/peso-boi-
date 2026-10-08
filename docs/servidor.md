# Auto-aprimoramento e servidor de treino

## Como a IA melhora sozinha

```mermaid
flowchart LR
  Boi[Boi para no tronco] --> Note[Notebook do curral<br/>captura automática]
  App[App DatumAgro<br/>brinco e peso da balança] --> Note
  Note -->|quando há internet<br/>fila, sem perder nada| Srv[Servidor de treino<br/>45.40.99.58]
  Srv -->|de hora em hora| Ret[Retreino<br/>src/retreino.py]
  Ret -->|só se errar menos| Mod[Modelo aprovado vNNNN]
  Mod -->|download + sha256| Note
```

1. **Cada boi que para no tronco** vira uma amostra no notebook: duas fotos,
   medidas, o peso que o sistema estimou, e o brinco se o app informou
   (`web/state.py`, `_talvez_capturar_auto`). Uma amostra por passagem. O
   brinco é esquecido quando o boi sai, para não ir para o próximo.
2. **A amostra ganha o peso verdadeiro** quando o mesmo brinco passa na balança:
   - na hora, pelo app (Pesagem no Tronco com PesoBoi ativo);
   - ou até 3 dias antes/depois: o servidor liga pelo brinco e pela data
     (`rotular()` em `src/retreino.py`). Pesos de balança registrados em outro
     lugar podem ser enviados em `POST /api/pesagens`.
3. **O peso que a câmera estimou nunca vira gabarito.** Treinar com a própria
   estimativa só repete o erro. Por isso, sem brinco e sem balança, a passagem
   fica guardada, mas não ensina o peso.
4. **De hora em hora o servidor retreina** com todas as amostras que têm peso
   verdadeiro. Mede o erro por validação cruzada **por animal** (o boi
   avaliado nunca esteve no treino) e compara com a fórmula de Schaeffer nos
   mesmos bois.
5. **Só publica versão nova se** errar menos que a fórmula **e** não piorar
   mais de 10% em relação à versão em uso. Peso trocado ou digitado errado em
   massa faz o erro subir, e a versão é reprovada (testado em
   `tests/test_auto_aprimoramento.py`).
6. **O notebook baixa a versão aprovada** quando tiver internet, confere o
   sha256 e passa a usar na próxima medida, sem reiniciar. Sem internet,
   continua com a que tem.

Também se ajusta sozinha a **correção das medidas pela fita** (fase sem
balança, `src/train_morfometria.py`), que vai junto na versão.

O painel do notebook mostra o cartão **Aprendizado (servidor)**: fila de
envio, amostras no servidor, versão em uso, erro médio, % dentro de 1 @ e o
resultado do último retreino.

## O que precisa existir para melhorar de verdade

| Precisa | Por quê |
|---|---|
| Câmeras instaladas e calibradas (`docs/cameras.md`) | Sem calibração, nada é gravado |
| Brinco do boi informado pelo app (pedir a medida ou pesar com o app já manda) | Sem brinco, a passagem não pode ser ligada a um peso |
| **Balança** | É a única fonte de peso verdadeiro. Sem ela, só a correção pela fita melhora |
| ≥ 5 bois com peso para o primeiro modelo; ~100 para confiar | Ver `docs/precisao.md` |

## No notebook

No `.env` do notebook:

| Variável | Valor |
|---|---|
| `PESOBOI_SERVIDOR_URL` | `https://pesoboi.datumagro.com.br` (depois do DNS, seção "Domínio") |
| `PESOBOI_SERVIDOR_TOKEN` | O mesmo do servidor (`/opt/pesoboi/config/.env`) |

Sem as duas, o notebook funciona normalmente, só não envia nem recebe nada.
`config.yaml`: `auto_captura` (liga/desliga, intervalo, validade do brinco) e
`servidor_treino.intervalo_s` (padrão 300 s).

Arquivos no notebook: `data/dataset_pesagem.csv` e `data/imagens/` (amostras),
`data/enviados.txt` (o que o servidor já confirmou), `models/` (modelo em uso)
e `models/versao_servidor.json` (versão baixada).

## No servidor

Separado dos outros sistemas do servidor (painel Monitoratrek, bridge, MySQL):

| Item | Onde |
|---|---|
| Código | `/opt/pesoboi/app` (cópia por `git archive`) |
| Python | `/opt/pesoboi/venv` (`requirements-servidor.txt`: sem YOLO/torch) |
| Variáveis | `/opt/pesoboi/config/.env` (600): `PESOBOI_SERVIDOR_TOKEN`, `PESOBOI_DADOS_DIR=/opt/pesoboi/dados` |
| Dados | `/opt/pesoboi/dados/` (`amostras.csv`, `imagens/`, `pesagens.csv`, `modelos/`) |
| Usuário | `pesoboi` (sistema, sem login); o serviço só escreve em `/opt/pesoboi/dados` |
| Serviço | `pesoboi-servidor.service`, em `127.0.0.1:8200` |
| Retreino | `pesoboi-retreino.timer` (de hora em hora), com prioridade baixa e limite de 4 núcleos e 3 GB, para não atrapalhar os outros sistemas |
| Nginx | `/etc/nginx/sites-available/pesoboi`, link `sites-enabled/zz-pesoboi` |

Arquivos em `deploy/servidor/`. Rotas: `servidor/app.py` (todas exigem
`Authorization: Bearer <PESOBOI_SERVIDOR_TOKEN>`, menos `/ping`).

### Instalar [não executado: o servidor recusou a senha antiga em 08/10/2026]

No servidor:

```sh
sudo apt install -y python3-venv
sudo useradd --system --home /opt/pesoboi --shell /usr/sbin/nologin pesoboi
sudo mkdir -p /opt/pesoboi/app /opt/pesoboi/config /opt/pesoboi/dados
```

Da máquina de desenvolvimento, na pasta do PesoBoi:

```sh
git archive HEAD | ssh monitoratrek@45.40.99.58 'sudo tar -xf - -C /opt/pesoboi/app'
```

No servidor:

```sh
sudo python3 -m venv /opt/pesoboi/venv
sudo /opt/pesoboi/venv/bin/pip install -r /opt/pesoboi/app/requirements-servidor.txt
TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
printf 'PESOBOI_SERVIDOR_TOKEN=%s\nPESOBOI_DADOS_DIR=/opt/pesoboi/dados\n' "$TOKEN" | sudo tee /opt/pesoboi/config/.env >/dev/null
sudo chown -R pesoboi:pesoboi /opt/pesoboi/dados /opt/pesoboi/config && sudo chmod 600 /opt/pesoboi/config/.env
cd /opt/pesoboi/app/deploy/servidor
sudo cp pesoboi-servidor.service pesoboi-retreino.service pesoboi-retreino.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now pesoboi-servidor pesoboi-retreino.timer
curl http://127.0.0.1:8200/ping
sudo cp nginx-pesoboi.conf /etc/nginx/sites-available/pesoboi
sudo ln -s /etc/nginx/sites-available/pesoboi /etc/nginx/sites-enabled/zz-pesoboi
sudo nginx -t && sudo systemctl reload nginx
```

Para ver o token e colocá-lo no `.env` do notebook:
`sudo cat /opt/pesoboi/config/.env`.

### Domínio

O notebook precisa achar o servidor pela internet com HTTPS (o token viaja
em cada envio). Na Cloudflare, crie **só** o registro novo:

- `A` `pesoboi` → `45.40.99.58`, nuvem cinza (DNS only).

**Não mexa** nos registros de `datumagro.com.br` e `www`: o site e o download
do app continuam no Railway. Depois que `pesoboi.datumagro.com.br` responder:
`sudo certbot --nginx -d pesoboi.datumagro.com.br`.

### Dia a dia

```sh
systemctl status pesoboi-servidor                      # está de pé?
journalctl -u pesoboi-retreino -n 20                   # resultado dos últimos retreinos
sudo -u pesoboi tail -5 /opt/pesoboi/dados/modelos/historico.jsonl
sudo systemctl start pesoboi-retreino                  # retreinar agora
```

Forçar retreino mesmo sem amostra nova: apague
`/opt/pesoboi/dados/modelos/ultimo_ciclo.json` e rode
`sudo systemctl start pesoboi-retreino`.

Voltar para uma versão anterior: não há comando pronto. O notebook segue o
que `modelos/atual.json` aponta; cada versão fica em `modelos/vNNNN/` com o
seu `metricas.json`. Débito registrado em `docs/debitos.md`.

### Backup

`/opt/pesoboi/dados` é o trabalho de campo inteiro. Copie para fora do
servidor de tempos em tempos:

```sh
rsync -av monitoratrek@45.40.99.58:/opt/pesoboi/dados/ ./backup-pesoboi/   # precisa de leitura: sudo chmod -R o+rX /opt/pesoboi/dados, ou rode como root
```

### Remover

```sh
sudo systemctl disable --now pesoboi-servidor pesoboi-retreino.timer
sudo rm /etc/systemd/system/pesoboi-servidor.service /etc/systemd/system/pesoboi-retreino.*
sudo rm /etc/nginx/sites-enabled/zz-pesoboi /etc/nginx/sites-available/pesoboi
sudo nginx -t && sudo systemctl reload nginx
sudo rm -r /opt/pesoboi && sudo userdel pesoboi     # apaga os dados: faça backup antes
```

## Testes

`python -m unittest discover -s tests -t .`: 37 testes [executado em
08/10/2026, Python 3.14, todos passando]. Os de auto-aprimoramento
(`tests/test_auto_aprimoramento.py`) cobrem: uma amostra por passagem e o
brinco que não passa para o próximo boi; ligação passagem ↔ balança na
janela; estimativa da câmera recusada como gabarito; servidor que não duplica
reenvio e recusa caminho/arquivo inválido; versão que piora não substitui; e o
ciclo completo notebook → servidor → retreino → modelo de volta. Verificado
também que os testes falham quando a limpeza do brinco ou a trava contra
piora são removidas.

Não verificado: com câmeras reais, rede real do curral e no servidor
(instalação pendente).
