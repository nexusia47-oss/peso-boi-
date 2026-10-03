# Precisão do peso por câmera

## Resposta curta (03/10/2026)

**Hoje não se sabe a precisão, porque ainda não existe nenhuma medição real.**
A base de treino está vazia: as duas únicas linhas eram de um teste de bancada
(objeto de 24,75 cm, 75,5 kg) e foram retiradas para `data/descartado_teste/`.
Não há modelo treinado (`models/modelo_peso_boi.json` não existe).

O peso que o sistema mostra hoje vem da **fórmula de Schaeffer** com o
perímetro do tórax **estimado pela silhueta** (`src/heuristic_weight.py`). O
app marca esse peso como "estimativa aproximada".

## Dá para chegar a 1 @ (15 kg) de erro?

1 @ = 15 kg. Num boi gordo de 500 kg, isso é **3 %** de erro.

O que a pesquisa publicada mediu, sempre com peso real de balança:

| Abordagem | Erro médio relatado |
|---|---|
| Fórmula de Schaeffer com **fita métrica** no animal | cerca de ±5 % (≈ 25 kg em 500 kg); pior em zebuínos e nos extremos de peso |
| Câmera 2D com rede neural (uma vista) | 17 a 22 kg (5 a 6 %) |
| Duas vistas 2D (lateral + superior, como o PesoBoi) | 2,8 % de erro médio em um estudo, máximo 6 % |
| Câmera 3D / profundidade (LiDAR, RGB-D) | 3 a 9 %; melhor caso ≈ 3 % (RMSE 10 kg) |

Leitura honesta:
- **1 @ de erro médio** é o que os melhores sistemas de pesquisa alcançam, com
  câmeras fixas, animal parado na mesma posição e centenas de bois de treino.
  É possível, mas é o teto, não o ponto de partida.
- **1 @ em todos os bois** (erro máximo) nenhum estudo citado garante.
- A fórmula atual, sem treino, deve ficar **pior** que os ±5 % da fita, porque
  além do erro da fórmula soma o erro de estimar o tórax pela imagem. Não
  verificado: falta medir.

## Como medir de verdade

Só existe uma forma: pesar bois na balança e comparar com o que a câmera
estimou, em **animais que não entraram no treino**.

1. Calibre as duas câmeras (`docs/operacao.md`).
2. Fase sem balança (opcional): meça perímetro e comprimento com fita no
   tronco e capture pelo painel; com ~30 bois rode
   `python -m src.train_morfometria`. Ele mostra o erro das medidas em cm,
   com e sem correção. Isso melhora a fórmula, mas **não mede o erro de peso**.
3. Com balança: cada pesagem pela tela **Pesagem no Tronco** do app (balança
   Bluetooth, PesoBoi ativo) grava fotos + peso real. Com ~100 bois rode
   `python -m src.train`. Ele imprime, para os bois fora do treino:

   ```
   Erro em 20 animal(is) que ficaram fora do treino:
     modelo treinado    média  14.2 kg (3.1%) · 55% dentro de 1 @ · pior 38 kg
     fórmula Schaeffer  média  31.0 kg (6.8%) · 25% dentro de 1 @ · pior 80 kg
   ```

   (números ilustrativos do formato, não resultados). O modelo só é salvo se
   errar menos que a fórmula.
4. "% dentro de 1 @" é a resposta à pergunta "a câmera acerta dentro de uma
   arroba?". Com menos de 20 animais no teste o script avisa que o número
   ainda varia muito.

## O que mais pesa na precisão

- **Calibração** de cada câmera (cm por pixel) e câmeras sempre na mesma
  posição; mexeu na câmera, recalibre (as amostras antigas ficam com a
  calibração antiga anotada no CSV).
- **Animal parado e inteiro na imagem**: o sistema espera estabilizar.
- **Enchimento do rúmen** (boi recém-saído do cocho pesa mais), raça e
  condição corporal: variam o peso sem mudar muito a silhueta.
- Quantidade e variedade de bois no treino (pesos, raças, categorias).

## Fontes

- [Computer vision-based livestock weight measurement: principles, methods, and challenges](https://www.oaepublish.com/articles/ir.2026.11)
- [Beef Cattle Body Weight Estimation Based on Dual-View RGB Images (MDPI Animals)](https://www.mdpi.com/2076-2615/16/16/2532)
- [Cattle Weight Estimation Using Fully and Weakly Supervised Segmentation from 2D Images](https://www.researchgate.net/publication/368802225_Cattle_Weight_Estimation_Using_Fully_and_Weakly_Supervised_Segmentation_from_2D_Images)
- [Body weight estimation of beef cattle with 3D deep learning model: PointNet++](https://www.sciencedirect.com/science/article/abs/pii/S0168169923005720)
- [Computer Vision-Based Measurement Techniques for Livestock Body Dimension and Weight: A Review](https://www.mdpi.com/2077-0472/14/2/306)
- [Accuracy of Schaeffer's formula in non-descript cattle (Bos indicus)](https://pjosr.com/index.php/pjs/article/view/233)
- [Comparison and reliability of techniques to estimate live cattle body weight](https://www.researchgate.net/publication/315520728_Comparison_and_reliability_of_techniques_to_estimate_live_cattle_body_weight)
