# Leitor de Placas - OpenCV e OCR

Atividade 03 da disciplina de Computação Gráfica e Processamento de Imagem.

A ideia é simular uma câmera na entrada de um estacionamento: o celular captura a imagem do carro,
o programa localiza a placa e converte os caracteres em texto (ex: `FJB4E12`). Cada leitura válida
fica registrada com o horário em "Entradas registradas".

Roda direto no navegador, sem instalar nada:

- [OpenCV.js](https://docs.opencv.org/4.10.0/opencv.js) para o processamento da imagem
- [Tesseract.js](https://github.com/naptha/tesseract.js) para o OCR

## Etapas

**1. Pré-processamento**
- conversão para escala de cinza
- ajuste de contraste com CLAHE (equalização de histograma adaptativa)
- redução de ruído com filtro de mediana
- filtro passa-baixa (Gaussiano 5x5)
- filtro passa-alta (kernel `[-1 -1 -1; -1 8 -1; -1 -1 -1]`)

**2. Localização da placa**
- detecção de bordas com Canny
- busca de contornos com 4 lados e proporção parecida com a da placa (40 x 13 cm, mais ou menos 3:1)
- busca de regiões com bastante detalhe (passa-alta + fechamento morfológico), para quando a borda da placa não aparece
- descarte de regiões pequenas demais (parafusos, farol, logotipo)
- recorte da região na imagem em resolução original, com correção de perspectiva quando os 4 cantos são encontrados
- a área do retângulo guia da tela sempre entra como mais uma tentativa

**3. Reconhecimento dos caracteres**
- realce (imagem + passa-alta) da escala de cinza e do canal mínimo (menor valor entre R, G e B,
  em que a letra colorida da Mercosul - vermelha, azul, verde, dourada - fica escura no fundo branco)
- binarização de três jeitos, nas duas polaridades
  (letra escura em fundo claro e letra clara em fundo escuro, como na placa vermelha):
  Otsu, Otsu + abertura morfológica (separa letra encostada na moldura) e limiar adaptativo
- segmentação dos caracteres por contornos, filtrando por altura, proporção e alinhamento,
  e quebrando a linha nos espaços grandes (isso tira a faixa azul, o "BRASIL", o nome da cidade,
  a moldura e textos do carro ao lado da placa)
- detecção da faixa azul acima das letras para saber se a placa é Mercosul
  (se qualquer recorte encontrar a faixa, vale para todas as leituras)
- OCR só da linha de caracteres, aceitando apenas A-Z e 0-9
- correção pelo formato da placa: Mercosul `AAA0A00` ou antiga `AAA0000`
  (ex: se vier `0` numa posição que só pode ser letra, vira `O`), escolhendo o trecho
  que precisa de menos trocas
- cada região candidata é lida e a resposta final sai das leituras válidas de letra maior,
  por votação

Todas as etapas aparecem na página, em "Etapas do processamento".

## Como usar

1. Abrir o site no celular (Chrome ou Safari) e permitir o acesso à câmera.
2. Enquadrar a placa dentro do retângulo tracejado. Se a câmera do celular permitir,
   aparece um controle de **Zoom** para ajustar a distância.
3. Tocar em **Capturar**, ou marcar **Leitura automática** para ele ficar analisando sozinho
   (como uma câmera fixa na entrada do estacionamento).

Também dá para usar uma foto já tirada em **Abrir foto**.

Dicas: boa iluminação, placa de frente e ocupando boa parte do retângulo.

## Publicar no GitHub Pages

1. Criar um repositório público no GitHub.
2. Enviar os arquivos `index.html`, `estilo.css`, `app.js`, `placa.js` e este `README.md`
   (dá para arrastar direto em "Add file > Upload files").
3. Em **Settings > Pages**, escolher **Deploy from a branch**, branch `main`, pasta `/ (root)` e salvar.
4. Depois de 1 ou 2 minutos o site fica em `https://SEU-USUARIO.github.io/NOME-DO-REPOSITORIO/`.

A câmera só funciona em HTTPS (o GitHub Pages já é) ou em `localhost`.
Abrindo o `index.html` direto do computador a câmera pode não funcionar, mas o "Abrir foto" funciona.

## Integrantes

-
-
-
