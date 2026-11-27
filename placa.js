// Processamento da imagem com OpenCV.js
// pre-processamento -> localizacao da placa -> segmentacao dos caracteres

const LARGURA = 800;
const PLACA_W = 520;
const PLACA_H = 170; // placa tem 40 x 13 cm
const ALTURA_LETRA_OCR = 48; // altura das letras na imagem que vai pro OCR

const MERCOSUL = /^[A-Z]{3}[0-9][A-Z][0-9]{2}$/;
const ANTIGA = /^[A-Z]{3}[0-9]{4}$/;

// trocas comuns que o OCR faz entre letra e numero
const PARA_LETRA = { '0': 'O', '1': 'I', '2': 'Z', '4': 'A', '5': 'S', '6': 'G', '7': 'T', '8': 'B' };
const PARA_NUMERO = { 'O': '0', 'Q': '0', 'D': '0', 'U': '0', 'I': '1', 'L': '1', 'J': '1', 'Z': '2', 'A': '4', 'S': '5', 'G': '6', 'T': '7', 'B': '8' };

function mostrar(id, mat) {
  cv.imshow(id, mat);
}

function redimensionar(src) {
  const escala = LARGURA / src.cols;
  const dst = new cv.Mat();
  const tamanho = new cv.Size(LARGURA, Math.round(src.rows * escala));
  cv.resize(src, dst, tamanho, 0, 0, escala < 1 ? cv.INTER_AREA : cv.INTER_LINEAR);
  return dst;
}

function preProcessar(img) {
  const p = {};

  p.cinza = new cv.Mat();
  cv.cvtColor(img, p.cinza, cv.COLOR_RGBA2GRAY);
  mostrar('etapa-cinza', p.cinza);

  p.contraste = new cv.Mat();
  const clahe = new cv.CLAHE(2.0, new cv.Size(8, 8));
  clahe.apply(p.cinza, p.contraste);
  clahe.delete();
  mostrar('etapa-contraste', p.contraste);

  p.semRuido = new cv.Mat();
  cv.medianBlur(p.contraste, p.semRuido, 3);
  mostrar('etapa-ruido', p.semRuido);

  p.suave = new cv.Mat();
  cv.GaussianBlur(p.semRuido, p.suave, new cv.Size(5, 5), 0);
  mostrar('etapa-passabaixa', p.suave);

  // mesmo kernel passa-alta da aula
  const k = cv.matFromArray(3, 3, cv.CV_32F, [-1, -1, -1, -1, 8, -1, -1, -1, -1]);
  const tmp = new cv.Mat();
  p.passaAlta = new cv.Mat();
  cv.filter2D(p.suave, tmp, cv.CV_16S, k);
  cv.convertScaleAbs(tmp, p.passaAlta, 2, 0);
  k.delete();
  tmp.delete();
  mostrar('etapa-passaalta', p.passaAlta);

  return p;
}

function localizarPlaca(img, p) {
  const areaTotal = img.cols * img.rows;
  // a placa precisa ter um tamanho minimo pra dar pra ler as letras
  // (isso tambem descarta parafusos, farol, logotipo etc)
  const larguraMin = img.cols * 0.12;
  const porBorda = [];
  const porRegiao = [];

  // 1) bordas + contornos com 4 lados e formato de placa
  const bordas = new cv.Mat();
  cv.Canny(p.suave, bordas, 50, 150);
  const k3 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3));
  cv.dilate(bordas, bordas, k3);
  k3.delete();
  mostrar('etapa-bordas', bordas);

  let contornos = new cv.MatVector();
  let hierarquia = new cv.Mat();
  cv.findContours(bordas, contornos, hierarquia, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);

  for (let i = 0; i < contornos.size(); i++) {
    const c = contornos.get(i);
    const area = cv.contourArea(c);
    if (area > areaTotal * 0.003) {
      const aprox = new cv.Mat();
      cv.approxPolyDP(c, aprox, 0.03 * cv.arcLength(c, true), true);
      const r = cv.boundingRect(aprox);
      const prop = r.width / r.height;
      if (aprox.rows === 4 && cv.isContourConvex(aprox) && prop > 1.8 && prop < 6 && r.width >= larguraMin) {
        const d = aprox.data32S;
        porBorda.push({
          rect: r,
          pontos: [{ x: d[0], y: d[1] }, { x: d[2], y: d[3] }, { x: d[4], y: d[5] }, { x: d[6], y: d[7] }],
          nota: area * (1 - Math.min(Math.abs(prop - 3.1) / 3.1, 0.9))
        });
      }
      aprox.delete();
    }
    c.delete();
  }
  contornos.delete();
  hierarquia.delete();
  bordas.delete();

  // 2) regioes com muito detalhe (letras) a partir do passa-alta
  const regioes = new cv.Mat();
  cv.threshold(p.passaAlta, regioes, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
  const kFechar = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(21, 5));
  const kAbrir = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5));
  cv.morphologyEx(regioes, regioes, cv.MORPH_CLOSE, kFechar);
  cv.morphologyEx(regioes, regioes, cv.MORPH_OPEN, kAbrir);
  kFechar.delete();
  kAbrir.delete();
  mostrar('etapa-regioes', regioes);

  contornos = new cv.MatVector();
  hierarquia = new cv.Mat();
  cv.findContours(regioes, contornos, hierarquia, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

  for (let i = 0; i < contornos.size(); i++) {
    const c = contornos.get(i);
    const r = cv.boundingRect(c);
    const prop = r.width / r.height;
    const preenchimento = cv.contourArea(c) / (r.width * r.height);
    if (prop > 2 && prop < 8 && r.width >= larguraMin && r.height > 10 &&
        r.height < img.rows * 0.35 && preenchimento > 0.45) {
      porRegiao.push({ rect: r, nota: r.width * r.height });
    }
    c.delete();
  }
  contornos.delete();
  hierarquia.delete();
  regioes.delete();

  porBorda.sort((a, b) => b.nota - a.nota);
  porRegiao.sort((a, b) => b.nota - a.nota);

  const lista = [];

  // foto que ja e so a placa (recortada): a imagem inteira e a primeira tentativa
  const propImagem = img.cols / img.rows;
  if (propImagem > 1.9 && propImagem < 5.5) {
    lista.push({ rect: { x: 0, y: 0, width: img.cols, height: img.rows }, inteira: true });
  }

  for (const c of porBorda.concat(porRegiao)) {
    if (!lista.some(o => sobreposicao(o.rect, c.rect) > 0.6)) lista.push(c);
  }

  // se nada funcionar usa a area do retangulo guia da tela
  lista.push({ rect: retanguloGuia(img.cols, img.rows), guia: true });

  return lista;
}

// mesma posicao do retangulo tracejado do css (.guia): 80% da largura, proporcao 3:1, centralizado
function retanguloGuia(largura, altura) {
  const gw = Math.round(largura * 0.8);
  const gh = Math.min(altura, Math.round(gw / 3));
  return { x: Math.round(largura * 0.1), y: Math.round((altura - gh) / 2), width: gw, height: gh };
}

// recorta do "src" (imagem na resolucao original) o candidato achado na imagem reduzida
// fator = largura original / largura reduzida
function recortar(src, cand, fator) {
  const saida = new cv.Mat();

  if (cand.pontos) {
    // abre um pouco os cantos pra nao cortar letra encostada na borda
    const pts = ordenarPontos(cand.pontos);
    const cx = pts.reduce((s, q) => s + q.x, 0) / 4;
    const cy = pts.reduce((s, q) => s + q.y, 0) / 4;
    const [a, b, c, d] = pts.map(q => ({ x: (cx + (q.x - cx) * 1.05) * fator, y: (cy + (q.y - cy) * 1.08) * fator }));

    // corrige a perspectiva deixando a placa "de frente"
    const origem = cv.matFromArray(4, 1, cv.CV_32FC2, [a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y]);
    const destino = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, PLACA_W, 0, PLACA_W, PLACA_H, 0, PLACA_H]);
    const M = cv.getPerspectiveTransform(origem, destino);
    cv.warpPerspective(src, saida, M, new cv.Size(PLACA_W, PLACA_H), cv.INTER_LINEAR, cv.BORDER_REPLICATE);
    origem.delete();
    destino.delete();
    M.delete();
    return saida;
  }

  const r = cand.rect;
  const fixo = cand.guia || cand.inteira;
  const mx = fixo ? 0 : r.width * 0.06;
  const my = fixo ? 0 : r.height * 0.25;
  const x = Math.max(0, Math.round((r.x - mx) * fator));
  const y = Math.max(0, Math.round((r.y - my) * fator));
  const w = Math.min(src.cols - x, Math.round((r.width + mx * 2) * fator));
  const h = Math.min(src.rows - y, Math.round((r.height + my * 2) * fator));

  const roi = src.roi(new cv.Rect(x, y, w, h));
  cv.resize(roi, saida, new cv.Size(PLACA_W, Math.max(1, Math.round(PLACA_W * h / w))), 0, 0,
    w > PLACA_W ? cv.INTER_AREA : cv.INTER_CUBIC);
  roi.delete();
  return saida;
}

function segmentar(placa) {
  const cinza = new cv.Mat();
  cv.cvtColor(placa, cinza, cv.COLOR_RGBA2GRAY);

  // realce (imagem + passa-alta) pra deixar a borda das letras mais nitida
  const k = cv.matFromArray(3, 3, cv.CV_32F, [0, -1, 0, -1, 5, -1, 0, -1, 0]);
  const realce = new cv.Mat();
  cv.filter2D(cinza, realce, cv.CV_8U, k);
  k.delete();
  cinza.delete();

  // testa algumas binarizacoes e fica com a que forma a linha de caracteres
  // mais parecida com uma placa
  let escolhida = null;
  for (const bin of binarizacoes(realce)) {
    const caixas = acharCaracteres(bin);
    const nota = caixas.length ? notaTrecho(caixas, bin.cols, bin.rows) : -99;
    if (!escolhida || nota > escolhida.nota) {
      if (escolhida) escolhida.binaria.delete();
      escolhida = { binaria: bin, caixas, nota };
    } else {
      bin.delete();
    }
  }
  realce.delete();

  const { binaria, caixas } = escolhida;
  const mercosul = temFaixaAzul(placa, caixas);
  const H = binaria.rows;
  const W = binaria.cols;

  const desenho = placa.clone();
  for (const c of caixas) {
    cv.rectangle(desenho, new cv.Point(c.x, c.y), new cv.Point(c.x + c.width, c.y + c.height), [0, 200, 0, 255], 2);
  }

  // monta uma imagem so com os caracteres, sem faixa azul, borda, nome da cidade etc
  const soLetras = cv.Mat.zeros(H, W, cv.CV_8UC1);
  let area = new cv.Rect(0, 0, W, H);
  if (caixas.length >= 3) {
    for (const c of caixas) {
      const de = binaria.roi(c);
      const para = soLetras.roi(c);
      de.copyTo(para);
      de.delete();
      para.delete();
    }
    // corta so a linha dos caracteres, com uma folga em volta
    const alt = mediana(caixas.map(c => c.height));
    const x1 = Math.max(0, Math.min(...caixas.map(c => c.x)) - Math.round(alt * 0.3));
    const y1 = Math.max(0, Math.min(...caixas.map(c => c.y)) - Math.round(alt * 0.2));
    const x2 = Math.min(W, Math.max(...caixas.map(c => c.x + c.width)) + Math.round(alt * 0.3));
    const y2 = Math.min(H, Math.max(...caixas.map(c => c.y + c.height)) + Math.round(alt * 0.2));
    area = new cv.Rect(x1, y1, x2 - x1, y2 - y1);
  } else {
    binaria.copyTo(soLetras);
  }
  cv.bitwise_not(soLetras, soLetras);

  // deixa as letras sempre com a mesma altura pro OCR
  const linha = soLetras.roi(area);
  const altLetra = caixas.length >= 3 ? mediana(caixas.map(c => c.height)) : H * 0.6;
  const escala = ALTURA_LETRA_OCR / altLetra;
  const redim = new cv.Mat();
  cv.resize(linha, redim, new cv.Size(Math.max(1, Math.round(area.width * escala)), Math.max(1, Math.round(area.height * escala))), 0, 0, cv.INTER_AREA);
  cv.threshold(redim, redim, 127, 255, cv.THRESH_BINARY);
  linha.delete();
  soLetras.delete();

  const limpa = new cv.Mat();
  cv.copyMakeBorder(redim, limpa, 16, 16, 16, 16, cv.BORDER_CONSTANT, [255, 255, 255, 255]);
  redim.delete();

  return { binaria, desenho, limpa, caixas, qtd: caixas.length, mercosul };
}

// a placa pode ter letra escura em fundo claro (Mercosul, cinza antiga) ou letra clara
// em fundo escuro (vermelha, preta), entao testa as duas polaridades:
// - Otsu (limiar unico pra imagem toda)
// - Otsu + abertura morfologica (separa letra encostada na moldura ou em outra letra)
// - limiar adaptativo (limiar local; ajuda quando o recorte pega parte do carro)
function binarizacoes(realce) {
  const H = realce.rows;
  const lista = [];

  const tam = Math.max(3, Math.round(H / 40) | 1);
  const kAbre = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(tam, tam));
  for (const tipo of [cv.THRESH_BINARY_INV, cv.THRESH_BINARY]) {
    const bin = new cv.Mat();
    cv.threshold(realce, bin, 0, 255, tipo + cv.THRESH_OTSU);
    lista.push(bin);
    const aberta = new cv.Mat();
    cv.morphologyEx(bin, aberta, cv.MORPH_OPEN, kAbre);
    lista.push(aberta);
  }
  kAbre.delete();

  const bloco = Math.max(11, Math.round(H / 4) | 1);
  const invertida = new cv.Mat();
  cv.bitwise_not(realce, invertida);
  for (const fonte of [realce, invertida]) {
    const bin = new cv.Mat();
    cv.adaptiveThreshold(fonte, bin, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, bloco, 10);
    lista.push(bin);
  }
  invertida.delete();

  return lista;
}

// placa Mercosul tem a faixa azul logo acima dos caracteres
function temFaixaAzul(placa, caixas) {
  if (caixas.length < 3) return false;
  const alt = mediana(caixas.map(c => c.height));
  const topo = Math.min(...caixas.map(c => c.y));
  const x1 = caixas[0].x;
  const x2 = caixas[caixas.length - 1].x + caixas[caixas.length - 1].width;
  const y1 = Math.max(0, Math.round(topo - alt * 0.55));
  const y2 = Math.max(0, Math.round(topo - alt * 0.2));
  if (y2 - y1 < 3 || x2 - x1 < 3) return false;

  const roi = placa.roi(new cv.Rect(x1, y1, x2 - x1, y2 - y1));
  const rgb = new cv.Mat();
  const hsv = new cv.Mat();
  cv.cvtColor(roi, rgb, cv.COLOR_RGBA2RGB);
  cv.cvtColor(rgb, hsv, cv.COLOR_RGB2HSV);
  // azul no HSV do OpenCV: matiz ~100-130 (escala 0-180), saturado
  const baixo = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [95, 80, 40, 0]);
  const alto = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [130, 255, 255, 255]);
  const azul = new cv.Mat();
  cv.inRange(hsv, baixo, alto, azul);
  const fracao = cv.countNonZero(azul) / (azul.rows * azul.cols);
  [roi, rgb, hsv, baixo, alto, azul].forEach(m => m.delete());
  return fracao > 0.3;
}

// acha as manchas brancas da imagem binaria que podem ser caracteres
function acharCaracteres(bin) {
  const H = bin.rows;
  const W = bin.cols;
  const contornos = new cv.MatVector();
  const hierarquia = new cv.Mat();
  // RETR_CCOMP separa em 2 niveis: contorno externo de cada mancha e os buracos dela
  // (miolo do O, B, 8...). Os buracos nao interessam.
  cv.findContours(bin, contornos, hierarquia, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE);
  const hier = hierarquia.data32S;

  const caixas = [];
  for (let i = 0; i < contornos.size(); i++) {
    if (hier[i * 4 + 3] !== -1) continue; // e buraco de outra mancha
    const c = contornos.get(i);
    const r = cv.boundingRect(c);
    c.delete();
    const prop = r.height / r.width;
    // prop baixa ainda pode ser duas letras grudadas
    if (r.height > H * 0.15 && r.height < H * 0.95 && r.width > W * 0.01 && r.width < W * 0.3 &&
        prop > 0.3 && prop < 12) {
      caixas.push(r);
    }
  }
  contornos.delete();
  hierarquia.delete();

  return melhorLinha(caixas, W, H);
}

// os caracteres da placa tem praticamente a mesma altura e ficam na mesma linha.
// monta cada linha possivel, quebra nos espacos grandes (texto do carro do lado da placa)
// e fica com o trecho mais parecido com uma placa e mais perto do centro do recorte
function melhorLinha(caixas, W, H) {
  let melhor = [];
  let melhorNota = -Infinity;
  const vistos = new Set();
  for (const ref of caixas) {
    if (ref.height / ref.width < 0.9) continue; // a referencia tem que ter cara de letra
    const meio = ref.y + ref.height / 2;
    const grupo = caixas.filter(c => Math.abs(c.height - ref.height) < ref.height * 0.2 &&
      Math.abs(c.y + c.height / 2 - meio) < ref.height * 0.3);
    const chave = grupo.map(c => caixas.indexOf(c)).join(',');
    if (vistos.has(chave)) continue;
    vistos.add(chave);

    for (const trecho of separarTrechos(completarLinha(grupo, caixas))) {
      const nota = notaTrecho(trecho, W, H);
      if (nota > melhorNota) {
        melhorNota = nota;
        melhor = trecho;
      }
    }
  }
  return melhor;
}

// letra grudada num parafuso, na moldura ou no friso fica mais alta que as outras.
// se ela cobre a linha inteira e tem largura de letra, entra so a parte que esta na linha
function completarLinha(grupo, caixas) {
  if (grupo.length < 3) return grupo.slice().sort((a, b) => a.x - b.x);
  const topo = mediana(grupo.map(c => c.y));
  const base = mediana(grupo.map(c => c.y + c.height));
  const alt = base - topo;
  const largMax = Math.max(...grupo.map(c => c.width));
  const extras = [];
  for (const c of caixas) {
    if (grupo.includes(c)) continue;
    const meioX = c.x + c.width / 2;
    if (c.y <= topo + alt * 0.15 && c.y + c.height >= base - alt * 0.15 && c.height < alt * 1.8 &&
        c.width < largMax * 1.3 && !grupo.some(m => meioX > m.x && meioX < m.x + m.width)) {
      const y1 = Math.max(c.y, topo - 2);
      const y2 = Math.min(c.y + c.height, base + 2);
      extras.push({ x: c.x, y: y1, width: c.width, height: y2 - y1 });
    }
  }
  return grupo.concat(extras).sort((a, b) => a.x - b.x);
}

// entre as letras da placa o espaco e pequeno; um espaco maior que a altura da letra
// separa a placa de outro texto na mesma altura
function separarTrechos(linha) {
  if (linha.length < 2) return [linha];
  const alt = mediana(linha.map(c => c.height));
  const trechos = [[linha[0]]];
  for (let i = 1; i < linha.length; i++) {
    const ant = linha[i - 1];
    if (linha[i].x - (ant.x + ant.width) > alt) trechos.push([]);
    trechos[trechos.length - 1].push(linha[i]);
  }
  return trechos;
}

// quantidade de caracteres manda; a distancia ate o centro so desempata
function notaTrecho(trecho, W, H) {
  const x1 = trecho[0].x;
  const x2 = trecho[trecho.length - 1].x + trecho[trecho.length - 1].width;
  const cy = mediana(trecho.map(c => c.y + c.height / 2));
  const distancia = Math.abs((x1 + x2) / 2 - W / 2) / W + Math.abs(cy - H / 2) / H;
  return notaLinha(trecho) - distancia;
}

// placa tem 7 caracteres
function notaLinha(caixas) {
  const n = caixas.length;
  return n <= 7 ? n : Math.max(0, 14 - n);
}

function desenharLocalizacao(img, candidatos, escolhido) {
  const tela = img.clone();
  for (const c of candidatos) {
    if (c.guia || c.inteira) continue;
    const r = c.rect;
    cv.rectangle(tela, new cv.Point(r.x, r.y), new cv.Point(r.x + r.width, r.y + r.height), [255, 200, 0, 255], 1);
  }
  if (escolhido.pontos) {
    const pts = ordenarPontos(escolhido.pontos);
    for (let i = 0; i < 4; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % 4];
      cv.line(tela, new cv.Point(a.x, a.y), new cv.Point(b.x, b.y), [0, 255, 0, 255], 3);
    }
  } else {
    const r = escolhido.rect;
    cv.rectangle(tela, new cv.Point(r.x, r.y), new cv.Point(r.x + r.width, r.y + r.height), [0, 255, 0, 255], 3);
  }
  mostrar('etapa-contornos', tela);
  tela.delete();
}

function corrigirPlaca(textoOCR, qtdCaracteres, mercosul) {
  const limpo = textoOCR.toUpperCase().replace(/[^A-Z0-9]/g, '');

  // placa tem 7 caracteres; uma linha bem maior que isso e outro texto
  // (nome da cidade, adesivo, letreiro), nao a placa
  const parecePlaca = limpo.length <= 9 && qtdCaracteres >= 5 && qtdCaracteres <= 9;

  // testa cada sequencia de 7 caracteres e fica com a que fecha o formato de placa
  // trocando menos letra/numero (ex: em "EXAFZ7722" o certo e "AFZ7722", sem troca,
  // e nao "XAF2772", que precisou trocar Z por 2). Mais de 2 trocas e chute demais
  // (ex: "POLICIA" viraria "POL1C14").
  let melhor = null;
  for (let i = 0; parecePlaca && i + 7 <= limpo.length; i++) {
    const trecho = limpo.substr(i, 7);
    const placa = ajustarPosicoes(trecho, mercosul);
    const tipo = MERCOSUL.test(placa) ? 'Mercosul' : (!mercosul && ANTIGA.test(placa)) ? 'modelo antigo' : null;
    if (!tipo) continue;
    let trocas = 0;
    for (let j = 0; j < 7; j++) if (placa[j] !== trecho[j]) trocas++;
    if (trocas <= 2 && (!melhor || trocas < melhor.trocas)) melhor = { texto: placa, valida: true, tipo, trocas };
  }
  return melhor || { texto: limpo.substr(0, 7), valida: false };
}

// 3 primeiras sao letras, a 4a e as 2 ultimas sao numeros
// a 5a e letra na Mercosul e numero na antiga; se a faixa azul nao foi vista, fica como veio
function ajustarPosicoes(t, mercosul) {
  let s = '';
  for (let i = 0; i < 7; i++) {
    const ch = t[i];
    if (i < 3) s += PARA_LETRA[ch] || ch;
    else if (i === 4) s += mercosul ? (PARA_LETRA[ch] || ch) : ch;
    else s += PARA_NUMERO[ch] || ch;
  }
  return s;
}

// altura (em pixels da imagem original) que corresponde a 1 pixel do recorte
function escalaRecorte(cand, fator, recorte) {
  if (cand.pontos) return (cand.rect.height * 1.08 * fator) / recorte.rows;
  const margem = cand.guia || cand.inteira ? 1 : 1.5;
  return (cand.rect.height * margem * fator) / recorte.rows;
}

function ordenarPontos(pts) {
  const soma = pts.map(p => p.x + p.y);
  const dif = pts.map(p => p.y - p.x);
  return [
    pts[soma.indexOf(Math.min(...soma))], // sup esquerdo
    pts[dif.indexOf(Math.min(...dif))],   // sup direito
    pts[soma.indexOf(Math.max(...soma))], // inf direito
    pts[dif.indexOf(Math.max(...dif))]    // inf esquerdo
  ];
}

function sobreposicao(a, b) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a.width * a.height + b.width * b.height - inter);
}

function mediana(valores) {
  const v = valores.slice().sort((a, b) => a - b);
  return v[Math.floor(v.length / 2)];
}
