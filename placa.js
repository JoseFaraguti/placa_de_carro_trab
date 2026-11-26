// Processamento da imagem com OpenCV.js
// pre-processamento -> localizacao da placa -> segmentacao dos caracteres

const LARGURA = 800;
const PLACA_W = 520;
const PLACA_H = 170; // placa tem 40 x 13 cm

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
      if (aprox.rows === 4 && cv.isContourConvex(aprox) && prop > 1.8 && prop < 6) {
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
    if (prop > 2 && prop < 8 && r.width > img.cols * 0.08 && r.height > 10 &&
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
  for (const c of porBorda.concat(porRegiao)) {
    if (!lista.some(o => sobreposicao(o.rect, c.rect) > 0.6)) lista.push(c);
  }

  // se nada funcionar usa a area do retangulo guia da tela
  const gw = Math.round(img.cols * 0.8);
  const gh = Math.round(gw / 3);
  lista.push({
    rect: { x: Math.round(img.cols * 0.1), y: Math.round((img.rows - gh) / 2), width: gw, height: gh },
    guia: true
  });

  return lista;
}

function recortar(img, cand) {
  const saida = new cv.Mat();

  if (cand.pontos) {
    // corrige a perspectiva deixando a placa "de frente"
    const [a, b, c, d] = ordenarPontos(cand.pontos);
    const origem = cv.matFromArray(4, 1, cv.CV_32FC2, [a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y]);
    const destino = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, PLACA_W, 0, PLACA_W, PLACA_H, 0, PLACA_H]);
    const M = cv.getPerspectiveTransform(origem, destino);
    cv.warpPerspective(img, saida, M, new cv.Size(PLACA_W, PLACA_H));
    origem.delete();
    destino.delete();
    M.delete();
    return saida;
  }

  const r = cand.rect;
  const mx = cand.guia ? 0 : Math.round(r.width * 0.04);
  const my = cand.guia ? 0 : Math.round(r.height * 0.15);
  const x = Math.max(0, r.x - mx);
  const y = Math.max(0, r.y - my);
  const w = Math.min(img.cols - x, r.width + mx * 2);
  const h = Math.min(img.rows - y, r.height + my * 2);

  const roi = img.roi(new cv.Rect(x, y, w, h));
  cv.resize(roi, saida, new cv.Size(PLACA_W, Math.round(PLACA_W * h / w)), 0, 0, cv.INTER_CUBIC);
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

  const binaria = new cv.Mat();
  cv.threshold(realce, binaria, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU);
  cinza.delete();
  realce.delete();

  const H = binaria.rows;
  const W = binaria.cols;
  const contornos = new cv.MatVector();
  const hierarquia = new cv.Mat();
  cv.findContours(binaria, contornos, hierarquia, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);

  let caixas = [];
  for (let i = 0; i < contornos.size(); i++) {
    const c = contornos.get(i);
    const r = cv.boundingRect(c);
    c.delete();
    const prop = r.height / r.width;
    if (r.height > H * 0.25 && r.height < H * 0.95 && r.width > W * 0.015 && r.width < W * 0.35 &&
        prop > 0.6 && prop < 10) {
      caixas.push(r);
    }
  }
  contornos.delete();
  hierarquia.delete();

  // tira os buracos de letras como O, B, 8 (caixa dentro de outra)
  caixas = caixas.filter(a => !caixas.some(b => b !== a && b.width * b.height > a.width * a.height && dentro(a, b)));

  // os caracteres tem praticamente a mesma altura e ficam na mesma linha
  if (caixas.length > 2) {
    const alt = mediana(caixas.map(c => c.height));
    const meio = mediana(caixas.map(c => c.y + c.height / 2));
    caixas = caixas.filter(c => Math.abs(c.height - alt) < alt * 0.3 && Math.abs(c.y + c.height / 2 - meio) < alt * 0.4);
  }
  caixas.sort((a, b) => a.x - b.x);

  const desenho = placa.clone();
  for (const c of caixas) {
    cv.rectangle(desenho, new cv.Point(c.x, c.y), new cv.Point(c.x + c.width, c.y + c.height), [0, 200, 0, 255], 2);
  }

  // monta uma imagem so com os caracteres, sem faixa azul, borda etc
  const soLetras = cv.Mat.zeros(H, W, cv.CV_8UC1);
  if (caixas.length >= 3) {
    for (const c of caixas) {
      const de = binaria.roi(c);
      const para = soLetras.roi(c);
      de.copyTo(para);
      de.delete();
      para.delete();
    }
  } else {
    binaria.copyTo(soLetras);
  }
  cv.bitwise_not(soLetras, soLetras);

  const limpa = new cv.Mat();
  cv.copyMakeBorder(soLetras, limpa, 20, 20, 20, 20, cv.BORDER_CONSTANT, [255, 255, 255, 255]);
  soLetras.delete();

  return { binaria, desenho, limpa, qtd: caixas.length };
}

function desenharLocalizacao(img, candidatos, escolhido) {
  const tela = img.clone();
  for (const c of candidatos) {
    if (c.guia) continue;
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

function corrigirPlaca(textoOCR) {
  const limpo = textoOCR.toUpperCase().replace(/[^A-Z0-9]/g, '');

  // testa cada sequencia de 7 caracteres ate achar uma no formato de placa
  for (let i = 0; i + 7 <= limpo.length; i++) {
    const placa = ajustarPosicoes(limpo.substr(i, 7));
    if (MERCOSUL.test(placa)) return { texto: placa, valida: true, tipo: 'Mercosul' };
    if (ANTIGA.test(placa)) return { texto: placa, valida: true, tipo: 'modelo antigo' };
  }
  return { texto: limpo.substr(0, 7), valida: false };
}

// 3 primeiras sao letras, a 4a e as 2 ultimas sao numeros
// a 5a pode ser letra (Mercosul) ou numero (antiga), entao fica como veio
function ajustarPosicoes(t) {
  let s = '';
  for (let i = 0; i < 7; i++) {
    const ch = t[i];
    if (i < 3) s += PARA_LETRA[ch] || ch;
    else if (i === 4) s += ch;
    else s += PARA_NUMERO[ch] || ch;
  }
  return s;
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

function dentro(a, b) {
  return a.x >= b.x && a.y >= b.y && a.x + a.width <= b.x + b.width && a.y + a.height <= b.y + b.height;
}

function mediana(valores) {
  const v = valores.slice().sort((a, b) => a - b);
  return v[Math.floor(v.length / 2)];
}
