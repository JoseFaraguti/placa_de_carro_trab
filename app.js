// camera, botoes e OCR

const video = document.getElementById('camera');
const canvasCaptura = document.getElementById('captura');
const ctxCaptura = canvasCaptura.getContext('2d', { willReadFrequently: true });
const statusTxt = document.getElementById('status');
const btnCapturar = document.getElementById('btnCapturar');
const arquivo = document.getElementById('arquivo');
const automatico = document.getElementById('automatico');
const placaTexto = document.getElementById('placaTexto');
const placaInfo = document.getElementById('placaInfo');
const historico = document.getElementById('historico');

let opencvPronto = false;
let ocr = null;
let estadoCamera = 'aguardando';
let ocupado = false;
let loopLigado = false;
let ultimaPlaca = '';
let ultimoRegistro = 0;

// chamada pelo onload do opencv.js
function opencvCarregou() {
  const pronto = () => {
    opencvPronto = true;
    verificarPronto();
  };
  if (typeof cv.Mat === 'function') {
    pronto();
  } else if (cv instanceof Promise) {
    cv.then(modulo => {
      window.cv = modulo;
      pronto();
    });
  } else {
    cv.onRuntimeInitialized = pronto;
  }
}

async function carregarOCR() {
  try {
    const worker = await Tesseract.createWorker('eng');
    await worker.setParameters({
      tessedit_char_whitelist: 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
      tessedit_pageseg_mode: '7' // uma linha de texto
    });
    ocr = worker;
    verificarPronto();
  } catch (e) {
    console.error(e);
    statusTxt.textContent = 'Erro ao carregar o OCR. Confira a internet e recarregue a página.';
  }
}

function verificarPronto() {
  if (!opencvPronto) {
    statusTxt.textContent = 'Carregando OpenCV...';
    return;
  }
  if (!ocr) {
    statusTxt.textContent = 'Carregando OCR...';
    return;
  }
  btnCapturar.disabled = estadoCamera !== 'ok';
  automatico.disabled = estadoCamera !== 'ok';

  if (estadoCamera === 'ok') {
    statusTxt.textContent = 'Pronto! Enquadre a placa no retângulo e toque em Capturar.';
  } else if (estadoCamera === 'erro') {
    statusTxt.textContent = 'Pronto! Não consegui abrir a câmera, use "Abrir foto".';
  } else {
    statusTxt.textContent = 'Pronto! Aguardando permissão da câmera...';
  }
}

async function abrirCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    // acontece fora de HTTPS ou dentro de navegador de app (WhatsApp, Instagram...)
    console.warn('camera: getUserMedia indisponivel');
    estadoCamera = 'erro';
    verificarPronto();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
        advanced: [{ focusMode: 'continuous' }] // ignorado onde nao tem suporte
      },
      audio: false
    });
    video.srcObject = stream;
    // espera o primeiro quadro; se o play automatico for bloqueado,
    // o video volta a tocar no clique de Capturar
    await new Promise(ok => {
      if (video.readyState >= 1) ok();
      else video.addEventListener('loadedmetadata', ok, { once: true });
    });
    await video.play().catch(e => console.warn('play:', e));
    estadoCamera = 'ok';
  } catch (e) {
    console.warn('camera:', e);
    estadoCamera = 'erro';
  }
  verificarPronto();
}

function capturarFrame() {
  canvasCaptura.width = video.videoWidth;
  canvasCaptura.height = video.videoHeight;
  ctxCaptura.drawImage(video, 0, 0);
  return canvasCaptura;
}

async function analisar(canvas) {
  if (!opencvPronto || !ocr) {
    statusTxt.textContent = 'Aguarde, ainda carregando...';
    return;
  }
  if (ocupado) return;
  ocupado = true;
  if (!automatico.checked) statusTxt.textContent = 'Processando...';

  const inicio = performance.now();
  let original = null;
  let img = null;
  let pre = null;
  const tentativas = [];

  try {
    // a localizacao roda na imagem reduzida (mais rapido), mas o recorte da placa
    // sai da imagem original, que tem mais resolucao nas letras
    original = cv.imread(canvas);
    img = redimensionar(original);
    const fator = original.cols / img.cols;
    mostrar('etapa-original', img);

    pre = preProcessar(img);
    const candidatos = localizarPlaca(img, pre);
    // le os melhores candidatos (e o retangulo guia por ultimo) e fica com a melhor leitura.
    // nao para na primeira leitura valida: o nome da cidade ou outro texto do carro
    // as vezes tambem fecha o formato, mas as letras da placa sao sempre as maiores
    const tentar = candidatos.slice(0, automatico.checked ? 3 : 5);
    const guia = candidatos[candidatos.length - 1];
    if (!tentar.includes(guia)) tentar.push(guia);

    for (const cand of tentar) {
      const recorte = recortar(original, cand, fator);
      let seg;
      try {
        seg = segmentar(recorte);
      } catch (e) {
        recorte.delete();
        throw e;
      }
      const t = { cand, recorte, seg };
      tentativas.push(t);
      mostrar('etapa-ocr', seg.limpa);

      const { data } = await ocr.recognize(document.getElementById('etapa-ocr'));
      t.textoOCR = data.text;
      t.confianca = data.confidence;
      t.leitura = corrigirPlaca(data.text, seg.qtd, seg.mercosul);
      t.alturaLetra = seg.qtd ? mediana(seg.caixas.map(c => c.height)) * escalaRecorte(cand, fator, recorte) : 0;
    }

    const melhor = escolherLeitura(tentativas);
    desenharLocalizacao(img, candidatos, melhor.cand);
    mostrar('etapa-recorte', melhor.recorte);
    mostrar('etapa-binaria', melhor.seg.binaria);
    mostrar('etapa-segmentacao', melhor.seg.desenho);
    mostrar('etapa-ocr', melhor.seg.limpa);

    mostrarResultado(melhor, Math.round(performance.now() - inicio));
  } catch (e) {
    console.error(e);
    const msg = typeof e === 'number' ? cv.exceptionFromPtr(e).msg : e.message;
    statusTxt.textContent = 'Erro no processamento: ' + msg;
  } finally {
    tentativas.forEach(liberar);
    if (pre) Object.values(pre).forEach(m => m.delete());
    if (img) img.delete();
    if (original) original.delete();
    ocupado = false;
  }
}

// escolhe a leitura final entre os recortes lidos
function escolherLeitura(tentativas) {
  const validas = tentativas.filter(t => t.leitura.valida);

  // nenhuma fechou o formato: mostra a que segmentou algo mais parecido com 7 caracteres
  if (!validas.length) {
    const notaIncerta = t => notaLinha(t.seg.caixas) * 20 + Math.min(t.leitura.texto.length, 7) * 10 + t.confianca;
    return tentativas.reduce((a, b) => (notaIncerta(b) > notaIncerta(a) ? b : a));
  }

  // as letras da placa sao o maior texto dela: descarta leituras de letra bem menor
  // (nome da cidade, "BRASIL", adesivo)
  const maior = Math.max(...validas.map(t => t.alturaLetra));
  let grandes = validas.filter(t => t.alturaLetra >= maior * 0.75);

  // se algum recorte pegou a faixa azul, a placa e Mercosul (5o caractere e letra),
  // mesmo nos recortes que pegaram so a parte branca
  if (grandes.some(t => t.seg.mercosul)) {
    for (const t of grandes) {
      if (!t.seg.mercosul) t.leitura = corrigirPlaca(t.textoOCR, t.seg.qtd, true);
    }
    grandes = grandes.filter(t => t.leitura.valida);
  }

  // votacao entre os recortes; empate fica com a maior confianca do OCR
  const votos = {};
  for (const t of grandes) votos[t.leitura.texto] = (votos[t.leitura.texto] || 0) + 1;
  return grandes.reduce((a, b) => {
    const dif = votos[b.leitura.texto] - votos[a.leitura.texto] || b.confianca - a.confianca;
    return dif > 0 ? b : a;
  });
}

function liberar(t) {
  t.recorte.delete();
  t.seg.binaria.delete();
  t.seg.desenho.delete();
  t.seg.limpa.delete();
}

function mostrarResultado(t, tempo) {
  const leitura = t.leitura;

  if (leitura.valida) {
    placaTexto.textContent = leitura.texto;
    placaInfo.textContent = `Placa ${leitura.tipo} - ${t.seg.qtd} caracteres segmentados - ${tempo} ms`;
    placaInfo.className = 'ok';
    registrarEntrada(leitura.texto);
  } else if (!automatico.checked) {
    placaTexto.textContent = leitura.texto || '-------';
    placaInfo.textContent = 'Leitura incerta. Tente chegar mais perto ou melhorar a iluminação.';
    placaInfo.className = 'erro';
  } else {
    // no modo automatico mostra o que esta lendo, pra saber que esta funcionando
    statusTxt.textContent = 'Procurando placa... ' + (leitura.texto ? `(lendo "${leitura.texto}")` : '(nada legível ainda)');
  }

  if (!automatico.checked) verificarPronto();
}

function registrarEntrada(placa) {
  const agora = Date.now();
  if (placa === ultimaPlaca && agora - ultimoRegistro < 20000) return;
  ultimaPlaca = placa;
  ultimoRegistro = agora;

  const li = document.createElement('li');
  const spanPlaca = document.createElement('span');
  const spanHora = document.createElement('span');
  spanPlaca.textContent = placa;
  spanHora.textContent = new Date().toLocaleTimeString('pt-BR');
  li.append(spanPlaca, spanHora);
  historico.prepend(li);

  if (navigator.vibrate) navigator.vibrate(150);
}

async function lerContinuo() {
  if (!automatico.checked) {
    loopLigado = false;
    return;
  }
  if (video.videoWidth) await analisar(capturarFrame());
  setTimeout(lerContinuo, 500);
}

btnCapturar.addEventListener('click', () => {
  if (video.paused) video.play().catch(() => {});
  if (video.videoWidth) analisar(capturarFrame());
});

automatico.addEventListener('change', () => {
  if (automatico.checked) {
    statusTxt.textContent = 'Leitura automática ligada, procurando placa...';
    if (!loopLigado) {
      loopLigado = true;
      lerContinuo();
    }
  } else {
    verificarPronto();
  }
});

arquivo.addEventListener('change', () => {
  const foto = arquivo.files[0];
  if (!foto) return;
  automatico.checked = false;

  const imagem = new Image();
  imagem.onload = () => {
    const escala = Math.min(1, 1280 / imagem.naturalWidth);
    canvasCaptura.width = Math.round(imagem.naturalWidth * escala);
    canvasCaptura.height = Math.round(imagem.naturalHeight * escala);
    ctxCaptura.drawImage(imagem, 0, 0, canvasCaptura.width, canvasCaptura.height);
    URL.revokeObjectURL(imagem.src);
    arquivo.value = '';
    analisar(canvasCaptura);
  };
  imagem.src = URL.createObjectURL(foto);
});

verificarPronto();
abrirCamera();
carregarOCR();
