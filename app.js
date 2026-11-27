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
const zoomCaixa = document.getElementById('zoomCaixa');
const zoom = document.getElementById('zoom');
const zoomValor = document.getElementById('zoomValor');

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
    // fora de https ou em navegador de app (whatsapp, instagram)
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
    // se o autoplay for bloqueado o video volta no clique de Capturar
    await new Promise(ok => {
      if (video.readyState >= 1) ok();
      else video.addEventListener('loadedmetadata', ok, { once: true });
    });
    await video.play().catch(e => console.warn('play:', e));
    estadoCamera = 'ok';
    try {
      configurarZoom(stream.getVideoTracks()[0]);
    } catch (e) {
      console.warn('zoom:', e);
    }
  } catch (e) {
    console.warn('camera:', e);
    estadoCamera = 'erro';
  }
  verificarPronto();
}

// zoom da camera, so aparece se o aparelho permitir
function configurarZoom(track) {
  const cap = track && track.getCapabilities ? track.getCapabilities() : {};
  if (!cap.zoom) return;

  zoom.min = cap.zoom.min;
  zoom.max = cap.zoom.max;
  zoom.step = cap.zoom.step || 0.1;
  zoom.value = track.getSettings().zoom || cap.zoom.min;
  zoomValor.textContent = Number(zoom.value).toFixed(1) + 'x';
  zoomCaixa.hidden = false;

  zoom.addEventListener('input', () => {
    zoomValor.textContent = Number(zoom.value).toFixed(1) + 'x';
    track.applyConstraints({ advanced: [{ zoom: Number(zoom.value) }] })
      .catch(e => console.warn('zoom:', e));
  });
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
    // localiza na imagem reduzida, mas recorta da original (mais resolucao)
    original = cv.imread(canvas);
    img = redimensionar(original);
    const fator = original.cols / img.cols;
    mostrar('etapa-original', img);

    pre = preProcessar(img);
    const candidatos = localizarPlaca(img, pre);
    // le todos os candidatos (e o retangulo guia), o nome da cidade tambem pode fechar o formato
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

function escolherLeitura(tentativas) {
  // se algum recorte viu a faixa azul, e Mercosul (vale tambem pros recortes que so pegaram a parte branca)
  if (tentativas.some(t => t.seg.mercosul && t.seg.qtd >= 5)) {
    for (const t of tentativas) {
      if (!t.seg.mercosul) t.leitura = corrigirPlaca(t.textoOCR, t.seg.qtd, true);
    }
  }

  const validas = tentativas.filter(t => t.leitura.valida);

  // nenhuma valida: a que segmentou mais perto de 7 caracteres
  if (!validas.length) {
    const notaIncerta = t => notaLinha(t.seg.caixas) * 20 + Math.min(t.leitura.texto.length, 7) * 10 + t.confianca;
    return tentativas.reduce((a, b) => (notaIncerta(b) > notaIncerta(a) ? b : a));
  }

  // as letras da placa sao o maior texto dela
  const maior = Math.max(...validas.map(t => t.alturaLetra));
  const grandes = validas.filter(t => t.alturaLetra >= maior * 0.75);

  // votacao, empate fica com a maior confianca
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
