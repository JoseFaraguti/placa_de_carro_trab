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
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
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
  let img = null;
  let pre = null;
  let melhor = null;

  try {
    const original = cv.imread(canvas);
    img = redimensionar(original);
    original.delete();
    mostrar('etapa-original', img);

    pre = preProcessar(img);
    const candidatos = localizarPlaca(img, pre);
    // tenta os melhores candidatos (e o retangulo guia por ultimo)
    // ate uma leitura bater com o formato de placa
    const tentar = candidatos.slice(0, automatico.checked ? 2 : 4);
    const guia = candidatos[candidatos.length - 1];
    if (!tentar.includes(guia)) tentar.push(guia);

    for (const cand of tentar) {
      const recorte = recortar(img, cand);
      const seg = segmentar(recorte);
      mostrar('etapa-ocr', seg.limpa);

      const { data } = await ocr.recognize(document.getElementById('etapa-ocr'));
      const tentativa = { cand, recorte, seg, leitura: corrigirPlaca(data.text), confianca: data.confidence };

      if (!melhor || nota(tentativa) > nota(melhor)) {
        if (melhor) liberar(melhor);
        melhor = tentativa;
      } else {
        liberar(tentativa);
      }
      if (melhor.leitura.valida) break;
    }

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
    if (melhor) liberar(melhor);
    if (pre) Object.values(pre).forEach(m => m.delete());
    if (img) img.delete();
    ocupado = false;
  }
}

function nota(t) {
  return (t.leitura.valida ? 1000 : 0) + Math.min(t.leitura.texto.length, 7) * 10 + t.confianca;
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
