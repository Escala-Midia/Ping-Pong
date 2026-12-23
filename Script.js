/**
 * script.js — Sistema de Pontuação por Visão Computacional (OpenCV.js)
 * Tênis de Mesa — Processamento local a 60 FPS no navegador
 *
 * Arquitetura:
 *  - Regras (Agente 1): Bola deve quicar no lado adversário e permanecer na mesa.
 *    Saída pela linha de fundo sem quique adversário, queda antes da rede/lado oposto
 *    ou quique duplo no mesmo lado => ponto para o oponente.
 *  - Engenharia (Agente 2): Loop desacoplado via requestAnimationFrame, buffers cv.Mat
 *    pré-alocados (zero vazamento de memória WASM) e carregamento sob demanda do OpenCV.js.
 *  - Trajetória (Agente 3): evaluateBallTrajectory() avalia apenas o trajeto final
 *    desqualificado com máquina de estados e cooldown contra dupla contagem.
 *  - Qualidade (Agente 4): Máscara poligonal estrita da mesa (ROI), filtro híbrido
 *    HSV + movimento (frame diff), morfologia, circularidade e rejeição de saltos/ruído.
 */
(function (global) {
  "use strict";

  const OPENCV_CDN = "https://docs.opencv.org/4.10.0/opencv.js";

  // Configurações padrão do pipeline de visão
  const DEFAULT_CONFIG = {
    // Resolução interna de processamento (mantém 60 FPS mesmo em celulares)
    procWidth: 480,
    procHeight: 270,

    // Filtro de cor HSV da bola (selecionável na UI)
    ballPresets: {
      white: {
        label: "Bola Branca",
        lower: [0, 0, 195],
        upper: [180, 65, 255]
      },
      orange: {
        label: "Bola Laranja",
        lower: [6, 120, 130],
        upper: [28, 255, 255]
      }
    },
    activePreset: "white",

    // Filtro de movimento (descarta linhas brancas estáticas e reflexos fixos)
    motionThreshold: 26,

    // Restrições geométricas do contorno da bola (rejeita raquete, braço e ruído)
    minArea: 14,
    maxArea: 420,
    minCircularity: 0.58,
    minAspectRatio: 0.62,
    maxAspectRatio: 1.58,

    // Rejeição de outliers / saltos impossíveis entre frames
    maxJumpPx: 88,

    // Margem lateral/fundo em relação ao polígono da mesa (pixels na escala proc)
    baselineMarginPx: 10,
    sidelineMarginPx: 8,

    // Parâmetros de avaliação de trajetória e quique
    minBounceVy: 1.35,       // Velocidade vertical mínima (px/frame) antes do quique
    minTrackPoints: 4,       // Mínimo de amostras para validar direção/trajeto
    maxTrajectoryLen: 48,    // Janela circular de amostras da trajetória
    maxLostFrames: 10,       // Frames sem detecção antes de encerrar o trajeto final
    cooldownMs: 1400,        // Bloqueio pós-ponto para evitar contagem dupla

    // Comportamento
    autoScore: false
  };

  // =========================================================================
  // GEOMETRIA E MÁSCARA DA MESA (Polígono de 4 pontos normalizados [0..1])
  // Ordem: [topLeft, topRight, bottomRight, bottomLeft]
  // =========================================================================
  function defaultTableCorners() {
    return [
      { x: 0.14, y: 0.24 },
      { x: 0.86, y: 0.24 },
      { x: 0.92, y: 0.84 },
      { x: 0.08, y: 0.84 }
    ];
  }

  function cornersToPixels(corners, width, height) {
    return corners.map((c) => ({
      x: c.x * width,
      y: c.y * height
    }));
  }

  /** Teste ponto-em-polígono (Ray Casting) — estrito e rápido */
  function isPointInPolygon(px, py, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i].x, yi = poly[i].y;
      const xj = poly[j].x, yj = poly[j].y;
      const intersect =
        yi > py !== yj > py &&
        px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  /** Retorna os limites bounding-box e a linha central (rede) da mesa */
  function buildTableMaskMeta(cornersPx) {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of cornersPx) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    // Linha da rede vertical dividindo lado 0 (esquerda) e lado 1 (direita)
    const topMidX = (cornersPx[0].x + cornersPx[1].x) * 0.5;
    const botMidX = (cornersPx[2].x + cornersPx[3].x) * 0.5;
    const netX = (topMidX + botMidX) * 0.5;

    return {
      polygon: cornersPx,
      bounds: { minX, maxX, minY, maxY },
      netTop: { x: topMidX, y: (cornersPx[0].y + cornersPx[1].y) * 0.5 },
      netBottom: { x: botMidX, y: (cornersPx[2].y + cornersPx[3].y) * 0.5 },
      netX
    };
  }

  /** Determina de qual lado da rede (0 = Lado 1 / Esq, 1 = Lado 2 / Dir) um ponto está */
  function getSideOfTable(px, tableMeta) {
    return px < tableMeta.netX ? 0 : 1;
  }

  // =========================================================================
  // AGENTE 3: AVALIAÇÃO PRECISA DA TRAJETÓRIA FINAL EM RELAÇÃO À MÁSCARA
  // =========================================================================
  /**
   * Avalia a trajetória acumulada da bola em relação à máscara da mesa.
   * Retorna `null` enquanto a jogada for válida/em andamento, ou um objeto
   * de pontuação `{ winnerIdx, reason, code, bouncePoint }` SOMENTE quando
   * o trajeto final for desqualificado.
   *
   * @param {Array<{x:number, y:number, t:number, inTable:boolean, side:number}>} trajectory
   * @param {ReturnType<typeof buildTableMaskMeta>} tableMask
   * @param {object} config
   * @param {object} rallyState - estado da troca atual
   * @returns {null | {winnerIdx:number, reason:string, code:string, bouncePoint:object|null}}
   */
  function evaluateBallTrajectory(trajectory, tableMask, config, rallyState) {
    const cfg = Object.assign({}, DEFAULT_CONFIG, config || {});
    if (!Array.isArray(trajectory) || trajectory.length < cfg.minTrackPoints) {
      return null;
    }

    const { bounds, polygon, netX } = tableMask;
    const len = trajectory.length;
    const last = trajectory[len - 1];
    const prev = trajectory[len - 2];

    // 1. Determina direção do ataque (quem rebateu por último)
    // Se ainda não há atacante definido, inferimos pelo deslocamento horizontal
    const first = trajectory[0];
    const dxTotal = last.x - first.x;
    if (rallyState.strikerSide === null && Math.abs(dxTotal) > 12) {
      rallyState.strikerSide = dxTotal > 0 ? 0 : 1; // Movendo p/ direita => Lado 0 rebateu
      rallyState.targetSide = rallyState.strikerSide === 0 ? 1 : 0;
      rallyState.bouncedOnTarget = false;
      rallyState.bouncesOnTargetCount = 0;
    }

    if (rallyState.strikerSide === null) return null;

    const striker = rallyState.strikerSide;
    const target = rallyState.targetSide;
    const lastDx = last.x - prev.x;

    // Detecta inversão de direção (devolução válida pelo adversário após quique)
    if (
      rallyState.bouncedOnTarget &&
      ((striker === 0 && lastDx < -4) || (striker === 1 && lastDx > 4))
    ) {
      rallyState.strikerSide = target;
      rallyState.targetSide = striker;
      rallyState.bouncedOnTarget = false;
      rallyState.bouncesOnTargetCount = 0;
      rallyState.lastBouncePoint = null;
      return null; // Troca continua viva, não pontua
    }

    // 2. Detecção de quique (inflexão de velocidade vertical vy: descendo '+' -> subindo '-')
    if (len >= 3) {
      const p0 = trajectory[len - 3];
      const p1 = trajectory[len - 2];
      const p2 = trajectory[len - 1];
      const vyIn = p1.y - p0.y;  // > 0 significa descendo na imagem
      const vyOut = p2.y - p1.y; // < 0 significa subindo após quique

      const isBounce =
        vyIn >= cfg.minBounceVy &&
        vyOut < 0 &&
        (!rallyState.lastBounceTime || p1.t - rallyState.lastBounceTime > 180);

      if (isBounce) {
        const bounceInTable = isPointInPolygon(p1.x, p1.y, polygon);
        const bounceSide = getSideOfTable(p1.x, tableMask);
        rallyState.lastBounceTime = p1.t;
        rallyState.lastBouncePoint = { x: p1.x, y: p1.y, inTable: bounceInTable, side: bounceSide };

        if (bounceInTable) {
          if (bounceSide === target) {
            rallyState.bouncedOnTarget = true;
            rallyState.bouncesOnTargetCount += 1;

            // Quique duplo no lado adversário => ponto para quem rebateu (striker)
            if (rallyState.bouncesOnTargetCount >= 2) {
              return {
                winnerIdx: striker,
                code: "DOUBLE_BOUNCE",
                reason: "Bola quicou duas vezes no lado adversário",
                bouncePoint: rallyState.lastBouncePoint
              };
            }
            return null;
          }

          // Quicou no próprio lado antes de cruzar a rede (erro curto / devolução curta)
          if (bounceSide === striker && !rallyState.bouncedOnTarget) {
            return {
              winnerIdx: target,
              code: "SHORT_OWN_SIDE",
              reason: "Bola caiu no próprio lado antes de atingir a mesa adversária",
              bouncePoint: rallyState.lastBouncePoint
            };
          }
        } else {
          // Quicou fora dos limites da mesa sem tocar no lado adversário
          if (!rallyState.bouncedOnTarget) {
            return {
              winnerIdx: target,
              code: "BOUNCED_OUT",
              reason: "Bola caiu fora da mesa sem tocar o lado adversário",
              bouncePoint: rallyState.lastBouncePoint
            };
          }
        }
      }
    }

    // 3. Avaliação de saída pela linha de fundo (baseline) do lado adversário
    const pastRightBaseline = target === 1 && last.x > bounds.maxX + cfg.baselineMarginPx;
    const pastLeftBaseline = target === 0 && last.x < bounds.minX - cfg.baselineMarginPx;

    if (pastRightBaseline || pastLeftBaseline) {
      if (!rallyState.bouncedOnTarget) {
        // Bola passou direto pela linha de fundo sem quicar no lado adversário => erro longo
        return {
          winnerIdx: target,
          code: "BASELINE_OUT_LONG",
          reason: "Bola passou pela linha de fundo sem quicar no lado adversário",
          bouncePoint: null
        };
      }
      // Se já quicou no lado adversário e saiu pela linha de fundo sem devolução => ponto do atacante
      return {
        winnerIdx: striker,
        code: "WINNER_PAST_BASELINE",
        reason: "Bola quicou na mesa adversária e passou pela linha de fundo",
        bouncePoint: rallyState.lastBouncePoint
      };
    }

    // 4. Avaliação de trajeto encerrado (bola sumiu/parou após perder rastreio)
    if (rallyState.isTrajectoryEnded) {
      const crossedNet =
        (striker === 0 && last.x > netX) || (striker === 1 && last.x < netX);

      // Caiu antes de tocar o lado adversário (rede ou fora)
      if (!rallyState.bouncedOnTarget) {
        return {
          winnerIdx: target,
          code: crossedNet ? "FELL_OUT_NO_BOUNCE" : "NET_OR_SHORT",
          reason: crossedNet
            ? "Bola saiu ou caiu sem quicar no lado adversário"
            : "Bola caiu antes de cruzar a rede para o lado adversário",
          bouncePoint: rallyState.lastBouncePoint
        };
      }
    }

    return null;
  }

  // =========================================================================
  // MOTOR DE VISÃO COMPUTACIONAL (60 FPS + OPEN CV.JS)
  // =========================================================================
  const VisionEngine = {
    cvReady: false,
    cvLoading: false,
    running: false,
    stream: null,
    rafId: null,

    config: Object.assign({}, DEFAULT_CONFIG),
    corners: defaultTableCorners(),
    tableMeta: null,

    // Buffers pré-alocados OpenCV (evita GC/vazamento WASM em 60 FPS)
    mats: null,
    procCanvas: null,
    procCtx: null,

    // Estado de rastreamento e rally
    trajectory: [],
    lostFrames: 0,
    lastBall: null,
    lastScoreTime: 0,
    rally: {
      strikerSide: null,
      targetSide: null,
      bouncedOnTarget: false,
      bouncesOnTargetCount: 0,
      lastBounceTime: null,
      lastBouncePoint: null,
      isTrajectoryEnded: false
    },

    // Métricas de desempenho
    fpsCounter: 0,
    fpsLastTime: performance.now(),
    currentFps: 0,

    // Referências DOM
    ui: {},

    init(uiRefs) {
      this.ui = uiRefs;
      this.tableMeta = buildTableMaskMeta(
        cornersToPixels(this.corners, this.config.procWidth, this.config.procHeight)
      );
      this.procCanvas = document.createElement("canvas");
      this.procCanvas.width = this.config.procWidth;
      this.procCanvas.height = this.config.procHeight;
      this.procCtx = this.procCanvas.getContext("2d", { willReadFrequently: true });

      this._bindCornerDrag();
      this._updateStatus("Pronto para iniciar", "idle");
    },

    resetRally() {
      this.trajectory = [];
      this.lostFrames = 0;
      this.lastBall = null;
      this.rally = {
        strikerSide: null,
        targetSide: null,
        bouncedOnTarget: false,
        bouncesOnTargetCount: 0,
        lastBounceTime: null,
        lastBouncePoint: null,
        isTrajectoryEnded: false
      };
    },

    /** Carrega o OpenCV.js de forma assíncrona apenas quando necessário */
    loadOpenCV() {
      if (this.cvReady) return Promise.resolve();
      if (global.cv && global.cv.Mat) {
        this.cvReady = true;
        return Promise.resolve();
      }
      if (this.cvLoading) {
        return new Promise((resolve) => {
          const check = setInterval(() => {
            if (this.cvReady) {
              clearInterval(check);
              resolve();
            }
          }, 100);
        });
      }

      this.cvLoading = true;
      this._updateStatus("Carregando OpenCV.js...", "loading");

      return new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = OPENCV_CDN;
        script.async = true;
        script.onload = () => {
          const waitRuntime = () => {
            if (global.cv && global.cv.Mat) {
              this.cvReady = true;
              this.cvLoading = false;
              this._updateStatus("OpenCV.js pronto", "ready");
              resolve();
            } else {
              setTimeout(waitRuntime, 60);
            }
          };
          if (global.cv && global.cv.onRuntimeInitialized !== undefined) {
            global.cv.onRuntimeInitialized = waitRuntime;
          }
          waitRuntime();
        };
        script.onerror = () => {
          this.cvLoading = false;
          this._updateStatus("Erro ao carregar OpenCV.js (verifique a internet)", "error");
          reject(new Error("Falha ao carregar OpenCV.js"));
        };
        document.head.appendChild(script);
      });
    },

    /** Aloca matrizes OpenCV reutilizáveis para manter 60 FPS estável */
    _allocateMats() {
      this._releaseMats();
      const cv = global.cv;
      const w = this.config.procWidth;
      const h = this.config.procHeight;

      this.mats = {
        frame: new cv.Mat(h, w, cv.CV_8UC4),
        rgb: new cv.Mat(h, w, cv.CV_8UC3),
        hsv: new cv.Mat(h, w, cv.CV_8UC3),
        gray: new cv.Mat(h, w, cv.CV_8UC1),
        prevGray: new cv.Mat(h, w, cv.CV_8UC1),
        hasPrevGray: false,
        diffMask: new cv.Mat(h, w, cv.CV_8UC1),
        colorMask: new cv.Mat(h, w, cv.CV_8UC1),
        combined: new cv.Mat(h, w, cv.CV_8UC1),
        masked: new cv.Mat(h, w, cv.CV_8UC1),
        tableMask: new cv.Mat(h, w, cv.CV_8UC1),
        kernel: cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(3, 3)),
        contours: new cv.MatVector(),
        hierarchy: new cv.Mat()
      };

      this._rebuildTableMaskMat();
    },

    _rebuildTableMaskMat() {
      const w = this.config.procWidth;
      const h = this.config.procHeight;
      const cornersPx = cornersToPixels(this.corners, w, h);
      this.tableMeta = buildTableMaskMeta(cornersPx);

      if (!this.mats || !global.cv) return;
      const cv = global.cv;
      this.mats.tableMask.setTo(new cv.Scalar(0));

      // Expande levemente a máscara apenas na horizontal para capturar saída na linha de fundo
      const mX = this.config.baselineMarginPx + 18;
      const mY = this.config.sidelineMarginPx + 14;
      const pts = [
        Math.max(0, Math.round(cornersPx[0].x - mX)), Math.max(0, Math.round(cornersPx[0].y - mY)),
        Math.min(w - 1, Math.round(cornersPx[1].x + mX)), Math.max(0, Math.round(cornersPx[1].y - mY)),
        Math.min(w - 1, Math.round(cornersPx[2].x + mX)), Math.min(h - 1, Math.round(cornersPx[2].y + mY)),
        Math.max(0, Math.round(cornersPx[3].x - mX)), Math.min(h - 1, Math.round(cornersPx[3].y + mY))
      ];
      const polyMat = cv.matFromArray(4, 1, cv.CV_32SC2, pts);
      const ptsVec = new cv.MatVector();
      ptsVec.push_back(polyMat);
      cv.fillPoly(this.mats.tableMask, ptsVec, new cv.Scalar(255));
      polyMat.delete();
      ptsVec.delete();
    },

    _releaseMats() {
      if (!this.mats) return;
      Object.values(this.mats).forEach((m) => {
        if (m && typeof m.delete === "function") {
          try { m.delete(); } catch (_) {}
        }
      });
      this.mats = null;
    },

    async start() {
      if (this.running) return;
      try {
        await this.loadOpenCV();
      } catch (_) {
        return;
      }

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        this._updateStatus("Câmera não suportada neste navegador", "error");
        return;
      }

      try {
        this._updateStatus("Solicitando acesso à câmera...", "loading");
        this.stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: "environment" },
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 60, min: 30 }
          },
          audio: false
        });
        this.ui.video.srcObject = this.stream;
        await this.ui.video.play();

        this._allocateMats();
        this.resetRally();
        this.running = true;
        this.fpsCounter = 0;
        this.fpsLastTime = performance.now();

        this._updateButtons();
        this._updateStatus("Rastreamento ativo (estrito na mesa)", "running");
        this.rafId = requestAnimationFrame(() => this._loop());
      } catch (err) {
        this._updateStatus("Permissão de câmera negada ou indisponível", "error");
      }
    },

    stop() {
      this.running = false;
      if (this.rafId) {
        cancelAnimationFrame(this.rafId);
        this.rafId = null;
      }
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
      }
      if (this.ui.video) this.ui.video.srcObject = null;
      this._releaseMats();
      this._updateButtons();
      this._updateStatus("Câmera desligada", "idle");
    },

    /** Loop principal a 60 FPS */
    _loop() {
      if (!this.running) return;
      const now = performance.now();

      // Calcula FPS
      this.fpsCounter += 1;
      if (now - this.fpsLastTime >= 500) {
        this.currentFps = Math.round((this.fpsCounter * 1000) / (now - this.fpsLastTime));
        this.fpsCounter = 0;
        this.fpsLastTime = now;
        if (this.ui.fpsBadge) this.ui.fpsBadge.textContent = this.currentFps + " FPS";
      }

      if (this.ui.video.readyState >= 2) {
        this._processFrame(now);
      }

      this._renderOverlay();
      this.rafId = requestAnimationFrame(() => this._loop());
    },

    /** Processamento OpenCV.js com rejeição de ruído de fundo e máscara estrita */
    _processFrame(now) {
      const cv = global.cv;
      const m = this.mats;
      const w = this.config.procWidth;
      const h = this.config.procHeight;

      // 1. Copia frame redimensionado para canvas de processamento
      this.procCtx.drawImage(this.ui.video, 0, 0, w, h);
      const imgData = this.procCtx.getImageData(0, 0, w, h);
      m.frame.data.set(imgData.data);

      // 2. Conversão RGBA -> RGB -> HSV e Grayscale
      cv.cvtColor(m.frame, m.rgb, cv.COLOR_RGBA2RGB);
      cv.cvtColor(m.rgb, m.hsv, cv.COLOR_RGB2HSV);
      cv.cvtColor(m.rgb, m.gray, cv.COLOR_RGB2GRAY);
      cv.GaussianBlur(m.gray, m.gray, new cv.Size(5, 5), 0);

      // 3. Máscara de cor da bola (HSV)
      const preset = this.config.ballPresets[this.config.activePreset];
      const lower = new cv.Mat(h, w, cv.CV_8UC3, [...preset.lower, 0]);
      const upper = new cv.Mat(h, w, cv.CV_8UC3, [...preset.upper, 0]);
      cv.inRange(m.hsv, lower, upper, m.colorMask);
      lower.delete();
      upper.delete();

      // 4. Máscara de movimento (rejeita linhas brancas e reflexos estáticos)
      if (m.hasPrevGray) {
        cv.absdiff(m.gray, m.prevGray, m.diffMask);
        cv.threshold(m.diffMask, m.diffMask, this.config.motionThreshold, 255, cv.THRESH_BINARY);
        cv.bitwise_and(m.colorMask, m.diffMask, m.combined);
      } else {
        m.hasPrevGray = true;
        m.gray.copyTo(m.prevGray);
        return;
      }
      m.gray.copyTo(m.prevGray);

      // 5. Aplica máscara estrita da mesa (descarta pessoas, cadeiras e ruído de fundo)
      cv.bitwise_and(m.combined, m.tableMask, m.masked);

      // 6. Morfologia (Opening remove ruído fino, Closing une falhas na bola)
      cv.morphologyEx(m.masked, m.masked, cv.MORPH_OPEN, m.kernel);
      cv.morphologyEx(m.masked, m.masked, cv.MORPH_CLOSE, m.kernel);

      // 7. Extração e validação geométrica de contornos
      cv.findContours(m.masked, m.contours, m.hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
      const detected = this._selectBestBallCandidate(m.contours);

      // 8. Atualização da trajetória e avaliação de ponto
      if (now - this.lastScoreTime < this.config.cooldownMs) {
        this.lastBall = detected;
        return;
      }

      if (detected) {
        this.lostFrames = 0;
        this.lastBall = detected;
        this.rally.isTrajectoryEnded = false;

        this.trajectory.push({
          x: detected.x,
          y: detected.y,
          t: now,
          inTable: isPointInPolygon(detected.x, detected.y, this.tableMeta.polygon),
          side: getSideOfTable(detected.x, this.tableMeta)
        });

        if (this.trajectory.length > this.config.maxTrajectoryLen) {
          this.trajectory.shift();
        }

        const verdict = evaluateBallTrajectory(this.trajectory, this.tableMeta, this.config, this.rally);
        if (verdict) this._handleVerdict(verdict, now);
      } else if (this.trajectory.length >= this.config.minTrackPoints) {
        this.lostFrames += 1;
        this.lastBall = null;
        if (this.lostFrames >= this.config.maxLostFrames) {
          this.rally.isTrajectoryEnded = true;
          const verdict = evaluateBallTrajectory(this.trajectory, this.tableMeta, this.config, this.rally);
          if (verdict) {
            this._handleVerdict(verdict, now);
          } else {
            this.resetRally();
          }
        }
      }
    },

    /** Agente 4: Seleciona apenas o candidato mais circular e coerente espacialmente */
    _selectBestBallCandidate(contours) {
      const cv = global.cv;
      const cfg = this.config;
      let best = null;
      let bestScore = -1;

      for (let i = 0; i < contours.size(); i++) {
        const cnt = contours.get(i);
        const area = cv.contourArea(cnt);
        if (area < cfg.minArea || area > cfg.maxArea) {
          cnt.delete();
          continue;
        }

        const peri = cv.arcLength(cnt, true);
        if (peri <= 0) {
          cnt.delete();
          continue;
        }
        const circularity = (4 * Math.PI * area) / (peri * peri);
        if (circularity < cfg.minCircularity) {
          cnt.delete();
          continue;
        }

        const rect = cv.boundingRect(cnt);
        const ratio = rect.width / Math.max(1, rect.height);
        if (ratio < cfg.minAspectRatio || ratio > cfg.maxAspectRatio) {
          cnt.delete();
          continue;
        }

        const cx = rect.x + rect.width * 0.5;
        const cy = rect.y + rect.height * 0.5;

        // Rejeição de salto súbito (outlier de ruído ou reflexo distante)
        if (this.lastBall) {
          const dist = Math.hypot(cx - this.lastBall.x, cy - this.lastBall.y);
          if (dist > cfg.maxJumpPx) {
            cnt.delete();
            continue;
          }
        }

        // Pontuação prioriza alta circularidade e proximidade do último frame
        const distPenalty = this.lastBall
          ? Math.hypot(cx - this.lastBall.x, cy - this.lastBall.y) / cfg.maxJumpPx
          : 0;
        const candidateScore = circularity * 1.4 - distPenalty * 0.5;

        if (candidateScore > bestScore) {
          bestScore = candidateScore;
          best = {
            x: cx,
            y: cy,
            r: Math.max(4, Math.sqrt(area / Math.PI)),
            circularity
          };
        }
        cnt.delete();
      }

      return best;
    },

    _handleVerdict(verdict, now) {
      this.lastScoreTime = now;
      const sideLabel = verdict.winnerIdx === 0 ? "Lado 1" : "Lado 2";
      this._updateStatus(`Ponto ${sideLabel}: ${verdict.reason}`, "scored");

      if (this.ui.lastEvent) {
        this.ui.lastEvent.textContent = `${sideLabel} — ${verdict.reason}`;
      }

      if (this.config.autoScore && global.ScoreboardAPI && typeof global.ScoreboardAPI.addPoint === "function") {
        global.ScoreboardAPI.addPoint(verdict.winnerIdx);
      }

      this.resetRally();
    },

    /** Renderiza máscara da mesa, rede, trajetória e cantos arrastáveis */
    _renderOverlay() {
      const canvas = this.ui.overlay;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.max(1, Math.round(rect.width * dpr));
      const targetH = Math.max(1, Math.round(rect.height * dpr));

      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const scaleX = canvas.width / this.config.procWidth;
      const scaleY = canvas.height / this.config.procHeight;
      const cornersPx = cornersToPixels(this.corners, canvas.width, canvas.height);
      const meta = buildTableMaskMeta(cornersPx);

      // Polígono da mesa (área ativa)
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(cornersPx[0].x, cornersPx[0].y);
      for (let i = 1; i < 4; i++) ctx.lineTo(cornersPx[i].x, cornersPx[i].y);
      ctx.closePath();
      ctx.fillStyle = "rgba(56, 189, 248, 0.08)";
      ctx.fill();
      ctx.lineWidth = 2 * dpr;
      ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      ctx.stroke();

      // Linha central da rede
      ctx.beginPath();
      ctx.setLineDash([6 * dpr, 5 * dpr]);
      ctx.moveTo(meta.netTop.x, meta.netTop.y);
      ctx.lineTo(meta.netBottom.x, meta.netBottom.y);
      ctx.strokeStyle = "rgba(251, 191, 36, 0.9)";
      ctx.lineWidth = 2 * dpr;
      ctx.stroke();
      ctx.setLineDash([]);

      // Rastro da bola
      if (this.trajectory.length >= 2) {
        ctx.beginPath();
        ctx.moveTo(this.trajectory[0].x * scaleX, this.trajectory[0].y * scaleY);
        for (let i = 1; i < this.trajectory.length; i++) {
          ctx.lineTo(this.trajectory[i].x * scaleX, this.trajectory[i].y * scaleY);
        }
        ctx.strokeStyle = "rgba(52, 211, 153, 0.9)";
        ctx.lineWidth = 2.5 * dpr;
        ctx.stroke();
      }

      // Marcador de último quique
      if (this.rally.lastBouncePoint) {
        const bp = this.rally.lastBouncePoint;
        ctx.beginPath();
        ctx.arc(bp.x * scaleX, bp.y * scaleY, 6 * dpr, 0, Math.PI * 2);
        ctx.strokeStyle = bp.inTable ? "#34d399" : "#f87171";
        ctx.lineWidth = 2.5 * dpr;
        ctx.stroke();
      }

      // Bola atual detectada
      if (this.lastBall) {
        ctx.beginPath();
        ctx.arc(
          this.lastBall.x * scaleX,
          this.lastBall.y * scaleY,
          Math.max(5 * dpr, this.lastBall.r * scaleX),
          0,
          Math.PI * 2
        );
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2 * dpr;
        ctx.stroke();
      }

      // Alças dos 4 cantos para calibração manual
      cornersPx.forEach((p) => {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 7 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(15, 37, 68, 0.85)";
        ctx.fill();
        ctx.lineWidth = 2 * dpr;
        ctx.strokeStyle = "#38bdf8";
        ctx.stroke();
      });

      ctx.restore();
    },

    _bindCornerDrag() {
      const canvas = this.ui.overlay;
      if (!canvas) return;
      let activeIdx = -1;

      const getNormPos = (e) => {
        const rect = canvas.getBoundingClientRect();
        return {
          x: Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width)),
          y: Math.max(0.02, Math.min(0.98, (e.clientY - rect.top) / rect.height))
        };
      };

      canvas.addEventListener("pointerdown", (e) => {
        const pos = getNormPos(e);
        let bestDist = 0.08;
        let idx = -1;
        this.corners.forEach((c, i) => {
          const d = Math.hypot(c.x - pos.x, c.y - pos.y);
          if (d < bestDist) {
            bestDist = d;
            idx = i;
          }
        });
        if (idx !== -1) {
          activeIdx = idx;
          canvas.setPointerCapture(e.pointerId);
        }
      });

      canvas.addEventListener("pointermove", (e) => {
        if (activeIdx === -1) return;
        const pos = getNormPos(e);
        this.corners[activeIdx] = pos;
        this._rebuildTableMaskMat();
        this._renderOverlay();
      });

      const endDrag = () => { activeIdx = -1; };
      canvas.addEventListener("pointerup", endDrag);
      canvas.addEventListener("pointercancel", endDrag);
    },

    /** Simula uma trajetória desqualificada para testar a lógica sem câmera */
    simulateEvent(type) {
      this.resetRally();
      const w = this.config.procWidth;
      const h = this.config.procHeight;
      const meta = buildTableMaskMeta(cornersToPixels(this.corners, w, h));
      const baseT = performance.now();
      let pts = [];

      if (type === "baseline_out") {
        // Saiu pela linha de fundo direita sem quicar no lado adversário
        pts = [
          { x: w * 0.25, y: h * 0.35, t: baseT },
          { x: w * 0.48, y: h * 0.32, t: baseT + 16 },
          { x: w * 0.72, y: h * 0.36, t: baseT + 32 },
          { x: w * 0.96, y: h * 0.44, t: baseT + 48 }
        ];
      } else if (type === "short_error") {
        // Quicou no próprio lado antes da rede
        pts = [
          { x: w * 0.22, y: h * 0.45, t: baseT },
          { x: w * 0.30, y: h * 0.56, t: baseT + 16 },
          { x: w * 0.36, y: h * 0.64, t: baseT + 32 },
          { x: w * 0.41, y: h * 0.58, t: baseT + 48 }
        ];
      }

      this.trajectory = pts.map((p) => ({
        x: p.x,
        y: p.y,
        t: p.t,
        inTable: isPointInPolygon(p.x, p.y, meta.polygon),
        side: getSideOfTable(p.x, meta)
      }));

      const verdict = evaluateBallTrajectory(this.trajectory, meta, this.config, this.rally);
      if (verdict) {
        this._handleVerdict(verdict, baseT + 64);
      }
      this._renderOverlay();
    },

    _updateStatus(text, tone) {
      if (!this.ui.status) return;
      this.ui.status.textContent = text;
      this.ui.status.dataset.tone = tone || "idle";
    },

    _updateButtons() {
      if (!this.ui.toggleBtn) return;
      this.ui.toggleBtn.textContent = this.running ? "Parar Câmera" : "Iniciar Câmera";
      this.ui.toggleBtn.classList.toggle("modal-btn--confirm", this.running);
      this.ui.toggleBtn.classList.toggle("modal-btn--primary", !this.running);
    }
  };

  // Inicialização ao carregar o DOM
  function bindUI() {
    const modal = document.getElementById("visionModal");
    const openBtn = document.getElementById("visionBtn");
    const closeBtn = document.getElementById("closeVisionBtn");
    const toggleBtn = document.getElementById("visionToggleBtn");
    const presetSelect = document.getElementById("visionBallPreset");
    const autoScoreToggle = document.getElementById("visionAutoScore");
    const motionSlider = document.getElementById("visionMotionThreshold");
    const resetMaskBtn = document.getElementById("visionResetMaskBtn");
    const simLongBtn = document.getElementById("visionSimLongBtn");
    const simShortBtn = document.getElementById("visionSimShortBtn");

    if (!modal || !openBtn) return;

    VisionEngine.init({
      video: document.getElementById("visionVideo"),
      overlay: document.getElementById("visionOverlay"),
      status: document.getElementById("visionStatusText"),
      fpsBadge: document.getElementById("visionFpsBadge"),
      lastEvent: document.getElementById("visionLastEvent"),
      toggleBtn
    });

    openBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      modal.classList.add("open");
      VisionEngine._renderOverlay();
    });

    const closeModal = () => {
      modal.classList.remove("open");
    };

    closeBtn.addEventListener("click", closeModal);
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeModal();
    });

    toggleBtn.addEventListener("click", () => {
      if (VisionEngine.running) {
        VisionEngine.stop();
      } else {
        VisionEngine.start();
      }
    });

    if (presetSelect) {
      presetSelect.addEventListener("change", (e) => {
        VisionEngine.config.activePreset = e.target.value;
      });
    }

    if (autoScoreToggle) {
      autoScoreToggle.addEventListener("change", (e) => {
        VisionEngine.config.autoScore = Boolean(e.target.checked);
      });
    }

    if (motionSlider) {
      motionSlider.addEventListener("input", (e) => {
        VisionEngine.config.motionThreshold = Number(e.target.value) || 26;
      });
    }

    if (resetMaskBtn) {
      resetMaskBtn.addEventListener("click", () => {
        VisionEngine.corners = defaultTableCorners();
        VisionEngine._rebuildTableMaskMat();
        VisionEngine._renderOverlay();
      });
    }

    if (simLongBtn) {
      simLongBtn.addEventListener("click", () => VisionEngine.simulateEvent("baseline_out"));
    }

    if (simShortBtn) {
      simShortBtn.addEventListener("click", () => VisionEngine.simulateEvent("short_error"));
    }

    global.addEventListener("beforeunload", () => VisionEngine.stop());
  }

  // Expõe API pública para testes automatizados e inspeção
  global.TableTennisVision = {
    engine: VisionEngine,
    evaluateBallTrajectory,
    buildTableMaskMeta,
    isPointInPolygon,
    DEFAULT_CONFIG
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bindUI);
  } else {
    bindUI();
  }
})(window);