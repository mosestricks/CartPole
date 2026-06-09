/* ============================================================================
 * app.js — UI wiring: training control, snapshots, the version slider, live
 *          rendering of the cart-pole, and the learning curve.
 * ----------------------------------------------------------------------------
 * Two loops run here:
 *   1) TRAINING loop  — runs as fast as possible (no rendering) in time-sliced
 *      chunks so the browser stays responsive. It updates the Q-table and, at
 *      regular intervals, stores a *snapshot* (frozen copy) of the Q-table.
 *   2) PLAYBACK loop  — a requestAnimationFrame animation that takes the
 *      snapshot currently selected by the slider and lets that frozen policy
 *      drive a live cart-pole on the canvas, greedily (no exploration).
 * ==========================================================================*/

(function () {
  'use strict';

  // ---------------------------------------------------------------------------
  // Small seeded RNG (mulberry32) so a given seed reproduces a training run.
  // ---------------------------------------------------------------------------
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // ---------------------------------------------------------------------------
  // Application state
  // ---------------------------------------------------------------------------
  const App = {
    agent: null,
    rng: null,
    snapshots: [],        // [{ episode, Q, avgReward }]
    rewardHistory: [],    // length of each training episode (== total reward)
    training: false,
    cancelTraining: false,
    playEnv: null,
    playAgent: null,      // an agent instance whose Q is loaded from a snapshot
    playState: null,
    playSteps: 0,
    playReward: 0,
    playing: true,
    speed: 1,
    playAcc: 0,
    playEnded: false,
    rafId: null,
    lastFrameTime: 0,
  };

  // ---------------------------------------------------------------------------
  // DOM references
  // ---------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const els = {
    canvas:        $('cartCanvas'),
    curve:         $('curveCanvas'),
    btnTrain:      $('btnTrain'),
    btnReset:      $('btnReset'),
    btnPlayPause:  $('btnPlayPause'),
    btnNewStart:   $('btnNewStart'),
    speedSelect:   $('speedSelect'),
    episodesInput: $('episodesInput'),
    snapEvery:     $('snapEvery'),
    seedInput:     $('seedInput'),
    alphaInput:    $('alphaInput'),
    gammaInput:    $('gammaInput'),
    slider:        $('versionSlider'),
    sliderLabel:   $('sliderLabel'),
    progressWrap:  $('progressWrap'),
    progressBar:   $('progressBar'),
    progressText:  $('progressText'),
    // live stats
    statEpisodes:  $('statEpisodes'),
    statStates:    $('statStates'),
    statEpsilon:   $('statEpsilon'),
    statBest:      $('statBest'),
    statVersion:   $('statVersion'),
    statLiveSteps: $('statLiveSteps'),
  };

  const ctx = els.canvas.getContext('2d');
  const cctx = els.curve.getContext('2d');

  // ---------------------------------------------------------------------------
  // Setup / reset
  // ---------------------------------------------------------------------------
  function buildAgent() {
    const seed = parseInt(els.seedInput.value, 10) || 12345;
    App.rng = mulberry32(seed);
    App.agent = new QLearningAgent({
      alpha: parseFloat(els.alphaInput.value),
      gamma: parseFloat(els.gammaInput.value),
      random: App.rng,
    });
    App.snapshots = [];
    App.rewardHistory = [];
    // Always capture the untrained policy as "version 0".
    captureSnapshot();
    refreshSlider();
    loadSelectedSnapshotIntoPlayer();
    drawCurve();
    updateStats();
  }

  function captureSnapshot() {
    const recent = App.rewardHistory.slice(-50);
    const avg = recent.length
      ? recent.reduce((a, b) => a + b, 0) / recent.length
      : 0;
    App.snapshots.push({
      episode: App.agent.episodesSeen,
      Q: App.agent.snapshotQ(),
      avgReward: avg,
    });
  }

  // ---------------------------------------------------------------------------
  // Training (time-sliced so the UI never freezes)
  // ---------------------------------------------------------------------------
  function runOneEpisode() {
    const env = new CartPole({ random: App.rng, maxSteps: 500 });
    let state = env.reset();
    let survived = 0;            // true environment reward = # steps survived
    let done = false;
    while (!done) {
      const action = App.agent.act(state);
      const res = env.step(action);

      // --- Reward shaping ---------------------------------------------------
      // The environment always pays +1. But if the episode just ended EARLY
      // (the pole fell or the cart left the track — i.e. BEFORE the 500-step
      // cap), we feed the agent a strong negative reward instead. This makes
      // "don't fall" a vivid signal and dramatically stabilises learning.
      const failedEarly = res.done && env.steps < env.maxSteps;
      const learnReward = failedEarly ? App.agent.failPenalty : res.reward;
      App.agent.learn(state, action, learnReward, res.state, res.done);

      state = res.state;
      survived += res.reward;    // record the *true* +1-per-step reward
      done = res.done;
    }
    App.agent.endEpisode();
    App.rewardHistory.push(survived);
    return survived;
  }

  function train() {
    if (App.training) return;
    const totalEpisodes = parseInt(els.episodesInput.value, 10) || 1000;
    const snapEvery = Math.max(1, parseInt(els.snapEvery.value, 10) || 100);

    App.training = true;
    App.cancelTraining = false;
    els.btnTrain.textContent = 'Stop training';
    els.btnTrain.classList.add('danger');
    els.progressWrap.style.display = 'block';

    let done = 0;
    const startEpisode = App.agent.episodesSeen;

    function chunk() {
      if (App.cancelTraining) return finish();

      // Run a batch of episodes per animation frame. Tabular updates are cheap,
      // so we can do many per frame and still stay responsive.
      const batch = 25;
      for (let i = 0; i < batch && done < totalEpisodes; i++) {
        runOneEpisode();
        done++;
        // Snapshot every `snapEvery` episodes (counted from this run's start).
        if (done % snapEvery === 0) captureSnapshot();
      }

      const pct = Math.round((done / totalEpisodes) * 100);
      els.progressBar.style.width = pct + '%';
      els.progressText.textContent =
        `Training… ${done}/${totalEpisodes} episodes (${pct}%)`;
      updateStats();

      if (done < totalEpisodes) {
        requestAnimationFrame(chunk);
      } else {
        finish();
      }
    }

    function finish() {
      // Always capture the final policy as the newest version.
      captureSnapshot();
      App.training = false;
      els.btnTrain.textContent = 'Train';
      els.btnTrain.classList.remove('danger');
      els.progressWrap.style.display = 'none';
      refreshSlider(/*jumpToEnd=*/true);
      loadSelectedSnapshotIntoPlayer();
      drawCurve();
      updateStats();
    }

    requestAnimationFrame(chunk);
  }

  // ---------------------------------------------------------------------------
  // Version slider — each tick is a stored snapshot of the policy
  // ---------------------------------------------------------------------------
  function refreshSlider(jumpToEnd) {
    const n = App.snapshots.length;
    els.slider.min = 0;
    els.slider.max = Math.max(0, n - 1);
    if (jumpToEnd) els.slider.value = n - 1;
    if (parseInt(els.slider.value, 10) > n - 1) els.slider.value = n - 1;
    updateSliderLabel();
  }

  function updateSliderLabel() {
    const idx = parseInt(els.slider.value, 10) || 0;
    const snap = App.snapshots[idx];
    if (!snap) { els.sliderLabel.textContent = '—'; return; }
    const avg = snap.avgReward ? snap.avgReward.toFixed(0) : '0';
    els.sliderLabel.textContent =
      `Version ${idx} / ${App.snapshots.length - 1}  ·  after ${snap.episode} episodes` +
      (snap.episode > 0 ? `  ·  ~${avg} avg reward` : '  ·  untrained');
    els.statVersion.textContent = `${snap.episode} ep`;
  }

  function loadSelectedSnapshotIntoPlayer() {
    const idx = parseInt(els.slider.value, 10) || 0;
    const snap = App.snapshots[idx];
    if (!snap) return;
    // The "player" is a throwaway agent that just holds the frozen Q-table and
    // always acts greedily — no learning, no exploration.
    App.playAgent = new QLearningAgent({ random: App.rng });
    App.playAgent.loadQ(snap.Q);
    resetPlayEpisode();
  }

  // ---------------------------------------------------------------------------
  // Playback loop — animate the selected version balancing the pole
  // ---------------------------------------------------------------------------
  function resetPlayEpisode() {
    App.playEnv = new CartPole({ random: App.rng, maxSteps: 500 });
    App.playEnv.reset();
    // Playback start: the cart begins at the MIDDLE of the track, at rest, and
    // the pole starts at a RANDOM (modest) tilt — so each run looks a little
    // different but always recoverable. (Training still uses the canonical Gym
    // reset; this custom start is only for the visualization.)
    const maxTilt = 0.10;                       // rad ≈ 5.7°  (well under the 12° limit)
    const tilt = (App.rng() * 2 - 1) * maxTilt; // uniform in [-maxTilt, +maxTilt]
    App.playEnv.state = { x: 0, xDot: 0, theta: tilt, thetaDot: 0 };
    App.playState = App.playEnv.getState();
    App.playSteps = 0;
    App.playReward = 0;
    App.playAcc = 0;          // physics-time accumulator (see playbackTick)
    App.playEnded = false;    // RL episode over (pole past 12° / off track / 500)
    App.contMode = null;      // continuation after the episode: 'control' | 'freefall'
    App.balanced = false;     // survived all 500 steps
  }

  function playbackTick(timestamp) {
    App.rafId = requestAnimationFrame(playbackTick);

    // We want the physics to run at its true 50 Hz (τ = 0.02 s) no matter the
    // monitor refresh rate. The trick is to ACCUMULATE real elapsed time and
    // consume it in fixed τ-sized chunks. (A 60 Hz frame is only ~16.7 ms,
    // which is < τ, so without accumulating leftover time the sim would never
    // advance — that was the original "cart doesn't move" bug.)
    if (!App.lastFrameTime) App.lastFrameTime = timestamp;
    let elapsed = (timestamp - App.lastFrameTime) / 1000;
    App.lastFrameTime = timestamp;
    elapsed = Math.min(elapsed, 0.1);            // avoid huge jumps after tab switch
    elapsed *= (App.speed || 1);                  // playback speed multiplier

    // The animation NEVER freezes — it keeps running until the user starts a
    // new run. Only the "steps survived" counter stops, the moment the RL
    // episode officially ends (pole past 12° / off track / 500-step cap).
    if (App.playing && App.playAgent && App.playEnv) {
      App.playAcc = (App.playAcc || 0) + elapsed;
      const tau = App.playEnv.tau;
      let safety = 0;
      while (App.playAcc >= tau && safety < 20) {
        App.playAcc -= tau;
        safety++;

        if (!App.playEnded) {
          // ---- Phase 1: the live RL episode (counter running) -------------
          const action = App.playAgent.greedyAction(App.playState);
          const res = App.playEnv.step(action);
          App.playState = res.state;
          App.playSteps += 1;            // "steps survived" — frozen once ended
          App.playReward += res.reward;
          if (res.done) {
            App.playEnded = true;        // counter stops here
            App.balanced = App.playSteps >= App.playEnv.maxSteps;
            // Survived the full run → keep balancing it (greedy control).
            // Fell over → let it swing freely as a pendulum (no force).
            App.contMode = App.balanced ? 'control' : 'freefall';
          }
        } else {
          // ---- Phase 2: keep animating, counter frozen -------------------
          if (App.contMode === 'control') {
            // Survived → keep balancing it indefinitely (no damping).
            App.playState = App.playEnv.stepPhysics(
              App.playAgent.greedyAction(App.playState));
          } else {
            // Fell → swing freely (no force) with light damping so it loses
            // energy and settles hanging straight down, instead of spinning.
            App.playState = App.playEnv.stepPhysics(null, 0.985);
          }
        }
      }
    }

    drawCartPole();
    els.statLiveSteps.textContent = App.playSteps;
  }

  // ---------------------------------------------------------------------------
  // Rendering: the cart-pole scene
  // ---------------------------------------------------------------------------
  function drawCartPole() {
    const W = els.canvas.width, H = els.canvas.height;
    ctx.clearRect(0, 0, W, H);

    // background
    ctx.fillStyle = '#0e1726';
    ctx.fillRect(0, 0, W, H);

    const s = App.playState || { x: 0, theta: 0 };
    const worldHalf = 2.4;                 // track extends from -2.4 .. +2.4
    const pxPerM = (W * 0.42) / worldHalf; // scale world metres -> pixels
    // Track sits near the vertical middle so there's room ABOVE for the upright
    // pole and BELOW for it to hang once it has toppled all the way down.
    const groundY = H * 0.52;
    // Cart centre in pixels, clamped so a drifting cart never leaves the canvas.
    let cx = W / 2 + s.x * pxPerM;
    cx = Math.max(46, Math.min(W - 46, cx));

    // track
    ctx.strokeStyle = '#33415c';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(W / 2 - worldHalf * pxPerM, groundY);
    ctx.lineTo(W / 2 + worldHalf * pxPerM, groundY);
    ctx.stroke();
    // track end markers (the cart loses if it passes these)
    ctx.fillStyle = '#ef4444';
    for (const sign of [-1, 1]) {
      const ex = W / 2 + sign * worldHalf * pxPerM;
      ctx.fillRect(ex - 1, groundY - 14, 2, 28);
    }

    // cart
    const cartW = 70, cartH = 34;
    ctx.fillStyle = '#38bdf8';
    roundRect(ctx, cx - cartW / 2, groundY - cartH / 2, cartW, cartH, 6);
    ctx.fill();
    // wheels
    ctx.fillStyle = '#0f172a';
    ctx.beginPath(); ctx.arc(cx - 20, groundY + cartH / 2 - 2, 7, 0, 7); ctx.fill();
    ctx.beginPath(); ctx.arc(cx + 20, groundY + cartH / 2 - 2, 7, 0, 7); ctx.fill();

    // pole — the full pole length is 2*l metres; scale it up slightly (×1.6)
    // purely so it reads clearly on screen.
    const poleHalfLen = App.playEnv ? App.playEnv.length : 0.5; // metres
    const poleLenPx = (2 * poleHalfLen) * pxPerM * 1.6;
    const pivotX = cx, pivotY = groundY - cartH / 2;
    const tipX = pivotX + Math.sin(s.theta) * poleLenPx;
    const tipY = pivotY - Math.cos(s.theta) * poleLenPx;
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 10;
    ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(pivotX, pivotY); ctx.lineTo(tipX, tipY); ctx.stroke();
    // pivot
    ctx.fillStyle = '#fbbf24';
    ctx.beginPath(); ctx.arc(pivotX, pivotY, 5, 0, 7); ctx.fill();

    // angle readout — normalised to [-180°, 180°] so it stays readable even
    // after the pole has swung through many rotations.
    const normTheta = Math.atan2(Math.sin(s.theta), Math.cos(s.theta));
    const deg = (normTheta * 180 / Math.PI).toFixed(1);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '13px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`θ = ${deg}°   x = ${s.x.toFixed(2)} m   step = ${App.playSteps}`, 12, 22);

    // Non-blocking status banner once the episode has ended. We do NOT darken
    // or freeze the scene — the pendulum keeps swinging (or the agent keeps
    // balancing) underneath; only the step counter has stopped.
    if (App.playEnded) {
      const msg = App.balanced
        ? `✓ Balanced all ${App.playSteps} steps — still balancing · 🎲 New random start to retry`
        : `✗ Pole fell after ${App.playSteps} steps · 🎲 New random start to retry`;
      ctx.textAlign = 'center';
      ctx.fillStyle = App.balanced ? '#4ade80' : '#f87171';
      ctx.font = 'bold 14px system-ui, sans-serif';
      ctx.fillText(msg, W / 2, H - 16);
    }
  }

  function roundRect(c, x, y, w, h, r) {
    c.beginPath();
    c.moveTo(x + r, y);
    c.arcTo(x + w, y, x + w, y + h, r);
    c.arcTo(x + w, y + h, x, y + h, r);
    c.arcTo(x, y + h, x, y, r);
    c.arcTo(x, y, x + w, y, r);
    c.closePath();
  }

  // ---------------------------------------------------------------------------
  // Rendering: the learning curve (episode reward over training)
  // ---------------------------------------------------------------------------
  function drawCurve() {
    const W = els.curve.width, H = els.curve.height;
    cctx.clearRect(0, 0, W, H);
    cctx.fillStyle = '#0e1726';
    cctx.fillRect(0, 0, W, H);

    const pad = { l: 38, r: 10, t: 12, b: 22 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const data = App.rewardHistory;
    const maxR = 500; // episode cap

    // axes
    cctx.strokeStyle = '#33415c';
    cctx.lineWidth = 1;
    cctx.beginPath();
    cctx.moveTo(pad.l, pad.t); cctx.lineTo(pad.l, pad.t + plotH);
    cctx.lineTo(pad.l + plotW, pad.t + plotH);
    cctx.stroke();

    cctx.fillStyle = '#64748b';
    cctx.font = '10px ui-monospace, monospace';
    cctx.textAlign = 'right';
    cctx.fillText('500', pad.l - 4, pad.t + 8);
    cctx.fillText('0', pad.l - 4, pad.t + plotH);
    cctx.textAlign = 'center';
    cctx.fillText('episode', pad.l + plotW / 2, H - 4);

    if (data.length < 2) {
      cctx.fillStyle = '#475569';
      cctx.textAlign = 'center';
      cctx.fillText('Learning curve appears here after you train.',
        pad.l + plotW / 2, pad.t + plotH / 2);
      return;
    }

    const n = data.length;
    const xAt = (i) => pad.l + (i / (n - 1)) * plotW;
    const yAt = (v) => pad.t + plotH - (Math.min(v, maxR) / maxR) * plotH;

    // raw reward (faint)
    cctx.strokeStyle = 'rgba(56,189,248,0.25)';
    cctx.lineWidth = 1;
    cctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = xAt(i), y = yAt(data[i]);
      i ? cctx.lineTo(x, y) : cctx.moveTo(x, y);
    }
    cctx.stroke();

    // moving average (bold) — the trend the eye should follow
    const win = Math.max(1, Math.floor(n / 60));
    cctx.strokeStyle = '#38bdf8';
    cctx.lineWidth = 2;
    cctx.beginPath();
    let run = 0;
    for (let i = 0; i < n; i++) {
      run += data[i];
      if (i >= win) run -= data[i - win];
      const avg = run / Math.min(i + 1, win);
      const x = xAt(i), y = yAt(avg);
      i ? cctx.lineTo(x, y) : cctx.moveTo(x, y);
    }
    cctx.stroke();

    // markers for where snapshots were taken
    cctx.fillStyle = '#f59e0b';
    for (const snap of App.snapshots) {
      if (snap.episode === 0 || snap.episode > n) continue;
      const x = xAt(snap.episode - 1);
      cctx.beginPath();
      cctx.arc(x, pad.t + plotH, 2.5, 0, 7);
      cctx.fill();
    }
  }

  // ---------------------------------------------------------------------------
  // Stats panel
  // ---------------------------------------------------------------------------
  function updateStats() {
    els.statEpisodes.textContent = App.agent ? App.agent.episodesSeen : 0;
    els.statStates.textContent   = App.agent ? App.agent.statesVisited() : 0;
    els.statEpsilon.textContent  = App.agent ? App.agent.epsilon.toFixed(3) : '—';
    const best = App.rewardHistory.length ? Math.max(...App.rewardHistory) : 0;
    els.statBest.textContent = best;
  }

  // ---------------------------------------------------------------------------
  // Event wiring
  // ---------------------------------------------------------------------------
  els.btnTrain.addEventListener('click', () => {
    if (App.training) { App.cancelTraining = true; }
    else { train(); }
  });

  els.btnReset.addEventListener('click', () => {
    if (App.training) App.cancelTraining = true;
    buildAgent();
  });

  els.btnPlayPause.addEventListener('click', () => {
    App.playing = !App.playing;
    els.btnPlayPause.textContent = App.playing ? '⏸ Pause' : '▶ Play';
  });

  // Start a brand-new run from a fresh random pose with the currently selected
  // version — exactly the "choose/random a starting point and watch it go" flow.
  els.btnNewStart.addEventListener('click', () => {
    App.playEnded = false;
    resetPlayEpisode();
    App.playing = true;
    els.btnPlayPause.textContent = '⏸ Pause';
  });

  els.speedSelect.addEventListener('change', () => {
    App.speed = parseFloat(els.speedSelect.value) || 1;
  });

  els.slider.addEventListener('input', () => {
    updateSliderLabel();
    loadSelectedSnapshotIntoPlayer();
  });

  // Rebuild the agent when hyper-parameters or seed change (keeps things simple
  // and predictable — changing α/γ/seed starts a fresh brain).
  for (const id of ['alphaInput', 'gammaInput', 'seedInput']) {
    els[id].addEventListener('change', buildAgent);
  }

  // ---------------------------------------------------------------------------
  // Boot
  // ---------------------------------------------------------------------------
  buildAgent();
  els.btnPlayPause.textContent = '⏸ Pause';
  App.rafId = requestAnimationFrame(playbackTick);
})();
