/* ============================================================================
 * agent.js — Tabular Q-Learning agent with state discretization
 * ----------------------------------------------------------------------------
 * This is the "brain". It learns a table  Q(s, a)  that estimates the expected
 * total future reward of taking action a in state s and then behaving greedily.
 *
 * WHY DISCRETIZE?
 *   The CartPole state is 4 continuous real numbers, so there are infinitely
 *   many states — we can't store a value for each. Classic tabular Q-learning
 *   needs a FINITE set of states, so we chop each continuous dimension into a
 *   handful of "bins". Every continuous state then maps to one discrete cell,
 *   and we keep one Q-value per (cell, action).
 *
 * THE Q-LEARNING UPDATE RULE  (the heart of everything — see MATH.md)
 *
 *     Q(s,a) ← Q(s,a) + α · [ r + γ · maxₐ' Q(s',a')  −  Q(s,a) ]
 *              \_____/        \_______________________/   \____/
 *              old value          TD target (what we      old value
 *                                 now think it's worth)
 *
 *   The bracketed quantity is the TEMPORAL-DIFFERENCE (TD) ERROR: the gap
 *   between our old estimate and a fresh, slightly-more-informed estimate
 *   ( the reward we just got, plus our best guess of the value of where we
 *   landed ). We nudge Q a fraction α toward closing that gap.
 *
 *   α (alpha)   learning rate  — how big a step we take toward the TD target.
 *   γ (gamma)   discount factor — how much we value future vs. immediate reward.
 *   ε (epsilon) exploration rate — probability of taking a RANDOM action
 *               instead of the greedy one, so we keep discovering the world.
 *
 * EPSILON-GREEDY EXPLORATION
 *   With probability ε pick a uniformly random action (explore); otherwise pick
 *   argmaxₐ Q(s,a) (exploit). ε starts high (act almost randomly, learn the
 *   landscape) and DECAYS toward a small floor (act mostly greedily once the
 *   table is informative).
 * ==========================================================================*/

(function (global) {
  'use strict';

  // Default hyper-parameters. These are exposed in the UI so they can be tuned.
  // They were chosen by a sweep (see README "Tuning notes") to learn reliably
  // and STABLY across random seeds.
  const DEFAULTS = {
    alpha:        0.2,    // α  initial learning rate
    alphaMin:     0.01,   // α  floor — we DECAY α so late learning is stable
    alphaDecay:   0.0025, // how fast α falls (exponential in episode #)
    gamma:        0.99,   // γ  discount factor
    epsilonStart: 1.0,    // ε  initial exploration (100% random)
    epsilonMin:   0.01,   // ε  floor (always keep a little exploration)
    epsilonDecay: 0.004,  // controls how fast ε falls (exponential in episode #)
    // Terminal failure penalty (reward shaping): when an episode ends EARLY
    // because the pole fell / cart left the track, we hand the agent this
    // (negative) reward instead of the usual +1. It is a strong "that was bad"
    // signal that makes learning far faster and more stable. See MATH.md.
    failPenalty:  -10,
    // Number of bins per state dimension. We deliberately give the cart
    // position (x) and cart velocity (ẋ) just ONE bin each — i.e. we ignore
    // them — because the pole angle (θ) and its angular velocity (θ̇) are what
    // actually matter for balancing. Fewer states ⇒ faster, more reliable
    // learning. (A nice talking point: the trained cart balances the pole but
    // doesn't bother to stay centred, precisely because it never "sees" x.)
    bins: { x: 1, xDot: 1, theta: 6, thetaDot: 12 },
  };

  class QLearningAgent {
    constructor(opts) {
      opts = opts || {};
      this.alphaStart   = opts.alpha        ?? DEFAULTS.alpha;
      this.alphaMin     = opts.alphaMin     ?? DEFAULTS.alphaMin;
      this.alphaDecay   = opts.alphaDecay   ?? DEFAULTS.alphaDecay;
      this.gamma        = opts.gamma        ?? DEFAULTS.gamma;
      this.epsilonStart = opts.epsilonStart ?? DEFAULTS.epsilonStart;
      this.epsilonMin   = opts.epsilonMin   ?? DEFAULTS.epsilonMin;
      this.epsilonDecay = opts.epsilonDecay ?? DEFAULTS.epsilonDecay;
      this.failPenalty  = opts.failPenalty  ?? DEFAULTS.failPenalty;
      this.bins         = opts.bins         ?? DEFAULTS.bins;
      this.nActions     = 2;
      this.random       = opts.random || Math.random;

      // The ranges over which we lay down bins. Values outside the range get
      // clamped into the first/last bin. The velocity ranges are intentionally
      // narrower than physically possible — extreme velocities are rare and we
      // don't want to waste bins on them.
      this.ranges = {
        x:        [-2.4, 2.4],
        xDot:     [-3.0, 3.0],
        theta:    [-0.2095, 0.2095], // ±12°
        thetaDot: [-3.5, 3.5],
      };

      this.reset();
    }

    /* Wipe all learning: zero out the Q-table and reset exploration. */
    reset() {
      this.Q = new Map();          // key: discrete-state string -> Float64Array(nActions)
      this.epsilon = this.epsilonStart;
      this.alpha = this.alphaStart;
      this.episodesSeen = 0;
    }

    // ---- Discretization ----------------------------------------------------
    /* Map one continuous value to a bin index in [0, nBins-1]. */
    _bin(value, [lo, hi], nBins) {
      if (value <= lo) return 0;
      if (value >= hi) return nBins - 1;
      const frac = (value - lo) / (hi - lo);   // 0..1
      return Math.min(nBins - 1, Math.floor(frac * nBins));
    }

    /* Turn a continuous state into a discrete key like "1,2,4,3". */
    discretize(state) {
      const b = this.bins, r = this.ranges;
      const ix  = this._bin(state.x,        r.x,        b.x);
      const ixd = this._bin(state.xDot,     r.xDot,     b.xDot);
      const it  = this._bin(state.theta,    r.theta,    b.theta);
      const itd = this._bin(state.thetaDot, r.thetaDot, b.thetaDot);
      return ix + ',' + ixd + ',' + it + ',' + itd;
    }

    /* Fetch the Q-values [Q(s,0), Q(s,1)] for a discrete key, creating a
     * fresh zero-initialised entry the first time we see a state. */
    _qRow(key) {
      let row = this.Q.get(key);
      if (!row) {
        row = new Float64Array(this.nActions); // optimistic? no — zeros.
        this.Q.set(key, row);
      }
      return row;
    }

    /* Greedy action: argmaxₐ Q(s,a). Ties broken randomly so we don't bias
     * toward "left" just because it has index 0. */
    greedyAction(state) {
      const row = this._qRow(this.discretize(state));
      if (row[0] === row[1]) return this.random() < 0.5 ? 0 : 1;
      return row[0] > row[1] ? 0 : 1;
    }

    /* ε-greedy action used during TRAINING. */
    act(state) {
      if (this.random() < this.epsilon) {
        return this.random() < 0.5 ? 0 : 1; // explore
      }
      return this.greedyAction(state);      // exploit
    }

    /* The Q-learning update for a single transition (s, a, r, s', done). */
    learn(state, action, reward, nextState, done) {
      const key     = this.discretize(state);
      const row     = this._qRow(key);
      const nextRow = this._qRow(this.discretize(nextState));

      // Bootstrapped estimate of the next state's value (0 if terminal — there
      // is no future once the episode has ended).
      const maxNext = done ? 0 : Math.max(nextRow[0], nextRow[1]);

      const tdTarget = reward + this.gamma * maxNext;
      const tdError  = tdTarget - row[action];
      row[action]   += this.alpha * tdError;
    }

    /* Call once at the end of each episode to decay BOTH exploration (ε) and
     * the learning rate (α). Both follow the same exponential-decay-to-a-floor
     * shape:   v = v_min + (v_start − v_min) · exp(−decay · episode#)
     * Decaying ε  → explore early, exploit late.
     * Decaying α  → take big learning steps early, fine-tune (and stop
     *               thrashing the table) late. This is what keeps the trained
     *               policy stable instead of oscillating. */
    endEpisode() {
      this.episodesSeen += 1;
      const e = this.episodesSeen;
      this.epsilon = this.epsilonMin
        + (this.epsilonStart - this.epsilonMin) * Math.exp(-this.epsilonDecay * e);
      this.alpha = this.alphaMin
        + (this.alphaStart - this.alphaMin) * Math.exp(-this.alphaDecay * e);
    }

    /* Deep copy of the Q-table, used to freeze a "version" of the policy so the
     * slider can replay how the agent behaved after N training episodes. */
    snapshotQ() {
      const copy = new Map();
      for (const [k, v] of this.Q) copy.set(k, Float64Array.from(v));
      return copy;
    }

    /* Load a previously taken snapshot back in (used when replaying a version).*/
    loadQ(snapshot) {
      const copy = new Map();
      for (const [k, v] of snapshot) copy.set(k, Float64Array.from(v));
      this.Q = copy;
    }

    /* How many discrete states have actually been visited so far. */
    statesVisited() {
      return this.Q.size;
    }
  }

  QLearningAgent.DEFAULTS = DEFAULTS;
  global.QLearningAgent = QLearningAgent;
})(typeof window !== 'undefined' ? window : globalThis);
