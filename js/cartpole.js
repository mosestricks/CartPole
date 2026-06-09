/* ============================================================================
 * cartpole.js — The CartPole physics environment (the "world" / MDP dynamics)
 * ----------------------------------------------------------------------------
 * This is a faithful re-implementation of the classic "CartPole-v1" environment
 * (Barto, Sutton & Anderson 1983; popularised by OpenAI Gym).
 *
 * THE PHYSICAL SYSTEM
 *   A cart slides on a frictionless 1-D track. A rigid pole is attached to the
 *   cart by an un-actuated hinge. The agent can only push the cart LEFT or RIGHT
 *   with a fixed-magnitude force. The goal is to keep the pole balanced upright
 *   and the cart near the centre for as long as possible.
 *
 * THE STATE  s = (x, x_dot, theta, theta_dot)   ∈ ℝ⁴
 *   x         : cart position on the track            (metres, 0 = centre)
 *   x_dot     : cart velocity                         (m/s)
 *   theta     : pole angle from vertical              (radians, 0 = upright)
 *   theta_dot : pole angular velocity                 (rad/s)
 *
 * THE ACTION  a ∈ {0, 1}
 *   0 -> push cart LEFT  (force = -force_mag)
 *   1 -> push cart RIGHT (force = +force_mag)
 *
 * THE REWARD  r
 *   +1 for every timestep the pole stays up. The agent therefore maximises
 *   reward simply by surviving as long as possible.
 *
 * TERMINATION (the episode ends when)
 *   |theta| > 12°  (pole has fallen too far), OR
 *   |x|     > 2.4  (cart ran off the edge of the track), OR
 *   step count reaches maxSteps (a "solved" success cap).
 *
 * THE EQUATIONS OF MOTION  (see MATH.md for the full derivation)
 *   With  M = total mass, m = pole mass, l = pole half-length, g = gravity,
 *   and a control force F applied to the cart, the accelerations are:
 *
 *     temp        = ( F + m·l·theta_dot²·sinθ ) / M
 *     theta_ddot  = ( g·sinθ − cosθ·temp ) / ( l·(4/3 − m·cos²θ / M) )
 *     x_ddot      = temp − m·l·theta_ddot·cosθ / M
 *
 *   We then integrate forward by one timestep τ using SEMI-IMPLICIT EULER
 *   (this is exactly what Gym uses by default):
 *
 *     x          += τ · x_dot
 *     x_dot      += τ · x_ddot
 *     theta      += τ · theta_dot
 *     theta_dot  += τ · theta_ddot
 * ==========================================================================*/

(function (global) {
  'use strict';

  class CartPole {
    constructor(opts) {
      opts = opts || {};

      // ---- Physical constants (identical to CartPole-v1) -------------------
      this.gravity        = 9.8;   // g   : gravitational acceleration (m/s²)
      this.massCart       = 1.0;   // M_c : mass of the cart (kg)
      this.massPole       = 0.1;   // m   : mass of the pole (kg)
      this.totalMass      = this.massCart + this.massPole;        // M
      this.length         = 0.5;   // l   : HALF the pole's length (m)
      this.poleMassLength = this.massPole * this.length;          // m·l
      this.forceMag       = 10.0;  // |F| : magnitude of the push (newtons)
      this.tau            = 0.02;  // τ   : seconds between state updates (50 Hz)

      // ---- Termination thresholds -----------------------------------------
      this.thetaThreshold = 12 * Math.PI / 180; // 12° in radians ≈ 0.2095
      this.xThreshold     = 2.4;                 // track half-width (m)
      this.maxSteps       = opts.maxSteps || 500;

      // RNG is injected so training runs can be made reproducible.
      this.random = opts.random || Math.random;

      this.reset();
    }

    /* Start a fresh episode. The initial state is a small random perturbation
     * around the upright equilibrium, uniform in [-0.05, +0.05] per dimension.
     * Returns the starting state. */
    reset() {
      const u = () => (this.random() * 0.1) - 0.05;
      this.state = { x: u(), xDot: u(), theta: u(), thetaDot: u() };
      this.steps = 0;
      this.done  = false;
      return this.getState();
    }

    getState() {
      const s = this.state;
      return { x: s.x, xDot: s.xDot, theta: s.theta, thetaDot: s.thetaDot };
    }

    /* Integrate the equations of motion by ONE timestep under a given force.
     * Shared by step() (training/control) and stepPhysics() (the fall
     * animation). Mutates this.state in place. */
    _integrate(force) {
      const s = this.state;
      const cosT = Math.cos(s.theta);
      const sinT = Math.sin(s.theta);

      // --- Equations of motion (see header / MATH.md) ----------------------
      const temp = (force + this.poleMassLength * s.thetaDot * s.thetaDot * sinT)
                 / this.totalMass;

      const thetaAcc = (this.gravity * sinT - cosT * temp)
                     / (this.length * (4.0 / 3.0
                        - this.massPole * cosT * cosT / this.totalMass));

      const xAcc = temp - this.poleMassLength * thetaAcc * cosT / this.totalMass;

      // --- Semi-implicit Euler integration ---------------------------------
      s.x        += this.tau * s.xDot;
      s.xDot     += this.tau * xAcc;
      s.theta    += this.tau * s.thetaDot;
      s.thetaDot += this.tau * thetaAcc;
    }

    /* Advance the simulation by one timestep given an action (0 or 1).
     * Returns { state, reward, done }. This is the RL transition: it counts
     * steps, checks termination, and pays reward. */
    step(action) {
      if (this.done) {
        // Episode already finished; calling step again is a no-op with r=0.
        return { state: this.getState(), reward: 0, done: true };
      }

      const force = action === 1 ? this.forceMag : -this.forceMag;
      this._integrate(force);
      this.steps += 1;

      // --- Check termination -----------------------------------------------
      const s = this.state;
      const fell     = Math.abs(s.theta) > this.thetaThreshold;
      const offTrack = Math.abs(s.x) > this.xThreshold;
      const timeUp   = this.steps >= this.maxSteps;
      this.done = fell || offTrack || timeUp;

      // Reward is +1 for every surviving step (including the terminal one,
      // matching Gym's convention).
      return { state: this.getState(), reward: 1.0, done: this.done };
    }

    /* Pure physics step that IGNORES termination — used only to animate the
     * pole AFTER the RL episode is already over.
     * Pass action 0/1 to apply a force, or null/undefined for NO force (the
     * pole then falls naturally under gravity, like a pendulum).
     * `damping` (0..1, default 1 = none) bleeds energy out of the velocities
     * each step — a stand-in for friction/air-resistance, so a free-swinging
     * pole eventually settles hanging straight down instead of spinning or
     * drifting forever. */
    stepPhysics(action, damping) {
      const force = action == null ? 0
                  : (action === 1 ? this.forceMag : -this.forceMag);
      this._integrate(force);
      if (damping != null && damping !== 1) {
        this.state.thetaDot *= damping;
        this.state.xDot     *= damping;
      }
      return this.getState();
    }
  }

  global.CartPole = CartPole;
})(typeof window !== 'undefined' ? window : globalThis);
