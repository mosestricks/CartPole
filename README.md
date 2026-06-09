# 🛒 CartPole — Reinforcement Learning Playground

The single most classic RL example, implemented from scratch with **no
dependencies** and a visual, interactive UI. An agent learns by trial and error
to balance a pole on a moving cart using **tabular Q-learning**.

![The CartPole system: a cart on a track with a hinged pole, state (x, ẋ, θ, θ̇), and a left/right push force](assets/cartpole-diagram.svg)

> A cart slides on a track; a pole is hinged to it. The only thing the agent can
> do is push the cart **left** or **right**. Goal: keep the pole upright as long
> as possible (max 500 steps).

---

## How to run

It's a static web app — **no build step, no npm install**.

**Option A — just open it.** Double-click `index.html` (or drag it into a
browser). Everything is plain JS and works from `file://`.

**Option B — tiny local server** (recommended; avoids any browser file-access
quirks):

```bash
cd /Users/ouriel/LightricksProjects/LTX2/Learning/CartPole
python3 -m http.server 8000
# then open http://localhost:8000
```

---

## What you can do (your 5 requirements)

1. **Visualization** — the left panel animates the cart and pole in real time
   (HTML5 canvas, 50 Hz physics). A live learning-curve chart shows reward per
   episode climbing toward 500.
2. **Reset the learning** — the **↺ Reset learning** button wipes the Q-table
   back to zero (a brand-new, untrained brain). Changing α, γ, or the random
   seed also starts fresh.
3. **Choose how many steps & retry** — set **Episodes to train**, click
   **Train**, watch progress, then train again (training *continues* from where
   it left off, accumulating snapshots). Reset first if you want a clean run.
4. **Slider across training versions** — the **Training-version slider** scrubs
   through frozen snapshots of the policy saved every *N* episodes (configurable
   via **Snapshot every**). Drag it from version 0 (untrained, flails and drops
   the pole immediately) to the final version (balances for the full 500 steps).
   The live animation always reflects the version you've selected.
5. **Documented math** — see **`MATH.md`** for the full derivation (physics +
   Q-learning), and a one-screen summary at the bottom of the page. Every source
   file is heavily commented.

---

## Files

| File | What it is |
|------|-----------|
| `index.html` | UI layout + the on-page math summary |
| `styles.css` | styling |
| `js/cartpole.js` | the **environment**: physics, state, reward, termination |
| `js/agent.js` | the **agent**: tabular Q-learning, discretization, ε/α decay |
| `js/app.js` | UI wiring: training loop, snapshots, slider, rendering, charts |
| `MATH.md` | **full math reference** (read this before we talk) |

---

## The 60-second mental model

- The **world** is described by 4 numbers: cart position & velocity, pole angle &
  angular velocity. Physics (in `cartpole.js`) evolves them; the agent gets `+1`
  reward each step it survives.
- The **agent** keeps a table `Q(state, action)` = "how good is pushing
  left/right from here?" It improves the table with the **Q-learning rule**:

  ```
  Q(s,a) ← Q(s,a) + α · [ r + γ · maxₐ' Q(s',a') − Q(s,a) ]
  ```

- It **explores** randomly early on (ε-greedy) and **exploits** its table later.
- Continuous state is **discretized into bins** so the table is finite.
- Each saved snapshot is a frozen copy of that table — the slider lets you
  replay any of them.

---

## Tuning notes (how the defaults were chosen)

The defaults were picked by a parameter sweep (the throwaway scripts are gone,
but the conclusions stand) optimising for *reliable, stable* learning across many
random seeds:

- **Bins `1×1×6×12`** (ignore cart x/ẋ, focus on the pole): solves fastest and
  most reliably. With ~50 visited states the table is tiny.
- **Terminal failure penalty `−10`**: the single biggest accelerator. Pure
  `+1`-only reward learns slowly.
- **Decaying α (0.2 → 0.01)**: without this, the policy *oscillates* — it would
  reach 500 then catastrophically forget. Decaying α settles it.
- **γ = 0.99, ε decay to 0.01**: standard, robust choices.

With `Episodes = 2000` the agent reliably balances for the full 500 steps across
every seed tested. Mid-training the curve genuinely fluctuates (a real property
of tabular Q-learning with bootstrapping) — that's why intermediate slider
positions may look shaky while the final version is solid.

---

## Things to try (and talk about)

- Train 300 episodes vs 2000 and compare slider extremes.
- Set the failure penalty's effect: it's in `agent.js` (`failPenalty`). Try `-1`.
- Watch the trained cart **drift sideways** — it balances the pole but doesn't
  centre itself, because it never "sees" its position. Add `x`/`ẋ` bins in
  `agent.js` (`DEFAULTS.bins`) and see the behaviour change.
- Crank `γ` down to 0.9 and watch learning get shortsighted.
