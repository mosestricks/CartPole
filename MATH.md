# The Math of CartPole + Q-Learning

This document is the reference for the conversation we'll have about this example.
It has two halves:

1. **The environment** — the physics of the cart and pole (the "world").
2. **The agent** — how tabular Q-learning learns to control that world.

Notation: vectors are plain; `·` is multiplication; subscripts index time
(`s_t`) or actions (`Q(s,a)`).

---

## Part 1 — The Environment (the MDP)

Reinforcement learning models the world as a **Markov Decision Process (MDP)**,
the tuple `(S, A, P, R, γ)`:

| Symbol | Meaning | In CartPole |
|--------|---------|-------------|
| `S` | set of states | `(x, ẋ, θ, θ̇) ∈ ℝ⁴` |
| `A` | set of actions | `{0 = push left, 1 = push right}` |
| `P` | transition dynamics `P(s'|s,a)` | the physics below (deterministic) |
| `R` | reward function | `+1` per surviving step |
| `γ` | discount factor | `0.99` |

**Markov property**: the next state depends *only* on the current state and
action, not on the full history. CartPole satisfies this because the four state
variables fully describe the physical configuration and its motion.

### 1.1 The state

```
s = (x, ẋ, θ, θ̇)
      │  │  │  └ θ̇  pole angular velocity  (rad/s)
      │  │  └─── θ   pole angle from vertical (rad, 0 = straight up)
      │  └────── ẋ   cart velocity          (m/s)
      └───────── x   cart position          (m, 0 = track centre)
```

### 1.2 The actions

A single discrete choice each step: push the cart left or right with a **fixed**
force magnitude `F = ±10 N`. There is no "do nothing" and no variable force —
this is what makes balancing non-trivial (you must constantly correct, and you
can only bang-bang left/right).

### 1.3 The reward

```
r_t = +1   for every timestep the episode is still alive
```

Because total return is the sum of rewards, **maximising reward ≡ surviving as
long as possible**. There is no explicit "keep the pole up" term — staying up
*is* how you keep collecting +1.

### 1.4 Termination

An episode ends when any of:

```
|θ| > 12° (= 0.2095 rad)     ← pole has fallen too far
|x| > 2.4 m                  ← cart ran off the track
t   ≥ 500 steps              ← success cap ("solved")
```

### 1.5 The equations of motion

Let

```
g  = 9.8     gravitational acceleration (m/s²)
m  = 0.1     pole mass (kg)
M  = 1.1     total mass = cart (1.0) + pole (0.1)
l  = 0.5     HALF the pole length (m)
F  = ±10     applied force (N), sign set by the action
τ  = 0.02    timestep (s)  → 50 Hz simulation
```

The cart–pole is a constrained two-body system. Applying Newton–Euler mechanics
(sum of forces on the cart, torque about the hinge) and solving the resulting
2×2 linear system for the two accelerations gives the standard closed form used
by OpenAI Gym:

```
                F + m·l·θ̇²·sinθ
temp  =  ─────────────────────────                          (1)
                    M

              g·sinθ  −  cosθ·temp
θ̈     =  ────────────────────────────────────              (2)
          l·( 4/3  −  (m·cos²θ) / M )

ẍ     =  temp  −  (m·l·θ̈·cosθ) / M                          (3)
```

**Where these come from (sketch):**

- Horizontal force balance on the whole system relates `ẍ`, `θ̈`, and `F`.
- Rotational dynamics of the pole about the hinge relate `θ̈`, `ẍ`, and gravity.
- The `4/3` factor is `1 + 1/3`: a uniform rod's moment of inertia about its end
  is `(1/3) m (2l)²`, and writing the rod's rotational equation in terms of its
  centre of mass produces the `4/3` coefficient. (Full Lagrangian derivations are
  in any classical-mechanics text; equations (1)–(3) are the algebraic result.)

### 1.6 Integration — semi-implicit (symplectic) Euler

We step the continuous ODE forward by `τ` using **semi-implicit Euler**: update
each velocity first, then use the *new* velocity to update the position. This is
exactly Gym's default (`kinematics_integrator = "euler"`):

```
x   ← x   + τ · ẋ
ẋ   ← ẋ   + τ · ẍ
θ   ← θ   + τ · θ̇
θ̇   ← θ̇   + τ · θ̈
```

(Code note: in `cartpole.js` the position uses the pre-update velocity, matching
Gym line-for-line. Semi-implicit Euler is more energy-stable than the fully
explicit variant, which matters for an inverted pendulum.)

---

## Part 2 — The Agent (Q-Learning)

### 2.1 Return, policy, value

The **return** from time `t` is the discounted sum of future rewards:

```
G_t = r_{t+1} + γ·r_{t+2} + γ²·r_{t+3} + …  =  Σ_{k≥0} γ^k · r_{t+1+k}
```

`γ ∈ [0,1)` (here 0.99) makes rewards now worth slightly more than rewards
later, and keeps `G_t` finite. A **policy** `π(a|s)` chooses actions. The
**action-value function** is the expected return of taking `a` in `s` then
following `π`:

```
Qπ(s,a) = E_π [ G_t | s_t = s, a_t = a ]
```

The **optimal** action-value `Q*(s,a)` satisfies the **Bellman optimality
equation**:

```
Q*(s,a) = E[ r + γ · maxₐ' Q*(s', a') ]
```

i.e. the value of `(s,a)` is the immediate reward plus the discounted value of
acting optimally ever after. If we knew `Q*`, the optimal policy is just
`π*(s) = argmaxₐ Q*(s,a)`.

### 2.2 The Q-learning update

We don't know `Q*`, so we **estimate** it in a table `Q` and improve it from
experience. After observing a transition `(s, a, r, s')`, Q-learning does:

```
                       ┌──────────── TD target ────────────┐
Q(s,a)  ←  Q(s,a)  +  α·[ r + γ·maxₐ' Q(s',a')  −  Q(s,a) ]
                          └──────────────────────────────────┘
                                     TD error  δ
```

- **TD target** `r + γ·maxₐ' Q(s',a')` is a fresh, slightly-better estimate of
  `Q(s,a)`: the reward we actually got, plus our current best guess for the
  value of where we landed.
- **TD error** `δ = target − Q(s,a)` is the "surprise" — how wrong our old
  estimate was.
- **Learning rate** `α` is the fraction of that surprise we absorb. `α=1` would
  overwrite the estimate entirely; `α→0` would never update.

At a terminal transition there is no future, so we use `target = r` (the
`maxₐ' Q(s',a')` term is dropped / treated as 0).

**Why this is "off-policy":** the update uses `maxₐ'` (the value of the *best*
next action) regardless of which action exploration actually takes next. So
Q-learning learns the *optimal greedy* policy even while behaving exploratorily.

### 2.3 Exploration vs. exploitation (ε-greedy)

If the agent always took the current-best action it might never discover better
ones. So during training it acts **ε-greedy**:

```
a = { random action            with probability ε      (explore)
    { argmaxₐ Q(s,a)           with probability 1−ε    (exploit)
```

We start at `ε = 1.0` (act randomly — map out the landscape) and decay toward a
floor `ε_min = 0.01`:

```
ε(e) = ε_min + (ε_start − ε_min) · exp(−λ_ε · e)        (e = episode number)
```

### 2.4 Learning-rate decay (for stability)

Constant `α` makes a tabular agent **oscillate**: late in training a single
unlucky episode can overwrite hard-won values. We therefore decay `α` the same
way as `ε`:

```
α(e) = α_min + (α_start − α_min) · exp(−λ_α · e)
```

Big steps early (learn fast), small steps late (fine-tune, stop thrashing). This
is the single most important change that turns a wildly-fluctuating learning
curve into one that settles at 500.

### 2.5 Discretization (continuous → table)

Tabular Q-learning needs finitely many states, but `(x, ẋ, θ, θ̇)` is
continuous. We bin each dimension:

| Dimension | Bins | Range | Why |
|-----------|------|-------|-----|
| `x`  cart position        | **1** | — | ignored: doesn't matter for short-horizon balance |
| `ẋ`  cart velocity        | **1** | — | ignored: same |
| `θ`  pole angle           | **6** | ±0.2095 rad | the thing we must control |
| `θ̇`  pole angular velocity| **12**| ±3.5 rad/s | the lead indicator of falling |

That's `1·1·6·12 = 72` possible discrete states (only ~50 are ever visited),
each with 2 Q-values. The whole "brain" is a table of ~100 numbers.

> **Talking point.** Giving `x` and `ẋ` a single bin means the agent literally
> cannot perceive *where* the cart is — only the pole's tilt. It still balances
> for the full 500 steps, but you'll see it slowly drift, because nothing in its
> state or reward ever tells it to stay centred. Add position bins (and/or a
> centring reward) and the behaviour changes. This is a clean illustration of
> *"the agent optimises exactly what you measure and reward, nothing more."*

### 2.6 Reward shaping — the terminal penalty

The raw reward is `+1` per step, `+1` even on the final falling step. That makes
"falling now" and "surviving" almost indistinguishable in the update, so pure
`+1` learning is slow and unstable. We add a **terminal failure penalty**: when
an episode ends *early* (pole fell or cart left the track, before the 500-step
cap), the agent receives `r = −10` instead of `+1` for that last transition.

This is **reward shaping** — modifying rewards to make the learning signal
clearer. It dramatically speeds and stabilises learning here. The learning curve
in the UI still plots the *true* survival length (0–500), not the shaped reward,
so what you see is honest performance.

### 2.7 Putting it together — the training loop

```
initialise Q(s,a) = 0 for all s,a
for each episode e:
    s ← env.reset()
    while not done:
        a ← ε-greedy(s)                       # 2.3
        s', r, done ← env.step(a)             # physics, Part 1
        r̃ ← (done early) ? failPenalty : r    # 2.6
        Q(s,a) ← Q(s,a) + α·[ r̃ + γ·maxₐ' Q(s',a')·(1−done) − Q(s,a) ]   # 2.2
        s ← s'
    decay ε and α                             # 2.3, 2.4
```

### 2.8 Why it converges

Tabular Q-learning is proven to converge to `Q*` if (a) every state-action pair
is visited infinitely often (ε-greedy with `ε>0` ensures exploration) and (b)
the learning rate satisfies the Robbins–Monro conditions
`Σ α = ∞`, `Σ α² < ∞` (decaying `α` approximates this). In practice, with
discretization and finite training, we get a near-optimal policy that reliably
hits the 500-step cap.

---

## Symbols quick-reference

| Symbol | Name | Default |
|--------|------|---------|
| `α` | learning rate (decayed) | 0.2 → 0.01 |
| `γ` | discount factor | 0.99 |
| `ε` | exploration rate (decayed) | 1.0 → 0.01 |
| `λ_ε`, `λ_α` | decay rates | 0.004, 0.0025 |
| `failPenalty` | terminal failure reward | −10 |
| `τ` | physics timestep | 0.02 s |
| bins | per-dim discretization | 1,1,6,12 |
