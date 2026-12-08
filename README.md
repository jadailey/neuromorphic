# R-STDP with delayed reward

Reward-modulated STDP (R-STDP) on snnTorch LIF neurons, applied to a go/no-go
task where the reward arrives 100 ms – 1 s after the network acts. The
eligibility trace has to bridge that gap. The longer-term goal is to find the
conditions under which such abstracted networks show operant-conditioning-like
learning on human timescales.

No backprop is used anywhere. Every weight change comes from local spike
timing multiplied by a reward signal.

**Results were reset on 2026-12-07.** All earlier logs, figures and result
sections (single output neuron, lead and race population readouts, delay × τₑ,
extinction) are in `archive/2026-12-07/`, with the README and CLAUDE.md of that
date. The results below, and the report in `report/`, use only the model below.

Two defaults apply to every run:

- **Traces are carried across trials.** Membrane potentials and all traces
  carry over from one trial to the next, and every trial is followed by an
  inter-trial interval (ITI) of U(100, 1000) ms with no input. A reward can
  therefore also land on eligibility left over from earlier trials. Nothing
  is ever cleared between trials. `--iti LO HI` changes the interval.
- **"Learned" means the criterion was sustained.** A run reaches criterion at
  the first evaluation from which it holds the criterion for 5 consecutive
  evaluations (25 trials). The first evaluation that meets it at all is also
  logged, as `first_crossing`. Both definitions are in `criterion.py`.

## The model (`pop_task.py`, `--readout single`)

- **Inputs.** Each stimulus, A or B, drives its own group of 10 Poisson inputs
  at 20 Hz each, for up to 1 s.
- **Two populations of 8 LIF neurons** (τ_mem 20 ms, threshold 1, membrane
  noise σ 0.05). Every input connects to every population neuron through
  plastic R-STDP synapses (320 in all), initialised uniformly in [0.1, 0.3]
  and clipped to [0, 1].
  - **Go** excites the output (+0.4 per spike, fixed).
  - **NoGo** inhibits the output (−0.4 per spike, fixed).
  - The populations also inhibit each other (−0.5 per spike, next step,
    fixed), like lateral inhibition between striatal neurons. So neither
    population is simply excitatory or inhibitory: the names say what each
    does to the output, as for the direct and indirect pathways of the basal
    ganglia.
- **One output LIF neuron decides.** A spike within 1 s is Go and ends the
  stimulus. Silence for the whole second is NoGo.
- **Reward,** after a random U(100, 1000) ms delay: +1 for Go on A, −1 for Go
  on B. Silence earns nothing.
- **Conditions** (only the main model is used in the report; the controls are
  implemented and validated but not part of the experiments):

  | condition | flags | M at the synapses |
  |---|---|---|
  | **opposite sign** (main model) | `--credit opponent` | Go +M, NoGo −M |
  | global scalar (control) | none | M everywhere |
  | global + normalization (control) | `--normalize` | M everywhere, incoming totals held |
  | global + rewarded silence (control) | `--reward-silence` | M everywhere; silence earns +1 on B, −1 on A |

- Learning rate 0.03. τₑ is swept.
- **Options not used in the report.** The global-scalar controls above, the
  `diff` and `race` population readouts (`--readout`), and the reward baseline
  (`--baseline`) are still in the code and default to the old behaviour, so the
  archived logs stay reproducible. The report uses only `--readout single
  --credit opponent`.

```bash
python pop_task.py global --single                               # one 300-trial reference run
python pop_sweep.py --device cuda --readout single --credit opponent   # -> logs/pop_sweep_single_opponent.json
```

## Results: opposite-sign model, τₑ sweep (`logs/pop_sweep_single_opponent`)

`python pop_sweep.py --device cuda --readout single --credit opponent`. Raw
reward, 300 trials, 20 runs per τₑ, delay U(100, 1000) ms, ITI U(100, 1000) ms.
Criterion: Go on ≥ 90% of A trials and silent on ≥ 90% of B trials, held for 25 trials.

| τₑ (ms) | 20 | 50 | 100 | 200 | 500 | 1000 | 2000 | 5000 | no delay (200) |
|---|---|---|---|---|---|---|---|---|---|
| runs learned (of 20) | 0 | 0 | 0 | 11 | 13 | 12 | 4 | 0 | 19 |
| final P(Go given A) | 83% | 95% | 100% | 100% | 100% | 100% | 85% | 80% | 100% |
| final P(silent given B) | 22% | 26% | 76% | 90% | 83% | 69% | 61% | 43% | 94% |
| B → NoGo, final mean | 0.20 | 0.20 | 0.20 | 0.21 | 0.13 | 0.08 | 0.09 | 0.10 | 0.14 |

- **Go on A is learned; withholding on B is not held.** Most runs end with 10–30%
  false alarms on B, worse at long τₑ. "Learned" and failed runs have the same
  mean weights; "learned" runs happened to hold ≥ 90% on B for 25 trials.
- **The false alarms come from one or two Go neurons with strong B input**
  (summed B weight 1.4–3.2 vs about 0.6), with B → NoGo worn down to 0.04–0.08.
  Uniform weights at the block means give 98% correct on B. Across runs, B
  performance correlates with the strongest Go neuron's B input (r = −0.61 at
  τₑ 1 s, −0.78 at 5 s; 20 rerun runs each).
- **Mechanism: carried eligibility after unrewarded silence.** A silent B trial
  leaves B → Go and B → NoGo eligibility that no reward uses. The next rewarded
  A trial credits it with the opposite sign: B → Go up, B → NoGo down. Only a
  false alarm (−1) pushes back, so B settles at a nonzero false-alarm rate that
  grows with τₑ. With global reward the same carry-over also raised B → NoGo,
  which is why long τₑ did not hurt there.
- **Longer gaps between trials fix it**; see the next section.

## Results: inter-trial interval × τₑ (`logs/pop_sweep_single_opponent[_iti*]`)

`python pop_sweep.py --device cuda --readout single --credit opponent --iti LO HI`
for ITI U(1, 2), U(2, 4) and U(4, 8) s (the 0.1–1 s row is the sweep above);
`python report_figs.py` → `figures/report/fig3_iti.png`. Runs learned of 20 (median
trials to criterion), then the final false-alarm rate on B. τₑ 20 and 50 ms
learn nothing at any ITI (false alarms 70–78%).

| ITI | τₑ 100 ms | 200 ms | 500 ms | 1 s | 2 s | 5 s |
|---|---|---|---|---|---|---|
| 0.1–1 s | 0 | 11 (260) | 13 (260) | 12 (255) | 4 | 0 |
| | 24% | 10% | 17% | 31% | 39% | 57% |
| 1–2 s | 0 | 17 (220) | 20 (90) | 19 (160) | 14 (195) | 2 |
| | 27% | 6% | 6% | 8% | 19% | 45% |
| 2–4 s | 0 | 15 (235) | 20 (50) | 20 (25) | 18 (175) | 9 |
| | 27% | 6% | 2% | 9% | 9% | 28% |
| 4–8 s | 0 | 16 (215) | 20 (45) | 20 (25) | 20 (30) | 18 (150) |
| | 26% | 5% | 1% | 1% | 6% | 13% |

- **τₑ has a window: long enough to span the reward delay, short enough to
  fade before the next trial's reward.** The lower edge is set by the delay
  (τₑ ≤ 100 ms fails at every ITI; 200 ms is slow, about 220 trials). The upper
  edge moves with the ITI: at 0.1–1 s nothing is reliable; at 4–8 s everything
  from 500 ms to 2 s learns 20/20, and 5 s gets 18/20.
- **Fastest: τₑ 1 s with ITI ≥ 2 s, median 25 trials**, close to no delay
  (20–30 trials at τₑ 200 ms without a delay, 19–20/20).
- **False alarms fall to 1–2%** in the best cells (τₑ 0.5–1 s, ITI 4–8 s),
  from 10–30% at the default ITI.
- **Only false alarms limit learning.** Go on A is 100% from τₑ 100 ms up at
  every ITI ≥ 1 s.
- The window at τₑ ≈ 0.5–1 s and ITI of several seconds matches measured
  dopamine plasticity windows (about 0.3–2 s) and typical behavioural trial
  spacing.

## Results: reward delay × τₑ (`logs/delay_sweep_pop_single_opponent_iti4-8`)

`python delay_sweep.py --readout single --credit opponent --iti 4000 8000 --device cuda`
(~23 min); `python report_figs.py` → `figures/report/fig2_delay_tau.png`. Mean delay D, each
trial U(D/2, 3D/2); ITI U(4, 8) s; 20 runs per cell; LU = per-synapse
log-uniform τₑ. Runs learned of 20, and (in brackets) the median trials to
criterion where at least half learned.

| delay | 100 ms | 200 ms | 500 ms | 1 s | 2 s | 5 s | 10 s | 20 s | LU 0.05–5 s | LU 0.02–20 s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 s | 16 (240) | 20 (85) | 20 (35) | **20 (15)** | 20 (25) | 17 (140) | 7 | 0 | 20 (50) | 20 (65) |
| 0.5 s | 0 | 13 (260) | 20 (50) | **20 (30)** | 20 (35) | 14 (150) | 8 | 3 | 20 (60) | 19 (85) |
| 1 s | 0 | 0 | 20 (90) | **20 (45)** | 20 (50) | 18 (140) | 11 (240) | 1 | 20 (110) | 14 (200) |
| 2 s | 0 | 0 | 2 | 20 (80) | **20 (60)** | 17 (170) | 8 | 2 | 14 (195) | 12 (240) |
| 5 s | 0 | 0 | 0 | 0 | **17 (170)** | 12 (250) | 10 | 1 | 1 | 2 |

τₑ 20 and 50 ms learn nothing at any delay.

- **The working band moves with the delay at its lower edge.** τₑ must be at
  least about half the mean delay (500 ms at 1 s, 1 s at 2 s, 2 s at 5 s).
  The fastest τₑ is 1–2× the delay at 0.5–2 s, 1 s (5×) at 0.2 s, and 2 s
  (0.4×) at 5 s, where only 2 s and 5 s learn: the ITI caps it from above.
- **The upper edge is set by the ITI, not the delay.** τₑ 10 s learns at most
  11/20 and 20 s at most 3/20 at any delay, with 23–68% false alarms: with
  4–8 s gaps, their eligibility reaches the next trial's reward.
- **Only uniform τₑ = 2 s learns at every delay** (worst case 17/20 at 5 s);
  5 s manages 12/20 and 1 s fails at 5 s (0/20).
- **Longer delays are slower even at the best τₑ:** 15 trials at 0.2 s, 170 at
  5 s.
- **Per-synapse log-uniform τₑ is not protective.** It learns 20/20 up to 1 s
  (0.05–5 s), slower than the best uniform τₑ, and collapses at 5 s (1/20 and
  2/20): it pays for both the short synapses that cannot span the delay and the
  long ones that carry over to the next trial.
- Delay and reward spacing are confounded here: a 5 s delay with a 4–8 s ITI
  puts rewards about 10–13 s apart.

## Results: extinction and partial reinforcement (`logs/pop_extinction_single_opponent_iti2-4`)

`python pop_extinction.py --device cuda` (~15 min). τₑ 1 s, lr 0.03, ITI U(2, 4) s,
20 runs per condition: 300 training trials (a correct Go on A rewarded with
probability 1 or 0.5), then 600 trials with every reward 0. Extinguished = P(Go|A)
below 0.5 for 5 consecutive evaluations.

| Condition | Learned | P(Go\|A) end | False alarms end | Extinguished | A→Go at 300 → 900 | Latency on A at 300 → 900 |
|---|---|---|---|---|---|---|
| raw, 100% | 20/20 | 100% | 7% | 0/20 | 0.58 → 0.58 | 8 → 8 ms |
| raw, 50% | 20/20 | 100% | 3% | 0/20 | 0.42 → 0.42 | 12 → 12 ms |
| critic 0.01, 100% | 20/20 | 93% | 0% | 2/20 | 0.43 → 0.22 | 11 → 46 ms |
| critic 0.01, 50% | 20/20 | 86% | 0% | 2/20 | 0.33 → 0.21 | 16 → 90 ms |

- **Raw reward cannot extinguish.** Reward 0 changes no weight, so the trained
  weights stay exactly where they were.
- **The critic returns A→Go to its starting value (0.20) but no lower.** Once the
  expected reward V reaches 0, M = −V is 0 too and learning stops. The untrained
  network already responds to A: P(Go|A) before training is 0.87 (critic, 100%;
  range 0.59–1.0 per run). So the response slows (latency up 4–6×) but mostly persists.
  Extinction in this model means going back to the naive state, and the naive
  state responds.
- **Partial reinforcement:** after 50% training the critic run ends lower (86% vs
  93%) with lower A→Go, the opposite of the partial-reinforcement extinction
  effect. With 2/20 extinguished in both, this is not a strong result either way.

### With a response cost (`logs/pop_extinction_single_opponent_iti2-4_cost`)

`python pop_extinction.py --device cuda --go-costs 0 0.1 0.2 0.3` (~16 min). Same
design; every Go's outcome is r − c, in training and in extinction, for both the raw and
the critic runs (`go_cost_at="outcome"`). Extinguished out of 20 (median trials into
extinction, both stimuli counted):

| Cost c | raw 100% | raw 50% | critic 100% | critic 50% |
|---|---|---|---|---|
| 0 | 0 | 0 | 2 | 2 |
| 0.1 | 0 | 0 | 12 (525) | 17 (415) |
| 0.2 | 0 | 16 (505) | 20 (345) | 20 (220) |
| 0.3 | 0 | 20 (230) | 20 (240) | 20 (120) |

- **Acquisition is unaffected:** every condition learned 20/20 (19/20 at critic, 50%,
  c 0.3), median 20–50 trials.
- **The response stops once A→Go falls to about 0.18–0.19 and A→NoGo rises above
  about 0.22**, just past the untrained 0.20. Extinction needs a push below the naive
  weights, and only the cost provides it.
- **Raw reward + cost** lowers A→Go linearly, at a rate set by c, until the response
  stops. After 100% training the weights start higher and 600 trials are not enough:
  A→Go 0.48 → 0.25 at c 0.3, still falling (0.54 → 0.48 at c 0.1).
- **Critic + cost** is faster. At the start of extinction V ≈ 1 − c, so the first
  errors are about −1 rather than −c. The total push past the starting weights is
  about c/α (the critic's V ends at −c), so c 0.1 extinguishes only 12–17/20, and
  c ≥ 0.2 extinguishes every run.
- **Partial reinforcement speeds extinction in every condition.** This is the
  opposite of the partial-reinforcement extinction effect in animals: training at
  50% leaves lower weights, and that outweighs the smaller prediction error.
- **False alarms:** at the end of training, with c 0.3, 3.8% vs 5.7% (raw, 100%) and
  0.9% vs 3.5% (raw, 50%). The cost lowers false alarms but does not remove them in
  300 trials.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions this was run with: Python 3.12, torch 2.14
(CUDA 13 build), snntorch 1.0, matplotlib 3.11.
A GPU is optional. The sweeps accept `--device cuda` and run about 3× faster
per step there (measured on an RTX 3060).

## Files

Scripts live at the top level. Runs write JSON (one record per run, with
learning curves) and a `.txt` summary to `logs/`, and figures to `figures/`.
File-name suffixes mark the variant, in this order: `_baseline`; the readout
(`_race`, `_single`); `_opponent`, `_norm`, `_silence`; then `_t1000` for
1000-trial runs.

| File | What it is |
|---|---|
| `rstdp.py` | The learning rule. `RSTDP` attaches to an `nn.Linear` (single run); `BatchedRSTDP` keeps separate weights, traces, τₑ, baseline and critic for each of R runs. Options: per-synapse τₑ, critic, opposite-sign populations, normalization. |
| `criterion.py` | When a run counts as learned (sustained criterion), and the default ITI. |
| `pop_task.py` | The population model. Reference implementation, one network at a time. |
| `pop_sweep.py` | Batched GPU τₑ sweep of the population model. |
| `delay_sweep.py` | Reward delay × τₑ, uniform and per-synapse log-uniform (`--readout single --credit opponent` for the current model) |
| `pop_extinction.py` | Acquisition at 100% or 50% reinforcement, then extinction; raw reward vs critic, current model |
| `report_figs.py` | IEEE-sized report figures → `figures/report/`: 1 model and eligibility trace, 2 delay × τₑ, 3 ITI × τₑ, 4 extinction with a response cost. Each panel also as its own file (`_a`, `_b`, …). |
| `style.py` | Shared figure colours and matplotlib settings. |
| `demo/pop_demo.html` | Interactive browser demo of the current model (see below). |

Scripts for the earlier experiments (`ab_task.py`, `sweep_tau_e.py`, `hetero_sweep.py`,
`extinction.py`, `pop_compare.py`, their plot scripts, and the superseded
`plot_iti.py` and `plot_delay.py`) are in `archive/2026-12-07/scripts/`; their figures
are in `archive/2026-12-07/figures_superseded/`.

## The learning rule

Per 1 ms step, for each synapse (pre → post):

```
x_pre  ← x_pre  · e^(−dt/τ_pre)  + s_pre                    pre-synaptic trace
y_post ← y_post · e^(−dt/τ_post) + s_post                   post-synaptic trace
e      ← e · e^(−dt/τₑ) + A₊ · s_post · x_pre − A₋ · y_post · s_pre    eligibility
ΔW     = lr · M · e                                          only when a reward r arrives
```

The modulator M is either the **raw reward**, M = r, which is the default, or
**reward minus a baseline**, M = r − r̄, where r̄ ← 0.9 · r̄ + 0.1 · r is a
running average updated only on trials that deliver a reward. Pass
`--baseline [decay]` to the sweep scripts, or `baseline=0.9` to
`make_net`. A per-stimulus critic (M = r − V[stimulus], `critic_lr`) is also
available; see `rstdp.py`.

Two options change how M reaches the two populations (`rstdp.py`):

- **Opposite sign** (`out_sign`, `--credit opponent`): Go neurons' synapses get
  +M and NoGo neurons' synapses −M. This is the D1/D2 split in the striatum:
  dopamine potentiates active inputs onto direct-pathway neurons and depresses
  them onto indirect-pathway neurons.
- **Normalization** (`normalize`, `--normalize`): after each reward, each
  output neuron's incoming weights are rescaled to their initial total, then
  clipped (heterosynaptic normalization).

τ_pre = τ_post = 20 ms, A₊ = 1, A₋ = 1.05. Weights are clipped to
[w_min, w_max] after each reward. Traces always carry across trials. In the
reference implementations, pass the same
`carry={"iti": (100, 1000)}` dict to every `run_trial` call. Evaluation trials
(`learn=False`) never touch the learner, so carried eligibility survives them.

## Interactive demo

`demo/pop_demo.html` runs the current model (single output neuron, opposite-sign
credit, τₑ = 1 s by default, lr 0.03) in the browser in real time. You light up A
or B; an output spike within 1 s is a response, silence is NoGo. You press
Reward +1 or Punish −1 after a response whenever you like, so your reaction time
is the reward delay. The Expectation switch turns on the per-stimulus critic
(α = 0.01); a response with no feedback within 1 s then counts as 0.
`#selftest` trains 48 runs with an automatic teacher and compares the weights
with `pop_sweep.py` (raw reward: all four pathways within 0.8 SE); `#uitest`
runs 25 scripted trials to check the panels.

## How the batched sweeps work

The reference implementation (`pop_task.py`) steps one network at
a time and are the place to read the model. The sweeps simulate all runs at once:

- **One tensor op per step.** Every (τₑ, seed) run is a row in the batch, with
  its own trial clock (stimulus → reward delay → ITI → next trial), so runs
  finish trials at different steps. `BatchedRSTDP` holds per-run weights,
  traces, τₑ and reward baseline.
- **Inline LIF.** The `snn.Leaky` call cost about 83 µs per step in wrapper
  overhead, so the sweeps use the same subtract-reset update written as three
  in-place ops (`lif_` in `pop_sweep.py`). With the same seed it reproduced
  the `snn.Leaky` version's sweep summary exactly.
- **CUDA graphs.** On the GPU, 200 steps are captured as one graph, which took
  the per-step time from 1.1 ms to about 120 µs. All state is updated in place
  for this reason.
- **Deferred evaluation.** Weights are saved every 5 trials during training, and
  all saved copies are evaluated afterwards in one batch (2.2 M trials in
  about 2–12 s).
- **Checked against the reference.** After 100 trials (single output, τₑ 1 s),
  the mean block weights of 96 batched runs match 24 runs of `pop_task.py`
  within noise for each new option: opposite sign (all within 1.2 SE), rewarded
  silence (within 1.3 SE) and normalization (within 0.8 SE; a first check gave
  ±2.1 SE, gone with fresh seeds).
- **Deterministic.** With the default seed, rerunning a sweep reproduces its
  JSON exactly. With the new options off, the engine reproduces the archived
  `pop_sweep` and `pop_sweep_single` logs exactly.

## Caveats

- **τₑ of several seconds is a modelling assumption.** Measured windows for
  dopamine-modulated plasticity are around a second (e.g. Yagishita et al. 2014).
- **One setting each.** Learning rate, inhibition strength, output coupling
  (0.4), input rates and the baseline decay (0.9) were set by hand and not
  swept. The membrane time constant stays at 20 ms: the proposal's τ_m control
  (can a long τ_m stand in for reward-modulated eligibility?) was descoped.
- **No partial-reinforcement extinction effect.** Animals trained with intermittent
  reward extinguish more slowly; this model extinguishes faster after 50% training in
  every condition where either arm extinguished (critic, c 0.3: median 120 vs 240 trials).
  With raw reward, 50% training simply leaves less weight to remove, and the cost removes
  it at a rate independent of training. With the critic, the error at the start of
  extinction is smaller after 50% training, but the weight to remove is smaller in the same
  proportion (summed RW error: V₀/α in training, (V₀ + c)/α in extinction). This is
  inherited from Rescorla–Wagner learning. Accounts that produce the effect need a
  memory of the previous outcome as an input (Capaldi), conditioned frustration (Amsel),
  or a learning rate that falls when outcomes vary; the inputs here code only the
  stimulus and α is fixed. Left as is by choice.
- **Trials to criterion is noisy.** Evaluations use 100 trials per stimulus
  every 5 trials. Compare medians, not individual runs.
