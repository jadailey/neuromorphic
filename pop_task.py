"""
A/B task with two competing output populations (uses RSTDP from rstdp.py).

Each stimulus drives its own group of N_IN Poisson inputs. Two populations of
N_POP LIF neurons, Go and NoGo, both receive all inputs through plastic R-STDP
synapses and inhibit each other: every spike in one population sends -W_INH
into each neuron of the other on the next step.

Aggregated output (READOUT):
  "diff": the first population to lead the other by K spikes (within 1 s)
          decides (a drift-diffusion-style readout of the spike-count
          difference). The default.
  "race": the first population to emit K spikes in total decides (the
          original readout; learns more slowly and less stably)
  "single": both populations drive one output LIF neuron through fixed
          weights, +W_OUT per Go spike and -W_OUT per NoGo spike. An output
          spike within 1 s is Go; silence for the whole second is NoGo, which
          is never rewarded
Once a population decides, the stimulus ends. After a random reward delay:
  - Go on A, NoGo on B  -> +1
  - Go on B, NoGo on A  -> -1
  - no decision in 1 s  -> no reward
With the "single" readout only Go is ever rewarded (+1 on A, -1 on B).

Credit assignment (CREDIT):
  "winner": only the deciding population's synapses get the reward
  "global": every output neuron gets the same scalar reward
  "opponent": Go neurons get +M, NoGo neurons -M (D1/D2-like). With the
          "single" readout Go excites and NoGo inhibits the output, so a reward
          strengthens whatever drove the action and weakens what opposed it.
make_net(normalize=True) adds heterosynaptic normalization (rstdp.RSTDP).
run_trial(reward_silence=True), "single" readout only: silence for 1 s is a
NoGo choice that is rewarded like any other (+1 on B, -1 on A, after the delay).
"""
import math
import torch
import torch.nn as nn
import snntorch as snn
from rstdp import RSTDP

DT_MS = 1.0
T_MAX = 1000          # response window: 1 s at 1 ms steps
NOISE = 0.05          # std of Gaussian current added to every LIF each step
TAU_E = 200.0         # default eligibility time constant (ms)
REWARD_DELAY_MS = (100, 1000)   # outcome arrives uniformly within this window after the choice
A, B = 0, 1           # stimuli

N_IN = 10             # inputs per stimulus group (inputs 0-9 = A, 10-19 = B)
RATE_IN = 0.02        # spike prob per step for each input of the active group (20 Hz)
N_POP = 8             # neurons per output population
GO, NOGO = 0, 1
W_INIT = (0.1, 0.3)   # uniform; breaks the symmetry between neurons
W_INH = 0.5           # cross-population inhibition per spike
K = 3                 # population spikes (race) or spike lead (diff) needed to decide
CREDIT = "global"
READOUT = "diff"
W_OUT = 0.4           # "single" readout: ~3 net Go spikes within a few ms fire the output

POP = torch.arange(2 * N_POP) // N_POP                      # population of each output neuron
SIGN = torch.where(POP == GO, 1.0, -1.0)                     # +Go, -NoGo (output coupling, "opponent" credit)
CROSS = (POP[:, None] != POP[None, :]).float()               # [out, out] 1 where pops differ


def make_net(tau_e=TAU_E, seed=None, lr=0.03, baseline=None, normalize=False, critic=None, credit=None):
    """baseline: None for raw reward, or the decay of a running reward baseline (RSTDP use_baseline).
    normalize: keep each output neuron's total incoming weight at its initial value.
    critic: per-stimulus critic rate (M = r - V[stimulus]).
    credit="opponent" puts the Go +M / NoGo -M sign inside the learner (after the critic);
    run_trial(credit="opponent") then passes the plain reward. Needed with a critic."""
    if seed is not None:
        torch.manual_seed(seed)
    fc = nn.Linear(2 * N_IN, 2 * N_POP, bias=False)
    nn.init.uniform_(fc.weight, *W_INIT)
    lif = snn.Leaky(beta=math.exp(-DT_MS / 20.0), threshold=1.0)   # tau_mem = 20 ms
    learner = RSTDP(fc, tau_pre=20.0, tau_post=20.0, tau_e=tau_e, A_plus=1.0, A_minus=1.05,
                    lr=lr, dt=DT_MS, w_min=0.0, w_max=1.0,
                    use_baseline=baseline is not None, baseline_decay=baseline or 0.9, normalize=normalize,
                    critic_lr=critic, out_sign=SIGN if credit == "opponent" else None)
    return fc, lif, learner


def correct_choice(src):
    return GO if src == A else NOGO


def run_trial(net, src, learn=True, delay=REWARD_DELAY_MS, credit=CREDIT, carry=None,
              readout=READOUT, p_reward=1.0, reward_silence=False, go_cost=0.0,
              go_cost_at="response"):
    """Return (choice, decision time in ms), or (None, None) if neither population reached K.
    With readout="single", silence is a NoGo choice: (NOGO, None).

    Training trials need carry: pass the same dict on every trial, with
    carry["iti"] = (lo, hi) ms. Traces and membrane state carry over between
    trials (the state lives in carry), and after each trial the network runs for
    a uniform lo-hi ms inter-trial interval with no input.
    Evaluation trials (learn=False, no carry) start from a fresh state and never
    touch the learner, so they leave any carried eligibility untouched.
    p_reward < 1 (partial reinforcement): a correct Go on A earns +1 with this
    probability, else 0.
    go_cost > 0 (response effort): every Go delivers M = -go_cost when it is made,
    before the delayed outcome; with go_cost_at="outcome" the cost is subtracted from
    the Go's outcome instead (r - go_cost), so a critic can predict it.
    """
    if learn and carry is None:
        raise ValueError("training trials carry state across trials: pass carry={'iti': (lo, hi)}")
    fc, lif, learner = net
    rate = torch.zeros(1, 2 * N_IN)
    rate[0, src * N_IN:(src + 1) * N_IN] = RATE_IN
    mem = carry["mem"] if carry is not None and "mem" in carry else torch.zeros(1, 2 * N_POP)
    spk = carry["spk"] if carry is not None and "spk" in carry else torch.zeros(1, 2 * N_POP)
    mem_out = carry["mem_out"] if carry is not None and "mem_out" in carry else torch.zeros(1)
    out_spk = torch.zeros(1)

    def step(pre):
        nonlocal mem, spk, mem_out, out_spk
        with torch.no_grad():
            cur = fc(pre) + NOISE * torch.randn_like(mem) - W_INH * spk @ CROSS
            spk, mem = lif(cur, mem)
            if readout == "single":                  # output neuron sees this step's population spikes
                net_go = spk[0, POP == GO].sum() - spk[0, POP == NOGO].sum()
                out_spk, mem_out = lif(W_OUT * net_go + NOISE * torch.randn(1), mem_out)
        if learn:
            learner.step(pre, spk)
        return spk

    counts = torch.zeros(2)
    result = (NOGO, None) if readout == "single" else (None, None)   # nothing within 1 s
    for t in range(T_MAX):
        pre = (torch.rand(1, 2 * N_IN) < rate).float()
        counts += torch.zeros(2).index_add_(0, POP, step(pre)[0])
        if readout == "single":
            decided = bool(out_spk[0] > 0)
        elif readout == "diff":
            decided = abs(counts[GO] - counts[NOGO]) >= K
        else:
            decided = counts.max() >= K
        if decided:
            if readout == "single":
                choice = GO
            elif readout == "diff":
                choice = int(counts.argmax())                       # the leader; no ties possible
            else:
                top = (counts == counts.max()).nonzero().flatten()
                choice = int(top[torch.randint(len(top), ())])      # ties broken at random
            if learn:
                sign = SIGN if credit == "opponent" and learner.out_sign is None else 1.0
                if go_cost and choice == GO and go_cost_at == "response":   # paid when the Go is made
                    learner.reward(-go_cost * sign * torch.ones(2 * N_POP))
                lo, hi = delay
                wait = int(torch.randint(int(lo / DT_MS), int(hi / DT_MS) + 1, ()))
                for _ in range(wait):
                    step(torch.zeros(1, 2 * N_IN))
                r = 1.0 if choice == correct_choice(src) else -1.0
                if src == A and r > 0 and p_reward < 1.0 and float(torch.rand(())) >= p_reward:
                    r = 0.0
                if go_cost and choice == GO and go_cost_at == "outcome":     # charged with the outcome
                    r -= go_cost
                learner.reward(r * (POP == choice).float() if credit == "winner"
                               else r * sign * torch.ones(2 * N_POP), stim=src)
            result = choice, t * DT_MS
            break
    else:
        if learn and reward_silence and readout == "single":   # silence is a rewarded NoGo
            lo, hi = delay
            for _ in range(int(torch.randint(int(lo / DT_MS), int(hi / DT_MS) + 1, ()))):
                step(torch.zeros(1, 2 * N_IN))
            r = 1.0 if src == B else -1.0
            sign = SIGN if credit == "opponent" and learner.out_sign is None else 1.0
            learner.reward(r * sign * torch.ones(2 * N_POP), stim=src)
    if carry is not None:                        # inter-trial interval, state carried over
        lo, hi = carry["iti"]
        for _ in range(int(torch.randint(int(lo / DT_MS), int(hi / DT_MS) + 1, ()))):
            step(torch.zeros(1, 2 * N_IN))
        carry["mem"], carry["spk"] = mem, spk
        if readout == "single":
            carry["mem_out"] = mem_out
    return result


def evaluate(net, n=100, readout=READOUT):
    """Fraction of A trials choosing Go, of B trials choosing NoGo, undecided, median latency."""
    res = {s: [run_trial(net, s, learn=False, readout=readout) for _ in range(n)] for s in (A, B)}
    go_on_a = sum(c == GO for c, _ in res[A]) / n
    nogo_on_b = sum(c == NOGO for c, _ in res[B]) / n
    undecided = sum(c is None for s in res for c, _ in res[s]) / (2 * n)
    lats = sorted(t for s in res for c, t in res[s] if t is not None)
    return go_on_a, nogo_on_b, undecided, lats[len(lats) // 2] if lats else float("nan")


def block_weights(fc):
    """Mean weight [pop, stimulus group]: rows Go/NoGo, columns A/B."""
    return fc.weight.view(2, N_POP, 2, N_IN).mean((1, 3))


def report(net, label, readout=READOUT):
    ga, nb, und, lat = evaluate(net, readout=readout)
    w = block_weights(net[0])
    print(f"{label:>10}  A->Go {ga:4.0%}  B->NoGo {nb:4.0%}  undecided {und:4.0%}  "
          f"latency {lat:4.0f} ms   w Go[A {w[0, 0]:.2f} B {w[0, 1]:.2f}]  "
          f"NoGo[A {w[1, 0]:.2f} B {w[1, 1]:.2f}]")


if __name__ == "__main__":
    import sys
    from criterion import ITI_MS
    args = [a for a in sys.argv[1:] if a not in ("--race", "--single")]
    credit = args[0] if args else CREDIT
    carry = {"iti": ITI_MS}
    readout = "race" if "--race" in sys.argv else "single" if "--single" in sys.argv else READOUT
    net = make_net(seed=0)
    print(f"credit = {credit}, readout = {readout}, traces carried across trials, ITI {ITI_MS} ms")
    report(net, "before", readout)
    for trial in range(1, 301):
        run_trial(net, A if torch.rand(()) < 0.5 else B, credit=credit, carry=carry, readout=readout)
        if trial % 50 == 0:
            report(net, f"trial {trial}", readout)
