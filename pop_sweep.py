"""
tau_e sweep for the two-population task (pop_task.py), global reward, with the
random 100 ms - 1 s reward delay. Batched: every (tau_e, replicate) run steps together with its own trial clock, weights
are snapshotted every EVAL_EVERY trials, and all snapshots are evaluated in
one batched pass afterwards (no learning, no reward delay).

"Learned" = Go on >= 90% of A trials and NoGo on >= 90% of B trials, sustained
for criterion.SUSTAIN consecutive evaluations. Traces are carried across trials,
with an inter-trial interval between them. A population decides once it leads the other by K spikes;
--readout race uses the original race to K spikes, and --readout single feeds
both populations into one output LIF whose spike is Go and whose silence is an
unrewarded NoGo (see pop_task.READOUT).

--credit opponent gives the NoGo population -M (D1/D2-like); --normalize adds
heterosynaptic normalization; --reward-silence (single readout) rewards silence
as a NoGo choice. See pop_task.py.

    python pop_sweep.py [--device cuda] [--baseline [DECAY]] [--readout {diff,race,single}] [--iti LO HI]
                        [--credit {global,opponent}] [--normalize] [--reward-silence] [--go-cost C]
    # writes logs/pop_sweep[_baseline][_race|_single][_opponent][_norm][_silence][_cost{C}][_iti{lo}-{hi}].json
    # (ITI in s in the name, only when it is not the default)
"""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from criterion import ITI_MS, SUSTAIN, add_iti_arg, first_crossing, trials_to_criterion

import pop_task as task
from rstdp import BatchedRSTDP

N_REPS = 20
N_TRIALS = 300
EVAL_EVERY = 5
EVAL_N = 100
EVAL_CHUNK = 65536        # evaluation trials simulated at once
CRITERION = (0.9, 0.9)    # min P(Go | A), min P(NoGo | B)

N_IN, N_OUT = 2 * task.N_IN, 2 * task.N_POP
TAU_ES = [20, 50, 100, 200, 500, 1000, 2000, 5000]
BETA = math.exp(-task.DT_MS / 20.0)   # tau_mem = 20 ms
THRESHOLD = 1.0
CHUNK = 200                           # steps per CUDA graph replay / per "all done?" check


def lif_(cur, mem):
    """In-place snn.Leaky (subtract reset): the reset uses the previous step's mem."""
    reset = (mem > THRESHOLD).float()
    mem.mul_(BETA).add_(cur).sub_(reset * THRESHOLD)
    return (mem > THRESHOLD).float()


def input_rates(src):
    """[N] stimulus id -> [N, N_IN] per-input spike probability."""
    group = torch.arange(N_IN, device=src.device) // task.N_IN
    return (group[None, :] == src[:, None]).float() * task.RATE_IN


def decide(counts, readout=task.READOUT):
    """[N, 2] population spike counts -> (decided [N], choice [N]).

    race: some population has K spikes; ties broken at random.
    diff: one population leads by K spikes (no ties, no random draw)."""
    if readout == "diff":
        lead = counts[:, task.GO] - counts[:, task.NOGO]
        return lead.abs() >= task.K, (lead < 0).long()
    jitter = torch.rand_like(counts) * 0.5
    return counts.max(1).values >= task.K, (counts + jitter).argmax(1)


@torch.no_grad()
def train(tau_e, delay, n_trials, eval_every, device, lr, baseline=None, iti=ITI_MS, readout=task.READOUT,
          extinction_after=None, critic=None, p_reward=None, credit="global", normalize=False,
          reward_silence=False, go_cost=None, go_cost_at="response"):
    """tau_e [R] or [R, N_OUT, N_IN], delay [R, 2] (ms). Returns weight snapshots [R, S, N_OUT, N_IN].

    Membrane and traces carry over between trials, and each trial is followed
    by a uniform iti = (lo, hi) ms inter-trial interval with no input.
    extinction_after: every choice from this trial on earns 0 (still a delivered reward).
    critic: learning rate (scalar or [R]) of a per-stimulus critic, M = r - V[stimulus]
    (do not combine with baseline). Neither option draws random numbers.
    p_reward (partial reinforcement, scalar or [R]): a correct Go on A earns +1 with this
    probability, else 0 (a delivered reward). Other outcomes are unchanged. Draws one
    extra random number per run and step, only when given.
    credit: "global" (same M for every neuron) or "opponent" (Go +M, NoGo -M).
    normalize: heterosynaptic normalization after each reward (rstdp.BatchedRSTDP).
    reward_silence ("single" readout): silence for 1 s is a NoGo choice, rewarded after the delay.
    go_cost: response effort (scalar or [R]). go_cost_at="response": every Go delivers
    M = -go_cost at the step it is made (before the delayed outcome); raw reward only.
    go_cost_at="outcome": the cost is subtracted from the Go's delayed outcome, r - go_cost,
    so a critic learns to predict it. Neither draws random numbers."""
    assert go_cost_at in ("response", "outcome")
    assert go_cost is None or baseline is None, "go_cost: no baseline"
    assert go_cost is None or go_cost_at == "outcome" or critic is None, \
        "go_cost with a critic: use go_cost_at='outcome'"
    assert credit in ("global", "opponent")
    assert not reward_silence or readout == "single", "reward_silence needs the single readout"
    assert critic is None or baseline is None, "use a critic or a baseline, not both"
    R = len(tau_e)
    W = torch.empty(R, N_OUT, N_IN, device=device).uniform_(*task.W_INIT)
    learner = BatchedRSTDP(W, tau_e.to(device), tau_pre=20.0, tau_post=20.0,
                           A_plus=1.0, A_minus=1.05, lr=lr, dt=task.DT_MS,
                           w_min=0.0, w_max=1.0,
                           use_baseline=baseline is not None, baseline_decay=baseline or 0.9,
                           critic_lr=critic, normalize=normalize,
                           out_sign=task.SIGN if credit == "opponent" else None)
    lo, hi = (delay / task.DT_MS).long().to(device).unbind(1)
    pop = task.POP.to(device)
    cross = task.CROSS.to(device)
    ar = torch.arange(R, device=device)
    if go_cost is not None:
        cost = torch.as_tensor(go_cost, dtype=W.dtype).to(device).expand(R)
    if p_reward is not None:
        p_rew = torch.as_tensor(p_reward, dtype=W.dtype).to(device).expand(R)
    S = n_trials // eval_every + 1

    snaps = W.new_zeros(R, S, N_OUT, N_IN)
    snaps[:, 0] = W
    src = torch.randint(0, 2, (R,), device=device)
    mem = W.new_zeros(R, N_OUT)
    spk = W.new_zeros(R, N_OUT)
    counts = W.new_zeros(R, 2)
    choice = torch.zeros(R, dtype=torch.long, device=device)
    t = torch.zeros(R, dtype=torch.long, device=device)
    wait = torch.zeros_like(t)
    in_delay = torch.zeros(R, dtype=torch.bool, device=device)
    trials = torch.zeros_like(t)
    active = torch.ones_like(in_delay)
    mem_out = W.new_zeros(R, 1)                                # "single" readout only
    sign = torch.where(pop == task.GO, 1.0, -1.0)[:, None]      # [N_OUT, 1]: +Go, -NoGo
    in_iti = torch.zeros(R, dtype=torch.bool, device=device)   # continuous mode only
    iti_wait = torch.zeros_like(t)
    if iti is not None:
        iti_lo, iti_hi = (int(v / task.DT_MS) for v in iti)

    def step():
        was_iti = in_iti.clone()
        stim = ~in_delay & ~in_iti
        pre = (torch.rand(R, N_IN, device=device) < input_rates(src)).float() * stim.float()[:, None]
        cur = (W @ pre[:, :, None])[:, :, 0] + task.NOISE * torch.randn(R, N_OUT, device=device) \
            - task.W_INH * spk @ cross
        spk.copy_(lif_(cur, mem))
        learner.step(pre, spk)
        counts.add_(torch.zeros(R, 2, device=device).index_add_(1, pop, spk) * stim.float()[:, None])
        t.add_(stim.long())

        wait.sub_(in_delay.long())
        if readout == "single":                                  # output LIF: spike = Go, silence = NoGo
            out = lif_(task.W_OUT * spk @ sign + task.NOISE * torch.randn(R, 1, device=device), mem_out)
            decided, pick = out[:, 0] > 0, torch.full_like(choice, task.GO)
        else:
            decided, pick = decide(counts, readout)
        silent = stim & ~decided & (t >= task.T_MAX)
        if reward_silence:                                       # silence is a NoGo choice
            decided = decided | silent
            pick = torch.where(silent, task.NOGO, pick)
        start = stim & decided
        choice.copy_(torch.where(start, pick, choice))
        if go_cost is not None and go_cost_at == "response":    # effort, paid when the Go is made
            learner.reward(-cost, start & (pick == task.GO) & active)
        sampled = lo + (torch.rand(R, device=device) * (hi - lo + 1)).long()
        wait.copy_(torch.where(start, sampled, wait))
        in_delay.logical_or_(start)
        rewarded = in_delay & (wait == 0) & active
        r = torch.where(choice == src, 1.0, -1.0)            # GO = 0 = A, NOGO = 1 = B
        if p_reward is not None:                              # partial reinforcement of Go on A
            omit = (src == 0) & (choice == src) & (torch.rand(R, device=device) >= p_rew)
            r = torch.where(omit, 0.0, r)
        if extinction_after is not None:                      # extinction: every choice earns 0
            r = torch.where(trials >= extinction_after, 0.0, r)
        if go_cost is not None and go_cost_at == "outcome":   # effort, charged with the outcome
            r = torch.where(choice == task.GO, r - cost, r)
        learner.reward(r, rewarded, src)                      # global: one scalar per run
        timeout = stim & ~decided & (t >= task.T_MAX)            # never with reward_silence

        end = (rewarded | timeout) & active
        trials.add_(end.long())
        idx = (trials // eval_every).clamp(max=S - 1)
        snap = (end & (trials % eval_every == 0))[:, None, None]
        snaps[ar, idx] = torch.where(snap, W, snaps[ar, idx])
        src.copy_(torch.where(end, torch.randint(0, 2, (R,), device=device), src))
        keep = (~end).float()[:, None]
        counts.mul_(keep)                                     # every trial races from zero
        # carry state through an inter-trial interval
        sampled_iti = iti_lo + (torch.rand(R, device=device) * (iti_hi - iti_lo + 1)).long()
        iti_wait.copy_(torch.where(end, sampled_iti, iti_wait))
        in_iti.logical_or_(end)
        t.mul_((~end).long())
        in_delay.logical_and_(~end)
        # ITI countdown for runs that were in the inter-trial interval at the start of this step
        iti_wait.sub_(was_iti.long())
        in_iti.logical_and_(~(was_iti & (iti_wait <= 0)))
        active.logical_and_(trials < n_trials)

    if torch.device(device).type == "cuda":
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(CHUNK):
                step()
        run_chunk = graph.replay
    else:
        def run_chunk():
            for _ in range(CHUNK):
                step()

    steps = 0
    while active.any():
        run_chunk()
        steps += CHUNK
    return snaps, steps


@torch.no_grad()
def evaluate(Ws, n, device, readout=task.READOUT):
    """Ws [K, N_OUT, N_IN] -> P(Go|A) [K], P(NoGo|B) [K], undecided [K], median latency [K] (ms)."""
    K = Ws.shape[0]
    snap_of = torch.arange(K).repeat_interleave(2 * n)
    src_all = torch.arange(2).repeat_interleave(n).repeat(K)
    choice_all = torch.full((K * 2 * n,), -1, dtype=torch.long)
    lat_all = torch.full((K * 2 * n,), float("nan"))
    pop, cross = task.POP.to(device), task.CROSS.to(device)
    for c0 in range(0, K * 2 * n, EVAL_CHUNK):
        sl = slice(c0, min(c0 + EVAL_CHUNK, K * 2 * n))
        W = Ws[snap_of[sl]].to(device)
        src = src_all[sl].to(device)
        E = W.shape[0]
        rates = input_rates(src)
        mem = W.new_zeros(E, N_OUT)
        spk = W.new_zeros(E, N_OUT)
        mem_out = W.new_zeros(E, 1)
        sign = torch.where(pop == task.GO, 1.0, -1.0)[:, None]
        counts = W.new_zeros(E, 2)
        choice = torch.full((E,), -1, dtype=torch.long, device=device)
        lat = torch.full((E,), float("nan"), device=device)
        for t in range(task.T_MAX):
            pre = (torch.rand(E, N_IN, device=device) < rates).float()
            cur = (W @ pre[:, :, None])[:, :, 0] + task.NOISE * torch.randn(E, N_OUT, device=device) \
                - task.W_INH * spk @ cross
            spk = lif_(cur, mem)
            counts += torch.zeros(E, 2, device=device).index_add_(1, pop, spk)
            if readout == "single":
                out = lif_(task.W_OUT * spk @ sign + task.NOISE * torch.randn(E, 1, device=device), mem_out)
                decided, pick = out[:, 0] > 0, torch.full_like(choice, task.GO)
            else:
                decided, pick = decide(counts, readout)
            new = decided & (choice < 0)
            choice = torch.where(new, pick, choice)
            lat = torch.where(new, float(t), lat)
            if t % 50 == 49 and (choice >= 0).all():
                break
        if readout == "single":
            choice = torch.where(choice < 0, task.NOGO, choice)    # silence for 1 s = NoGo
        choice_all[sl], lat_all[sl] = choice.cpu(), lat.cpu() * task.DT_MS
    choice = choice_all.view(K, 2, n)
    go_a = (choice[:, 0] == task.GO).float().mean(1)
    nogo_b = (choice[:, 1] == task.NOGO).float().mean(1)
    undecided = (choice < 0).float().mean((1, 2))
    return go_a, nogo_b, undecided, lat_all.view(K, 2 * n).nanmedian(1).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    ap.add_argument("--reps", type=int, default=N_REPS)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--baseline", type=float, nargs="?", const=0.9, default=None,
                    help="use a running reward baseline with this decay (default 0.9)")
    ap.add_argument("--readout", choices=["diff", "race", "single"], default=task.READOUT,
                    help="K-spike lead (diff, default), the original race to K spikes, "
                         "or a single output neuron (spike = Go, silence = unrewarded NoGo)")
    ap.add_argument("--credit", choices=["global", "opponent"], default="global",
                    help="same M for every neuron, or +M for Go and -M for NoGo")
    ap.add_argument("--normalize", action="store_true", help="heterosynaptic normalization after each reward")
    ap.add_argument("--go-cost", type=float, default=None,
                    help="response effort: M = -C at every Go, when it is made (suffix _cost{C})")
    ap.add_argument("--reward-silence", action="store_true",
                    help="single readout: silence is a NoGo choice, rewarded after the delay")
    add_iti_arg(ap)
    ap.add_argument("--out", default=None,
                    help="default logs/pop_sweep[_baseline][_race|_single][_opponent][_norm][_silence].json")
    args = ap.parse_args()
    iti = tuple(args.iti)
    out = Path(args.out or ("logs/pop_sweep" + ("_baseline" if args.baseline is not None else "")
                            + ("" if args.readout == "diff" else f"_{args.readout}")
                            + ("_opponent" if args.credit == "opponent" else "") + ("_norm" if args.normalize else "")
                            + ("_silence" if args.reward_silence else "")
                            + ("" if args.go_cost is None else f"_cost{args.go_cost:g}")
                            + ("" if iti == tuple(ITI_MS) else f"_iti{iti[0] / 1000:g}-{iti[1] / 1000:g}") + ".json"))
    out.parent.mkdir(exist_ok=True)
    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    torch.manual_seed(0)

    lo, hi = task.REWARD_DELAY_MS
    cfgs = [(task.TAU_E, (0, 0))] + [(tau, (lo, hi)) for tau in TAU_ES]
    runs = [(tau, d, rep) for tau, d in cfgs for rep in range(args.reps)]
    tau_e = torch.tensor([r[0] for r in runs], dtype=torch.float)
    delay = torch.tensor([r[1] for r in runs], dtype=torch.float)

    t0 = time.time()
    snaps, steps = train(tau_e, delay, args.trials, EVAL_EVERY, args.device, args.lr, args.baseline, iti,
                         args.readout, credit=args.credit, normalize=args.normalize,
                         reward_silence=args.reward_silence, go_cost=args.go_cost)
    t1 = time.time()
    R, S = snaps.shape[:2]
    snaps = snaps.cpu()
    ga, nb, und, lat = (x.view(R, S) for x in
                        evaluate(snaps.view(R * S, N_OUT, N_IN), EVAL_N, args.device, args.readout))
    t2 = time.time()
    log(f"{'raw reward' if args.baseline is None else f'reward - baseline (decay {args.baseline})'}"
        f", traces carried across trials, ITI {iti[0]:g}-{iti[1]:g} ms"
        f"{dict(diff='', race=', readout: race to K spikes', single=', readout: one output neuron')[args.readout]}"
        f"{', credit: Go +M / NoGo -M' if args.credit == 'opponent' else ''}"
        f"{', normalized' if args.normalize else ''}{', silence rewarded' if args.reward_silence else ''}"
        f"{'' if args.go_cost is None else f', Go costs {args.go_cost:g}'}: "
          f"{R} runs x {args.trials} trials on {args.device}: train {t1 - t0:.1f} s "
          f"({steps} steps), eval {t2 - t1:.1f} s ({R * S * 2 * EVAL_N} trials)")

    # mean weight per block [pop, stimulus group] after each snapshot
    blocks = snaps.view(R, S, 2, task.N_POP, 2, task.N_IN).mean((3, 5))
    results = []
    for i, (tau, d, rep) in enumerate(runs):
        curve = [(s * EVAL_EVERY, ga[i, s].item(), nb[i, s].item(), und[i, s].item(),
                  lat[i, s].item()) for s in range(S)]
        ok = lambda pt: pt[1] >= CRITERION[0] and pt[2] >= CRITERION[1]
        results.append(dict(tau_e=tau, delay=d, rep=rep, curve=curve,
                            trials_to_criterion=trials_to_criterion(curve, ok),
                            first_crossing=first_crossing(curve, ok),
                            w_block=blocks[i, -1].tolist(), w_block_curve=blocks[i].tolist()))
    with open(out, "w") as f:
        json.dump(dict(criterion=CRITERION, n_trials=args.trials, eval_every=EVAL_EVERY,
                       eval_n=EVAL_N, lr=args.lr, credit=args.credit, normalize=args.normalize,
                       reward_silence=args.reward_silence, go_cost=args.go_cost, w_init=task.W_INIT,
                       baseline=args.baseline, continuous=list(iti), sustain=SUSTAIN,
                       readout=args.readout, results=results), f)

    for tau, d in cfgs:
        rows = [r for r in results if r["tau_e"] == tau and r["delay"] == d]
        ttc = sorted(r["trials_to_criterion"] or float("inf") for r in rows)
        first = sorted(r["first_crossing"] or float("inf") for r in rows)
        w = torch.tensor([r["w_block"] for r in rows]).mean(0)
        m = lambda k: sum(r["curve"][-1][k] for r in rows) / len(rows)
        label = "no delay" if d == (0, 0) else "delay"
        log(f"{label:>8} tau_e {tau:6g} ms  learned {sum(x < 1e9 for x in ttc):2d}/{len(rows)}  "
              f"median trials {ttc[len(ttc) // 2]:>5} (first crossing {first[len(first) // 2]:>5})  final A->Go {m(1):4.0%}  "
              f"B->NoGo {m(2):4.0%}  undecided {m(3):3.0%}   "
              f"w Go[A {w[0, 0]:.2f} B {w[0, 1]:.2f}] NoGo[A {w[1, 0]:.2f} B {w[1, 1]:.2f}]")
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {out} and {out.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
