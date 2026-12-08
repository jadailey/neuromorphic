"""
Acquisition, then extinction, in the current model (pop_task.py: Go and NoGo populations
that excite and inhibit one output neuron, opposite-sign credit), with the batched engine of
pop_sweep.py. tau_e 1 s, lr 0.03, delay U(100, 1000) ms, ITI U(2, 4) s, traces carried.

Each run trains for N_TRAIN trials (Go on A -> +1, Go on B -> -1, silence -> nothing), then
every Go earns 0 (a delivered reward) for N_EXT trials. Conditions, all in one batch:
  modulator: raw reward (M = r) or a per-stimulus critic (M = r - V[stimulus], alpha 0.01).
             Raw runs use a critic with alpha 0, whose V stays 0, so M = r exactly.
  reinforcement in training: 100%, or 50% (a correct Go on A earns +1 with p = 0.5, else 0).
Under opposite-sign credit, the critic's negative error in extinction weakens A -> Go and
strengthens A -> NoGo. Extinguished = P(Go | A) < EXT_LEVEL, held for 25 trials.
  --go-costs C [C ...]: also cross with a response-effort cost, subtracted from every Go's
             outcome (r - c, go_cost_at="outcome"), in training and extinction alike. The
             critic then learns to predict the cost. Output gets the suffix _cost.

(The archived pop_extinction logs came from the earlier lead-readout version of this script.)

    python pop_extinction.py --device cuda [--reps 20] [--go-costs 0 0.1 0.2 0.3]
    # -> logs/pop_extinction_single_opponent_iti2-4.{json,txt}
"""
import argparse
import json
import time
from pathlib import Path

import torch

from criterion import SUSTAIN, add_iti_arg, trials_to_criterion
import pop_task as task
import pop_sweep as eng

TAU_E = 1000.0
LR = 0.03
CRITIC_LR = 0.01
P_REWARDS = [1.0, 0.5]
ITI = [2000.0, 4000.0]
N_TRAIN = 300
N_EXT = 600
N_REPS = 20
EVAL_EVERY = 5
EVAL_N = 100
EXT_LEVEL = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reps", type=int, default=N_REPS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--tau-e", type=float, default=TAU_E)
    ap.add_argument("--readout", choices=["diff", "race", "single"], default="single")
    ap.add_argument("--credit", choices=["global", "opponent"], default="opponent")
    add_iti_arg(ap)
    ap.set_defaults(iti=ITI)
    ap.add_argument("--go-costs", type=float, nargs="+", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    iti = tuple(args.iti)
    out = Path(args.out or (f"logs/pop_extinction_{args.readout}_{args.credit}"
                            + ("" if args.lr == LR else f"_lr{args.lr:g}")
                            + ("" if args.tau_e == TAU_E else f"_tau{args.tau_e:g}")
                            + f"_iti{iti[0] / 1000:g}-{iti[1] / 1000:g}"
                            + ("" if args.go_costs is None else "_cost") + ".json"))
    out.parent.mkdir(exist_ok=True)
    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    torch.manual_seed(0)
    lo, hi = task.REWARD_DELAY_MS
    costs = args.go_costs or [None]
    runs = [(c, p, g, rep) for g in costs for c in (None, CRITIC_LR) for p in P_REWARDS for rep in range(args.reps)]
    R = len(runs)
    alpha = torch.tensor([0.0 if c is None else c for c, _, _, _ in runs])
    p_rew = torch.tensor([p for _, p, _, _ in runs])
    cost = None if args.go_costs is None else dict(go_cost=torch.tensor([g for _, _, g, _ in runs]),
                                                   go_cost_at="outcome")
    t0 = time.time()
    snaps, steps = eng.train(torch.full((R,), args.tau_e), torch.tensor([[lo, hi]] * R, dtype=torch.float),
                             N_TRAIN + N_EXT, EVAL_EVERY, args.device, args.lr, iti=iti, readout=args.readout,
                             credit=args.credit, extinction_after=N_TRAIN, critic=alpha, p_reward=p_rew,
                             **(cost or {}))
    t1 = time.time()
    snaps = snaps.cpu()
    S = snaps.shape[1]
    ga, nb, und, lat = (x.view(R, S) for x in
                        eng.evaluate(snaps.view(R * S, eng.N_OUT, eng.N_IN), EVAL_N, args.device, args.readout))
    blocks = snaps.view(R, S, 2, task.N_POP, 2, task.N_IN).mean((3, 5))
    log(f"populations, readout {args.readout}, credit {args.credit}, tau_e {args.tau_e:g} ms, lr {args.lr}, "
        f"delay U({lo}, {hi}) ms, ITI U({iti[0]:g}, {iti[1]:g}) ms, traces carried: {N_TRAIN} training trials, "
        f"then {N_EXT} with every reward 0"
        + ("" if cost is None else f", every Go costs c in {args.go_costs} (subtracted from its outcome)")
        + f". {R} runs, {steps} steps: train {t1 - t0:.0f} s, "
        f"eval {time.time() - t1:.0f} s")
    k0 = N_TRAIN // EVAL_EVERY
    results = []
    ok = lambda pt: pt[1] >= eng.CRITERION[0] and pt[2] >= eng.CRITERION[1]
    for i, (c, p, g, rep) in enumerate(runs):
        curve = [(s * EVAL_EVERY, ga[i, s].item(), nb[i, s].item(), und[i, s].item(), lat[i, s].item())
                 for s in range(S)]
        gone = trials_to_criterion(curve[k0:], lambda pt: pt[1] < EXT_LEVEL)
        results.append(dict(critic=c, p_reward=p, rep=rep, curve=curve, **({} if g is None else dict(go_cost=g)),
                            trials_to_criterion=trials_to_criterion(curve[:k0 + 1], ok),
                            trials_to_extinction=None if gone is None else gone - N_TRAIN,
                            w_block_curve=blocks[i].tolist()))
    out.write_text(json.dumps(dict(tau_e=args.tau_e, lr=args.lr, readout=args.readout, credit=args.credit,
                                   critic_lr=CRITIC_LR, p_rewards=P_REWARDS, n_train=N_TRAIN, n_ext=N_EXT,
                                   eval_every=EVAL_EVERY, eval_n=EVAL_N, ext_level=EXT_LEVEL, sustain=SUSTAIN,
                                   criterion=eng.CRITERION, continuous=list(iti),
                                   **({} if cost is None else dict(go_costs=args.go_costs, go_cost_at="outcome")),
                                   results=results)))
    for g, c, p in ((g, c, p) for g in costs for c in (None, CRITIC_LR) for p in P_REWARDS):
        rows = [r for r in results if r["critic"] == c and r["p_reward"] == p and r.get("go_cost") == g]
        n = len(rows)
        m = lambda f: sum(f(r) for r in rows) / n
        ext = sorted(r["trials_to_extinction"] if r["trials_to_extinction"] is not None else float("inf")
                     for r in rows)
        w = lambda k, a, b: m(lambda r: r["w_block_curve"][k][a][b])
        log(("" if g is None else f"cost {g:<4g} ") + f"{'raw reward' if c is None else f'critic {c:g}':>11}, {p:4.0%} reinforced: learned "
            f"{sum(r['trials_to_criterion'] is not None for r in rows)}/{n}  P(Go|A) "
            f"{m(lambda r: r['curve'][k0][1]):4.0%} -> +100 {m(lambda r: r['curve'][k0 + 20][1]):4.0%} -> end "
            f"{m(lambda r: r['curve'][-1][1]):4.0%}   false alarms on B end {1 - m(lambda r: r['curve'][-1][2]):4.0%}"
            f"   extinguished {sum(e < 1e9 for e in ext)}/{n} (median {ext[n // 2]})   "
            f"A->Go {w(k0, 0, 0):.2f}->{w(-1, 0, 0):.2f}  A->NoGo {w(k0, 1, 0):.2f}->{w(-1, 1, 0):.2f}")
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {out} and {out.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
