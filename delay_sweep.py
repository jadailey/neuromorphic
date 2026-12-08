"""
Reward delay x tau_e sweep for the population model (pop_task.py), traces carried, raw reward.

Each condition has a mean reward delay D, drawn per trial from U(D/2, 3D/2).
Every (delay, tau_e, replicate) run steps in one batch with the engine of
pop_sweep.py; evaluation is the usual deferred pass with no learning and no delay.

There are also per-synapse tau_e conditions, drawn log-uniformly (independently
per synapse and per run). Heterogeneity is protective if its worst case over
delays beats every uniform tau_e's worst case.

    python delay_sweep.py --readout single --credit opponent --iti 4000 8000 --device cuda
        # -> logs/delay_sweep_pop_single_opponent_iti4-8.{json,txt}  (current model, ~23 min)
    python delay_sweep.py --device cuda      # earlier lead readout -> logs/delay_sweep_pop.{json,txt}
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from criterion import ITI_MS, SUSTAIN, add_iti_arg, first_crossing, trials_to_criterion
import pop_sweep
import pop_task

DELAYS_MS = [200, 500, 1000, 2000, 5000]     # mean delay; each trial draws U(D/2, 3D/2)
TAU_ES = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
HETERO = [(50.0, 5000.0), (20.0, 20000.0)]   # per-synapse log-uniform tau_e ranges
N_REPS = 20
N_TRIALS = 300
EVAL_EVERY = 5
EVAL_N = 100


def log_uniform(shape, lo, hi):
    return torch.exp(torch.empty(shape).uniform_(math.log(lo), math.log(hi)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reps", type=int, default=N_REPS)
    ap.add_argument("--delays", type=float, nargs="+", default=DELAYS_MS, help="mean delays (ms)")
    ap.add_argument("--readout", choices=["diff", "race", "single"], default=pop_task.READOUT,
                    help="population readout (pop only); see pop_task.py")
    ap.add_argument("--credit", choices=["global", "opponent"], default="global",
                    help="population credit (pop only): same M everywhere, or Go +M / NoGo -M")
    add_iti_arg(ap)
    ap.add_argument("--out", default=None,
                    help="default logs/delay_sweep_{task}[_single][_opponent][_iti{lo}-{hi}].json")
    args = ap.parse_args()
    iti = tuple(args.iti)
    out = Path(args.out or ("logs/delay_sweep_pop"
                            + ("" if args.readout == pop_task.READOUT else f"_{args.readout}")
                            + ("_opponent" if args.credit == "opponent" else "")
                            + ("" if iti == tuple(ITI_MS) else f"_iti{iti[0] / 1000:g}-{iti[1] / 1000:g}") + ".json"))
    out.parent.mkdir(exist_ok=True)
    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    torch.manual_seed(0)
    # a condition is (mean delay, tau_e) with tau_e a number or a log-uniform range [lo, hi]
    taus = TAU_ES + HETERO
    cfgs = [(d, tau) for d in args.delays for tau in taus]
    runs = [(d, tau, rep) for d, tau in cfgs for rep in range(args.reps)]
    R = len(runs)
    delay = torch.tensor([[d / 2, 3 * d / 2] for d, _, _ in runs])

    t0 = time.time()
    n_out, n_in = pop_sweep.N_OUT, pop_sweep.N_IN
    tau_e = torch.empty(R, n_out, n_in)
    for i, (_, tau, _) in enumerate(runs):
        tau_e[i] = log_uniform((n_out, n_in), *tau) if isinstance(tau, tuple) else float(tau)
    snaps, steps = pop_sweep.train(tau_e, delay, N_TRIALS, EVAL_EVERY, args.device, 0.03, iti=iti,
                                   readout=args.readout, credit=args.credit)
    t1 = time.time()
    snaps = snaps.cpu()
    S = snaps.shape[1]
    ga, nb, und, lat = (x.view(R, S) for x in
                        pop_sweep.evaluate(snaps.view(R * S, n_out, n_in), EVAL_N, args.device,
                                           args.readout))
    crit = pop_sweep.CRITERION
    ok = lambda pt: pt[1] >= crit[0] and pt[2] >= crit[1]
    curves = [[(s * EVAL_EVERY, ga[i, s].item(), nb[i, s].item(), und[i, s].item(), lat[i, s].item())
               for s in range(S)] for i in range(R)]
    blocks = snaps.view(R, S, 2, pop_task.N_POP, 2, pop_task.N_IN).mean((3, 5))
    extra = [dict(w_block=blocks[i, -1].tolist()) for i in range(R)]
    t2 = time.time()
    log(f"Go/NoGo populations, readout {args.readout}, credit {args.credit}, raw reward, "
        f"traces carried, ITI {iti[0]:g}-{iti[1]:g} ms, delay U(D/2, 3D/2): {R} runs x {N_TRIALS} trials "
        f"on {args.device}: train {t1 - t0:.1f} s ({steps} steps), eval {t2 - t1:.1f} s")

    results = []
    for i, (d, tau, rep) in enumerate(runs):
        results.append(dict(delay_mean=d, tau_e=list(tau) if isinstance(tau, tuple) else tau, rep=rep,
                            curve=curves[i], trials_to_criterion=trials_to_criterion(curves[i], ok),
                            first_crossing=first_crossing(curves[i], ok), **extra[i]))
    out.write_text(json.dumps(dict(task="pop", criterion=crit, n_trials=N_TRIALS, eval_every=EVAL_EVERY,
                                   eval_n=EVAL_N, baseline=None, continuous=list(iti), sustain=SUSTAIN,
                                   readout=args.readout,
                                   credit=args.credit,
                                   delay_dist="U(D/2, 3D/2)", results=results)))

    for d, tau in cfgs:
        rows = [r for r, (rd, rt, _) in zip(results, runs) if rd == d and rt == tau]
        ttc = sorted(r["trials_to_criterion"] or float("inf") for r in rows)
        final = [(r["curve"][-1][1] + r["curve"][-1][2]) / 2
                 for r in rows]
        label = f"{tau:g}" if not isinstance(tau, tuple) else f"{tau[0]:g}-{tau[1]:g}"
        log(f"delay {d:5g} ms  tau_e {label:>10} ms  learned {sum(x < 1e9 for x in ttc):2d}/{len(rows)}  "
            f"median trials {ttc[len(ttc) // 2]:>5}  final P(correct) mean {sum(final) / len(final):6.1%} "
            f"min {min(final):6.1%}")
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {out} and {out.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
