"""
Shared definitions for the sweeps: when a run counts as "learned", and the
inter-trial interval.

A run reaches criterion at the first evaluation from which the criterion holds
for SUSTAIN consecutive evaluations (SUSTAIN x eval_every trials). A run that
meets it only briefly, or only in the last SUSTAIN - 1 evaluations, has not
learned. The older measure, the first evaluation that meets the criterion at
all, is still recorded as first_crossing.

Traces and membrane state are carried across trials, and every trial is
followed by an inter-trial interval drawn from ITI_MS (--iti LO HI to change it).
"""
SUSTAIN = 5                   # consecutive evaluations (25 trials at eval_every = 5)
ITI_MS = (100.0, 1000.0)      # default inter-trial interval (ms)


def first_crossing(curve, ok):
    """Trial of the first curve point that satisfies ok(point), else None."""
    return next((pt[0] for pt in curve if ok(pt)), None)


def trials_to_criterion(curve, ok, sustain=SUSTAIN):
    """Trial of the first curve point from which ok holds for `sustain` consecutive points, else None."""
    for k in range(len(curve) - sustain + 1):
        if all(ok(pt) for pt in curve[k:k + sustain]):
            return curve[k][0]
    return None


def add_iti_arg(ap):
    """--iti option shared by the sweeps."""
    ap.add_argument("--iti", type=float, nargs=2, default=list(ITI_MS), metavar=("LO", "HI"),
                    help="inter-trial interval range in ms (default %(default)s)")
