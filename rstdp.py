"""
Reward-modulated STDP (R-STDP) for snnTorch LIF neurons.

snnTorch trains with BPTT by default, so a local plasticity rule is added as a
"learner" object that sits beside an nn.Linear layer. Each simulation step you
pass it the pre- and post-synaptic spikes; it keeps spike traces and an
eligibility trace. When a reward arrives, eligibility becomes a weight change:

    x_pre  <- x_pre  * exp(-dt/tau_pre)  + s_pre          (pre trace)
    y_post <- y_post * exp(-dt/tau_post) + s_post         (post trace)
    stdp   =  A_plus * s_post (x) x_pre  -  A_minus * y_post (x) s_pre
    e      <- e * exp(-dt/tau_e) + stdp                   (eligibility)
    dW     =  lr * M[:, None] * e                         (on reward)

M is the modulatory signal: a scalar reward broadcast to every neuron, or a
per-neuron vector. Shapes follow nn.Linear: W is [out, in], spikes are
[batch, features]. Traces are never cleared: eligibility carries over between
trials, so a reward can also land on eligibility left by earlier trials.

With a critic (critic_lr = alpha), M is instead a stimulus-specific prediction
error, M = r - V[s], with V[s] <- V[s] + alpha * (r - V[s]) on every delivered
reward (Rescorla-Wagner, one value per stimulus s). The critic is not a
spiking network: like the reward itself, it stands for a signal computed
elsewhere. Pass the trial's stimulus to reward().

out_sign ([out], +1 or -1 per postsynaptic neuron) multiplies M after any
critic or baseline: the same dopamine-like signal potentiates one population's
active synapses and depresses the other's (D1 vs D2 striatal neurons).
normalize rescales each postsynaptic neuron's incoming weights to their initial
total after every reward (heterosynaptic normalization), then clips again.

RSTDP handles one network; BatchedRSTDP keeps R independent runs for the
batched sweeps. The task is in pop_task.py.
"""
import math
import torch
import torch.nn as nn


class RSTDP:
    def __init__(self, layer: nn.Linear, tau_pre=20.0, tau_post=20.0, tau_e=200.0,
                 A_plus=1.0, A_minus=1.05, lr=1e-3, dt=1.0,
                 w_min=-1.0, w_max=1.0, use_baseline=False, baseline_decay=0.9,
                 critic_lr=None, n_stimuli=2, out_sign=None, normalize=False):
        self.layer = layer
        self.out_sign = None if out_sign is None else torch.as_tensor(out_sign, dtype=layer.weight.dtype)
        self.w_total = layer.weight.detach().sum(1, keepdim=True).clone() if normalize else None
        self.critic_lr = critic_lr                 # None: no critic
        self.value = torch.zeros(n_stimuli)        # critic's expected reward per stimulus
        self.d_pre = math.exp(-dt / tau_pre)
        self.d_post = math.exp(-dt / tau_post)
        self.d_e = math.exp(-dt / tau_e)
        self.A_plus, self.A_minus, self.lr = A_plus, A_minus, lr
        self.w_min, self.w_max = w_min, w_max
        self.use_baseline, self.baseline_decay = use_baseline, baseline_decay
        self.r_baseline = torch.zeros(layer.out_features)
        self.x_pre = None                      # traces, created on the first step
        self.y_post = None
        self.elig = torch.zeros_like(self.layer.weight)

    @torch.no_grad()
    def step(self, pre_spk: torch.Tensor, post_spk: torch.Tensor):
        """Call once per time step: pre_spk [batch, in], post_spk [batch, out]."""
        if self.x_pre is None:
            self.x_pre = torch.zeros_like(pre_spk)
            self.y_post = torch.zeros_like(post_spk)
        # update pre trace first so coincident pre/post spikes count as causal (LTP)
        self.x_pre = self.x_pre * self.d_pre + pre_spk
        ltp = self.A_plus * torch.einsum("bo,bi->oi", post_spk, self.x_pre)
        ltd = self.A_minus * torch.einsum("bo,bi->oi", self.y_post, pre_spk)
        self.y_post = self.y_post * self.d_post + post_spk
        self.elig = self.elig * self.d_e + (ltp - ltd) / pre_spk.shape[0]

    @torch.no_grad()
    def reward(self, r, stim=None):
        """Apply reward: a float (global) or a tensor of shape [out] (per-neuron).
        stim: the trial's stimulus index, needed with a critic (global reward only)."""
        r = torch.as_tensor(r, dtype=self.elig.dtype).expand(self.layer.out_features)
        m = r
        if self.critic_lr is not None:   # stimulus-specific prediction error
            m = r - self.value[stim]
            self.value[stim] += self.critic_lr * (float(r[0]) - self.value[stim])
        elif self.use_baseline:  # reward-prediction error
            m = r - self.r_baseline
            self.r_baseline.mul_(self.baseline_decay).add_((1 - self.baseline_decay) * r)
        if self.out_sign is not None:            # opposite-sign populations (D1/D2)
            m = m * self.out_sign
        w = self.layer.weight
        w += self.lr * m.unsqueeze(1) * self.elig
        w.clamp_(self.w_min, self.w_max)
        if self.w_total is not None:             # keep each neuron's incoming total
            w.mul_(self.w_total / w.sum(1, keepdim=True).clamp_min(1e-9)).clamp_(self.w_min, self.w_max)
        return m


class BatchedRSTDP:
    """R independent copies of the same rule, one per simulation run.

    Unlike RSTDP, whose batch dim is samples sharing one weight matrix, here
    every run has its own weights W [R, out, in], traces, eligibility and tau_e,
    so a whole parameter sweep can step forward as a single tensor op. tau_e is
    a scalar, one value per run [R], or one value per synapse [R, out, in].

    With use_baseline, the modulator is r - baseline (one scalar baseline per run,
    i.e. a global reward), updated like RSTDP's only on steps where a reward is
    actually delivered.
    """

    def __init__(self, W: torch.Tensor, tau_e, tau_pre=20.0, tau_post=20.0,
                 A_plus=1.0, A_minus=1.05, lr=1e-3, dt=1.0, w_min=-1.0, w_max=1.0,
                 use_baseline=False, baseline_decay=0.9, critic_lr=None, n_stimuli=2,
                 out_sign=None, normalize=False):
        self.W = W
        R, n_out, n_in = W.shape
        self.out_sign = None if out_sign is None else \
            torch.as_tensor(out_sign, dtype=W.dtype, device=W.device).view(1, n_out, 1)
        self.w_total = W.sum(2, keepdim=True).clone() if normalize else None   # [R, out, 1]
        tau_e = torch.as_tensor(tau_e, dtype=W.dtype, device=W.device)
        if tau_e.dim() <= 1:                       # one tau_e per run (or one for all)
            tau_e = tau_e.expand(R).view(R, 1, 1)
        self.d_e = torch.exp(-dt / tau_e)          # [R, 1, 1], or [R, out, in] per synapse
        self.d_pre = math.exp(-dt / tau_pre)
        self.d_post = math.exp(-dt / tau_post)
        self.A_plus, self.A_minus, self.lr = A_plus, A_minus, lr
        self.w_min, self.w_max = w_min, w_max
        self.x_pre = W.new_zeros(R, n_in)
        self.y_post = W.new_zeros(R, n_out)
        self.elig = torch.zeros_like(W)
        self.use_baseline, self.baseline_decay = use_baseline, baseline_decay
        self.r_baseline = W.new_zeros(R)
        # critic: alpha per run (scalar or [R]); value [R, n_stimuli]
        self.critic_lr = None if critic_lr is None else \
            torch.as_tensor(critic_lr, dtype=W.dtype, device=W.device).expand(R).clone()
        self.value = W.new_zeros(R, n_stimuli)
        self.stim_ids = torch.arange(n_stimuli, device=W.device)

    @torch.no_grad()
    def step(self, pre_spk: torch.Tensor, post_spk: torch.Tensor):
        """pre_spk [R, in], post_spk [R, out]; same update order as RSTDP.step.

        State is updated in place so the step can be captured in a CUDA graph.
        """
        self.x_pre.mul_(self.d_pre).add_(pre_spk)
        ltp = self.A_plus * post_spk[:, :, None] * self.x_pre[:, None, :]
        ltd = self.A_minus * self.y_post[:, :, None] * pre_spk[:, None, :]
        self.y_post.mul_(self.d_post).add_(post_spk)
        self.elig.mul_(self.d_e).add_(ltp - ltd)

    @torch.no_grad()
    def reward(self, r: torch.Tensor, mask: torch.Tensor, stim=None):
        """r [R]: reward per run; mask [R]: runs that receive a reward this step;
        stim [R]: each run's current stimulus (needed with a critic)."""
        m = r
        if self.critic_lr is not None:   # stimulus-specific prediction error (in place, graph-safe)
            here = stim[:, None] == self.stim_ids[None, :]                 # [R, n_stimuli]
            v = (self.value * here).sum(1)
            m = r - v
            upd = here & mask[:, None]
            self.value.copy_(torch.where(upd, self.value + self.critic_lr[:, None] * (r - v)[:, None],
                                         self.value))
        elif self.use_baseline:  # reward-prediction error, same update order as RSTDP.reward
            m = r - self.r_baseline
            self.r_baseline.copy_(torch.where(
                mask, self.baseline_decay * self.r_baseline + (1 - self.baseline_decay) * r,
                self.r_baseline))
        g = (m * mask)[:, None, None]
        if self.out_sign is not None:            # opposite-sign populations (D1/D2)
            g = g * self.out_sign
        self.W += self.lr * g * self.elig
        self.W.clamp_(self.w_min, self.w_max)
        if self.w_total is not None:             # keep each neuron's incoming total, rewarded runs only
            scaled = (self.W * (self.w_total / self.W.sum(2, keepdim=True).clamp_min(1e-9))
                      ).clamp(self.w_min, self.w_max)
            self.W.copy_(torch.where(mask[:, None, None], scaled, self.W))
