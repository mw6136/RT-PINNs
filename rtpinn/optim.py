"""Optimizers: Adam, SOAP (Vyas et al. 2025), learning rate schedules, and an L-BFGS refinement.

SOAP applies Adam in the eigenbasis of Shampoo's Kronecker factors, the moving averages of G G^T and G^T G for a weight
matrix with gradient G. Every precondition_frequency steps, a power iteration and a QR factorization refresh the basis.
Parameters that are not matrices, such as biases, get plain Adam.
"""
from __future__ import annotations

import bisect
import math

import torch


class SOAP(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-3, betas=(0.95, 0.95), eps=1e-8, weight_decay=0.0, precondition_frequency=10,
                 max_precond_dim=10000):
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                        precondition_frequency=precondition_frequency, max_precond_dim=max_precond_dim)
        super().__init__(params, defaults)

    # ---- eigenbasis ----
    @staticmethod
    def _project(x, Q):
        """x -> Q_0^T x Q_1 for 2-D x (identity on axes without a basis)."""
        for mat in Q:
            if mat is not None:
                x = torch.tensordot(x, mat, dims=([0], [0]))
            else:
                x = x.permute(*range(1, x.dim()), 0)
        return x

    @staticmethod
    def _project_back(x, Q):
        for mat in Q:
            if mat is not None:
                x = torch.tensordot(x, mat, dims=([0], [1]))
            else:
                x = x.permute(*range(1, x.dim()), 0)
        return x

    @staticmethod
    def _eig_basis(GG):
        out = []
        for m in GG:
            if m is None:
                out.append(None)
                continue
            md = m.double()
            _, Q = torch.linalg.eigh(md + 1e-30 * torch.eye(md.shape[0], dtype=md.dtype, device=md.device))
            out.append(torch.flip(Q, [1]).to(m.dtype))
        return out

    @staticmethod
    def _qr_basis(state):
        """Refresh the bases with one power iteration and a QR factorization, and reorder the second moment."""
        exp_avg_sq = state["exp_avg_sq"]
        new = []
        for ind, (m, o) in enumerate(zip(state["GG"], state["Q"])):
            if m is None:
                new.append(None)
                continue
            est = torch.diag(o.T @ m @ o)
            idx = torch.argsort(est, descending=True)
            exp_avg_sq = exp_avg_sq.index_select(ind, idx)
            o = o[:, idx]
            Qn, _ = torch.linalg.qr(m @ o)
            new.append(Qn)
        state["exp_avg_sq"] = exp_avg_sq
        return new

    def _update_preconditioner(self, grad, state, group):
        if state["Q"] is not None:
            state["exp_avg"] = self._project_back(state["exp_avg"], state["Q"])
        for idx in range(grad.dim()):
            if state["GG"][idx] is None:
                continue
            other = [d for d in range(grad.dim()) if d != idx]
            outer = torch.tensordot(grad, grad, dims=(other, other))
            state["GG"][idx].lerp_(outer, 1.0 - group["betas"][1])
        if state["Q"] is None:
            state["Q"] = self._eig_basis(state["GG"])
        if state["step"] > 0 and state["step"] % group["precondition_frequency"] == 0:
            state["Q"] = self._qr_basis(state)
        if state["step"] > 0:
            state["exp_avg"] = self._project(state["exp_avg"], state["Q"])

    # ---- step ----
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                precondition = grad.dim() == 2
                if not precondition:
                    # plain Adam; as in the reference code of SOAP, the first call only initializes the state
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(grad)
                        state["exp_avg_sq"] = torch.zeros_like(grad)
                        continue
                    state["step"] += 1
                    state["exp_avg"].mul_(beta1).add_(grad, alpha=1 - beta1)
                    state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    denom = state["exp_avg_sq"].sqrt().add_(group["eps"])
                    step_size = group["lr"] * (math.sqrt(1 - beta2 ** state["step"]) / (1 - beta1 ** state["step"]))
                    p.addcdiv_(state["exp_avg"], denom, value=-step_size)
                    if group["weight_decay"] > 0:
                        p.add_(p, alpha=-group["lr"] * group["weight_decay"])
                    continue
                if "step" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(grad)
                    state["GG"] = [torch.zeros(s, s, dtype=grad.dtype, device=grad.device)
                                   if s <= group["max_precond_dim"] else None for s in grad.shape]
                    state["Q"] = None
                    self._update_preconditioner(grad, state, group)
                    continue
                grad_p = self._project(grad, state["Q"])
                state["step"] += 1
                state["exp_avg"].mul_(beta1).add_(grad_p, alpha=1 - beta1)
                state["exp_avg_sq"].mul_(beta2).addcmul_(grad_p, grad_p, value=1 - beta2)
                denom = state["exp_avg_sq"].sqrt().add_(group["eps"])
                step_size = group["lr"] * (math.sqrt(1 - beta2 ** state["step"]) / (1 - beta1 ** state["step"]))
                upd = self._project_back(state["exp_avg"] / denom, state["Q"])
                p.add_(upd, alpha=-step_size)
                if group["weight_decay"] > 0:
                    p.add_(p, alpha=-group["lr"] * group["weight_decay"])
                self._update_preconditioner(grad, state, group)
        return loss


def build_optimizer(model, tc):
    params = [p for p in model.parameters() if p.requires_grad]
    if tc.optimizer == "adam":
        return torch.optim.Adam(params, lr=tc.lr, betas=tuple(tc.betas), weight_decay=tc.weight_decay)
    if tc.optimizer == "soap":
        return SOAP(params, lr=tc.lr, betas=tuple(tc.betas), weight_decay=tc.weight_decay,
                    precondition_frequency=tc.soap_precond_freq)
    raise ValueError(f"unknown optimizer {tc.optimizer!r}")


class _LRFactor:
    """Picklable learning rate factor, a linear warm-up times a 'step', 'exp', 'cosine', or 'none' schedule.
    Both start again at every epoch in `restarts`, with an additional factor decay**k after the k-th restart."""

    restarts = ()  # defaults without restarts
    decay = 1.0

    def __init__(self, kind, epochs, step, gamma, warmup, restarts=(), decay=1.0):
        self.kind, self.E, self.step, self.gamma, self.warm = kind, max(1, epochs), max(1, step), gamma, warmup
        restarts = tuple(sorted({int(r) for r in restarts if 0 < int(r) < self.E}))
        if restarts:
            self.restarts, self.decay = restarts, float(decay)

    def __call__(self, e):
        if not self.restarts:
            return self._factor(e, self.E)
        k = bisect.bisect_right(self.restarts, e)  # restarts[k - 1] <= e < restarts[k]
        start = self.restarts[k - 1] if k else 0
        end = self.restarts[k] if k < len(self.restarts) else self.E
        return self.decay ** k * self._factor(e - start, end - start)

    def _factor(self, e, E):
        """Factor at epoch e of a schedule of E epochs."""
        f = 1.0
        if self.warm and e < self.warm:
            f = (e + 1) / self.warm
        if self.kind == "step":
            return f * self.gamma ** (e // self.step)
        if self.kind == "exp":
            return f * self.gamma ** (min(e, E) / E)
        if self.kind == "cosine":
            c = 0.5 * (1.0 + math.cos(math.pi * min(e, E) / E))
            return f * (1e-3 + (1.0 - 1e-3) * c)
        if self.kind == "none":
            return f
        raise ValueError(f"unknown lr_schedule {self.kind!r}")


def lr_restarts(tc):
    """First epoch of every later time horizon, where lr_restart restarts the schedule (empty without it)."""
    if not tc.lr_restart or not tc.horizon:
        return ()
    starts = {math.ceil(frac * tc.epochs) for frac, _ in tc.horizon}
    return tuple(sorted(s for s in starts if 0 < s < tc.epochs))


def build_scheduler(opt, tc):
    restarts = lr_restarts(tc)
    if not restarts:
        if tc.lr_schedule == "none" and not tc.lr_warmup:
            return None
        if tc.lr_schedule == "step" and not tc.lr_warmup:
            return torch.optim.lr_scheduler.StepLR(opt, step_size=tc.lr_step, gamma=tc.lr_gamma)
    return torch.optim.lr_scheduler.LambdaLR(opt, _LRFactor(tc.lr_schedule, tc.epochs, tc.lr_step, tc.lr_gamma,
                                                            tc.lr_warmup, restarts, tc.lr_restart_decay))


def lbfgs_stage(model, closure_loss, iters, history, opt=None, build_only=False):
    """`iters` L-BFGS iterations with a strong Wolfe line search on closure_loss() -> (total, Ls, parts).
    Returns (ok, opt), with ok False for a non-finite loss. Passing `opt` back in keeps the curvature history."""
    if opt is None:
        opt = torch.optim.LBFGS([p for p in model.parameters() if p.requires_grad], lr=1.0, max_iter=max(1, iters),
                                history_size=history, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-12, tolerance_change=1e-16)
    if build_only:
        return True, opt
    opt.param_groups[0]["max_iter"] = iters
    opt.param_groups[0]["max_eval"] = int(iters * 1.25)

    def closure():
        opt.zero_grad(set_to_none=True)
        total, _, _ = closure_loss()
        total.backward()
        return total

    opt.step(closure)
    # LBFGS.step returns the loss at the starting point, so the final loss is evaluated here
    params = opt.param_groups[0]["params"]
    ok = all(bool(torch.isfinite(p).all()) for p in params)
    if ok:
        with torch.enable_grad():
            final, _, _ = closure_loss()
        ok = math.isfinite(float(final))
    return ok, opt
