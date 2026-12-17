#!/usr/bin/env python3
"""WEEK 8 --- Extreme cases: say what should happen, then check that it does.

Four hypotheses about how the code should behave at the edges. Each one is
written as a PREDICTION, run on many random cities, and given a verdict:

    HOLDS           no violation found, and there is a proof
    HOLDS IF ...    true only under a stated condition
    FAILS           a counterexample was found (printed)

  T1  loosening the target alpha_bar admits more authority, never more than
      the true limit; an impossible target is refused
  T2  the Week 1 simplified city: code vs pencil
  T3  agents disconnected from the city (no authority / no effect / no sight)
  T4  more backup or less chatter never reduces safe authority; every approved
      design passes the check when plugged back in

    python week8_extreme.py --quick            # ~1 min on a laptop
    python week8_extreme.py                    # full, one process
    ./run_2xa6000.sh                           # two shards, one per GPU, merged

The batched checks (linear solves and simulations) run on a GPU when PyTorch
with CUDA is present; the LPs are SciPy/HiGHS and always run on the CPU.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from week4_design import (KAPPA_M, assemble, build_lp, make_system, rho,
                          week3_gamma_star)
from week5_alternate import refine_witness

ALPHA_BAR = 0.94
ALPHAS = np.array([0.50, 0.60, 0.70, 0.78, 0.84, 0.88, 0.91, 0.94, 0.96,
                   0.98, 0.99, 0.999])
ALPHAS_FB = np.round(np.linspace(0.30, 0.40, 21), 3)   # around the fallback's own rate
GAMMA_CAP = 8.0        # bisection ceiling for the scalar authority multiplier
TOL = 1e-8             # comparison tolerance for the batched (exact) checks
TOL_LP = 1e-6          # LP designs: above the solver's own tolerance (Week 5)
SIM_STEPS = 120


# ===========================================================================
# Backend: three batched primitives, NumPy or PyTorch (GPU)
# ===========================================================================
class Backend:
    """solve1 / contracts / simulate on a batch of matrices of shape (B, n, n).

    Inputs and outputs are NumPy float64. If PyTorch sees a GPU the arithmetic
    is done there in float64; a start-up self-test compares it with NumPy and
    falls back to NumPy if they disagree or anything raises."""

    def __init__(self, want_gpu=True, chunk=20000):
        self.torch, self.dev, self.chunk = None, "cpu (NumPy)", chunk
        if want_gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    self.torch = torch
                    self.dev = f"cuda:0 ({torch.cuda.get_device_name(0)})"
                    if not self._selftest():
                        self.torch, self.dev = None, "cpu (NumPy; GPU self-test failed)"
            except Exception as exc:                      # noqa: BLE001
                self.torch, self.dev = None, f"cpu (NumPy; torch unusable: {exc})"

    # -- (alpha I - K) x = 1 -------------------------------------------------
    def solve1(self, M):
        out = np.empty(M.shape[:2])
        for s in range(0, len(M), self.chunk):
            blk = M[s:s + self.chunk]
            if self.torch is not None:
                t = self.torch
                Mt = t.as_tensor(blk, dtype=t.float64, device="cuda")
                rhs = t.ones(Mt.shape[0], Mt.shape[1], 1, dtype=t.float64,
                             device="cuda")
                x, _ = t.linalg.solve_ex(Mt, rhs)
                out[s:s + self.chunk] = x[..., 0].cpu().numpy()
            else:
                try:
                    out[s:s + self.chunk] = np.linalg.solve(
                        blk, np.ones(blk.shape[:2] + (1,)))[..., 0]
                except np.linalg.LinAlgError:             # an exactly singular one
                    for i, Mi in enumerate(blk):
                        try:
                            out[s + i] = np.linalg.solve(Mi, np.ones(len(Mi)))
                        except np.linalg.LinAlgError:
                            out[s + i] = np.nan
        return out

    def contracts(self, K, alpha):
        """rho(K) < alpha, decided by one linear solve.

        For K >= 0:  rho(K) < alpha  <=>  x = (alpha I - K)^{-1} 1 is positive.
        (=> Neumann series. <= x > 0 and K x = alpha x - 1 < alpha x is a
        Week 3 witness.) No eigenvalues are computed."""
        n = K.shape[-1]
        alpha = np.broadcast_to(np.asarray(alpha, float), K.shape[:1])
        x = self.solve1(alpha[:, None, None] * np.eye(n) - K)
        return np.all(np.isfinite(x) & (x > 0), axis=1), x

    def simulate(self, K, d0, steps=SIM_STEPS):
        """d_{t+1} = K d_t. Returns the final state (B, n)."""
        if self.torch is not None:
            t = self.torch
            Kt = t.as_tensor(K, dtype=t.float64, device="cuda")
            d = t.as_tensor(d0, dtype=t.float64, device="cuda")[..., None]
            for _ in range(steps):
                d = Kt @ d
            return d[..., 0].cpu().numpy()
        d = d0[..., None]
        for _ in range(steps):
            d = K @ d
        return d[..., 0]

    def _selftest(self):
        rng = np.random.default_rng(0)
        K = rng.random((64, 12, 12)) * 0.16
        keep, self.torch = self.torch, None
        ok_np, x_np = self.contracts(K, 0.94)
        s_np = self.simulate(K, np.ones((64, 12)), 20)
        self.torch = keep
        ok_t, x_t = self.contracts(K, 0.94)
        s_t = self.simulate(K, np.ones((64, 12)), 20)
        return (np.array_equal(ok_np, ok_t)
                and np.nanmax(np.abs(x_np - x_t)) < 1e-8
                and np.max(np.abs(s_np - s_t)) < 1e-8)


# ===========================================================================
# Batched cities
# ===========================================================================
def load_cities(seeds, n_p=24, n_a=12):
    """Week 4's make_system for each seed, stacked into dense arrays."""
    S = [make_system(int(s), n_p, n_a) for s in seeds]
    W = np.zeros((len(S), n_a, n_a))
    for b, s in enumerate(S):
        W[b, s["edge_t"], s["edge_s"]] = s["edge_w"]
    return dict(P0=np.stack([s["P0"] for s in S]),
                a=np.stack([s["a_diag"] for s in S]), W=W,
                C0=np.stack([s["C0"] for s in S]),
                D=np.stack([s["D"] for s in S]), n_p=n_p, n_a=n_a), S


def blocks(c, m, Z, cut_C=False, cut_D=False):
    """K0 = K(m, Z, gamma=0) and dC, so that K(gamma) = K0 + gamma * dC.

    m: (B, n_p) mitigation.  Z: scalar or (B, n_a, n_a) link intensities."""
    B, n_p, n_a = len(c["P0"]), c["n_p"], c["n_a"]
    n = n_p + n_a
    K0, dC = np.zeros((B, n, n)), np.zeros((B, n, n))
    K0[:, :n_p, :n_p] = (1.0 - KAPPA_M * m)[:, :, None] * c["P0"]
    A = c["W"] * Z
    A[:, np.arange(n_a), np.arange(n_a)] = c["a"]
    K0[:, n_p:, n_p:] = A
    if not cut_D:
        K0[:, n_p:, :n_p] = c["D"]
    if not cut_C:
        dC[:, :n_p, n_p:] = c["C0"]
    return K0, dC


def gamma_cert(be, K0, dC, alpha):
    """One-shot certified authority (Week 3), witness anchored at K0.

    The witness is x = (alpha I - K0)^{-1} 1, so every row has slack exactly 1
    and   gamma* = min_i 1 / (dC x)_i   over the rows authority touches.
    Returns nan where K0 itself does not contract below alpha (REFUSED) and
    inf where authority touches no row."""
    ok, x = be.contracts(K0, alpha)
    load = np.einsum("bij,bj->bi", dC, np.where(ok[:, None], x, 1.0))
    with np.errstate(divide="ignore"):
        g = np.min(np.where(load > 0, 1.0 / load, np.inf), axis=1)
    return np.where(ok, g, np.nan)


def gamma_limit(be, K0, dC, alpha, iters=40):
    """Largest gamma with rho(K0 + gamma dC) < alpha, by bisection.

    alpha = 1 gives the TRUE limit; alpha = alpha_bar gives the best any
    witness could certify. Returns the safe end of the bracket; nan if K0
    does not contract; GAMMA_CAP if even the cap is safe."""
    ok0, _ = be.contracts(K0, alpha)
    lo = np.zeros(len(K0))
    hi = np.full(len(K0), GAMMA_CAP)
    top, _ = be.contracts(K0 + GAMMA_CAP * dC, alpha)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok, _ = be.contracts(K0 + mid[:, None, None] * dC, alpha)
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    return np.where(ok0, np.where(top, GAMMA_CAP, lo), np.nan)


def rho_batch(K):
    return np.max(np.abs(np.linalg.eigvals(K)), axis=-1)


# ===========================================================================
# LP with capacity limits (CPU)
# ===========================================================================
def anchor_witness(sys_, alpha, m_cap=1.0, z_floor=0.0):
    """Resolvent witness at the cheapest-to-certify design the caps allow:
    mitigation at its cap, links at their floor, authority off."""
    K0 = assemble(sys_, np.full(sys_["n_p"], m_cap),
                  np.full(sys_["n_e"], z_floor), np.zeros(sys_["n_a"]))
    if rho(K0) >= alpha:
        return None                                   # REFUSED
    v = np.linalg.solve(alpha * np.eye(len(K0)) - K0, np.ones(len(K0)))
    return v / v.max()


AUTH_ONLY = dict(m=0.0, z_price=0.0, z_value=0.0, gamma=1.0)   # max total authority


def solve_capped(sys_, v, alpha, m_cap=1.0, z_floor=0.0, cost=None):
    """Week 4's joint LP with  m <= m_cap  (backup available) and
    z >= z_floor (chatter the operator insists on)."""
    c, A_ub, b_ub = build_lp(sys_, v, alpha, cost)
    n_p, n_e, n_a = sys_["n_p"], sys_["n_e"], sys_["n_a"]
    bounds = [(0.0, m_cap)] * n_p + [(z_floor, 1.0)] * n_e + [(0.0, 1.0)] * n_a
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return None
    x = res.x
    return dict(m=x[:n_p], z=x[n_p:n_p + n_e], g=x[n_p + n_e:], obj=res.fun)


def design(sys_, alpha, m_cap=1.0, z_floor=0.0, mode="anchor", v_start=None,
           cost=None):
    """Approve a design or refuse (None).

    mode 'fixed'  : one LP at the witness v_start, no refinement
         'anchor' : one LP at the witness re-anchored at the caps
         'alt'    : anchor, then Week 5 alternation
         'warm'   : alternation started from v_start (a witness inherited from
                    a design approved under tighter conditions)"""
    v = (v_start if mode in ("fixed", "warm")
         else anchor_witness(sys_, alpha, m_cap, z_floor))
    if v is None:
        return None
    sol = solve_capped(sys_, v, alpha, m_cap, z_floor, cost)
    if sol is None:
        return None
    if mode in ("alt", "warm"):
        for _ in range(20):
            K = assemble(sys_, sol["m"], sol["z"], sol["g"])
            v_new = refine_witness(K, v)
            nxt = solve_capped(sys_, v_new, alpha, m_cap, z_floor, cost)
            if nxt is None or nxt["obj"] > sol["obj"] - 1e-6 * abs(sol["obj"]):
                break
            sol, v = nxt, v_new
    K = assemble(sys_, sol["m"], sol["z"], sol["g"])
    sol["v"] = refine_witness(K, v)       # a witness that certifies this design
    sol["rho"] = rho(K)
    sol["plug_ok"] = bool(sol["rho"] <= alpha + TOL_LP)
    return sol


def better(a, b):
    """The lower-objective of two approved designs (None = refused)."""
    if a is None or (b is not None and b["obj"] < a["obj"]):
        return b
    return a


# ===========================================================================
# T2 --- the Week 1 city (exact, tiny, CPU)
# ===========================================================================
def week1_city(p=0.6, a=0.6, c=0.5, e=0.5):
    """Two sectors, two agents, everything diagonal. Authority gamma scales c."""
    return dict(P0=np.diag([p, p]), a_diag=np.array([a, a]),
                edge_t=np.array([], int), edge_s=np.array([], int),
                edge_w=np.array([]), C0=np.diag([c, c]), D=np.diag([e, e]),
                n_p=2, n_a=2, n_e=0)


def t2_week1(be):
    rows = []                                  # (label, pencil, code)

    def K_of(city, m=0.0, g=1.0):
        return assemble(city, np.full(2, m), np.zeros(0), np.full(2, g))

    def as_batch(city, m=0.0):
        c = dict(P0=city["P0"][None], a=city["a_diag"][None],
                 W=np.zeros((1, 2, 2)), C0=city["C0"][None], D=city["D"][None],
                 n_p=2, n_a=2)
        return blocks(c, np.full((1, 2), m), 0.0)

    city = week1_city()
    ev = np.sort(np.abs(np.linalg.eigvals(K_of(city))))
    rows += [("worked example: rho(K), c=e=0.5", 1.1, ev[-1]),
             ("worked example: other eigenvalue", 0.1, ev[0])]
    ex1 = week1_city(c=0.3, e=0.3)
    rows.append(("exercise 1: rho(K), c=e=0.3", 0.9, rho(K_of(ex1))))
    M = np.array([[0.6, 0.3], [0.3, 0.6]])
    d = np.array([0.1, 0.0])
    for k, hand in enumerate([(0.06, 0.03), (0.045, 0.036), (0.0378, 0.0351)], 1):
        d = M @ d
        rows += [(f"exercise 1: d_{k} sector", hand[0], d[0]),
                 (f"exercise 1: d_{k} agent", hand[1], d[1])]
    K0, dC = as_batch(city)
    rows.append(("exercise 2a: largest safe c (=8/25)", 8 / 25,
                 0.5 * gamma_limit(be, K0, dC, 1.0, iters=50)[0]))
    rows.append(("exercise 2b: rho at c=0.32", 1.0, rho(K_of(city, g=0.64))))
    rows.append(("exercise 2b: rho at c=0.33", 0.6 + np.sqrt(0.33 * 0.5),
                 rho(K_of(city, g=0.66))))
    K0m, dCm = as_batch(city, m=5 / 9)          # (1 - 0.6 m) 0.6 = 0.4
    rows.append(("exercise 2c: largest safe c, p=0.4 (=12/25)", 12 / 25,
                 0.5 * gamma_limit(be, K0m, dCm, 1.0, iters=50)[0]))
    # what the CERTIFICATE says at alpha_bar = 0.94
    ab = ALPHA_BAR
    best = (ab - 0.6) * (ab - 0.6) / 0.5
    rows.append(("largest c with rho <= 0.94 (pencil: (ab-p)(ab-a)/e)", best,
                 0.5 * gamma_limit(be, K0, dC, ab, iters=50)[0]))
    one_shot = 0.5 * gamma_cert(be, K0, dC, ab)[0]
    rows.append(("one-shot certificate (pencil: (ab-a)/(1+e/(ab-p)))",
                 (ab - 0.6) / (1 + 0.5 / (ab - 0.6)), one_shot))
    # sharpen the witness (Week 5 idea, authority only)
    g, x = one_shot / 0.5, None
    v = np.linalg.solve(ab * np.eye(4) - K0[0], np.ones(4))
    hist = [0.5 * g]
    for _ in range(200):
        v = refine_witness(K0[0] + g * dC[0], v, steps=200)
        g_new = float(np.min((ab * v - K0[0] @ v)[:2] / (dC[0] @ v)[:2]))
        if g_new - g < 1e-13:
            break
        g = g_new
        hist.append(0.5 * g)
    rows.append((f"after sharpening the witness ({len(hist)-1} rounds)", best,
                 hist[-1]))
    return dict(rows=[(r[0], float(r[1]), float(r[2])) for r in rows],
                sharpen_hist=hist[:6])


# ===========================================================================
# T1, T3, T4 (batched part)
# ===========================================================================
def batched_tests(be, seeds, n_p, n_a):
    c, _ = load_cities(seeds, n_p, n_a)
    B = len(seeds)
    rng = np.random.default_rng(int(seeds[0]) + 7)
    out = {}

    # ---------------- T1: sweep the target ----------------------------------
    m_ref, z_ref = np.full((B, n_p), 0.5), 0.20
    K0, dC = blocks(c, m_ref, z_ref)
    Kfb, _ = blocks(c, np.ones((B, n_p)), 0.0)
    rho_fb, rho_ref = rho_batch(Kfb), rho_batch(K0)
    g_true = gamma_limit(be, K0, dC, 1.0)
    cert = np.stack([gamma_cert(be, K0, dC, a) for a in ALPHAS], 1)
    best = np.stack([gamma_limit(be, K0, dC, a) for a in ALPHAS], 1)
    refused_fb = np.stack([~be.contracts(Kfb, a)[0] for a in ALPHAS_FB], 1)
    plug = np.zeros_like(cert, bool)
    for j, a in enumerate(ALPHAS):
        g = np.nan_to_num(np.minimum(cert[:, j], GAMMA_CAP), nan=0.0)
        plug[:, j] = (be.contracts(K0 + g[:, None, None] * dC, a + TOL)[0]
                      | np.isnan(cert[:, j]))        # refused: nothing to check
    out.update(t1_cert=cert, t1_best=best, t1_true=g_true, t1_rho_fb=rho_fb,
               t1_rho_ref=rho_ref, t1_refused_fb=refused_fb, t1_plug=plug)

    # ---------------- T3: disconnection -------------------------------------
    for tag, zeta in (("quiet", 0.20), ("loud", 1.00)):
        m0 = np.zeros((B, n_p))
        cases = {"connected": {}, "no_authority": {}, "no_effect": dict(cut_C=True),
                 "no_sight": dict(cut_D=True)}
        K0f, dCf = blocks(c, m0, zeta)
        rho_P = rho_batch(K0f[:, :n_p, :n_p])
        rho_A = rho_batch(K0f[:, n_p:, n_p:])
        out[f"t3_{tag}_rhoP"], out[f"t3_{tag}_rhoA"] = rho_P, rho_A
        for name, kw in cases.items():
            K0c, dCc = blocks(c, m0, zeta, **kw)
            g = 0.0 if name == "no_authority" else 1.0
            K = K0c + g * dCc
            r = rho_batch(K)
            out[f"t3_{tag}_{name}_rho"] = r
            if name != "connected":
                out[f"t3_{tag}_{name}_iderr"] = np.abs(r - np.maximum(rho_P, rho_A))
            for origin in ("city", "agent"):
                d0 = np.zeros((B, n_p + n_a))
                d0[:, 0 if origin == "city" else n_p] = 0.1
                dT = be.simulate(K, d0)
                out[f"t3_{tag}_{name}_{origin}_cityT"] = dT[:, :n_p].sum(1)
            # what the code approves for this city
            out[f"t3_{tag}_{name}_cert"] = gamma_cert(be, K0c, dCc, ALPHA_BAR)
            out[f"t3_{tag}_{name}_true"] = gamma_limit(be, K0c, dCc, 1.0)

    # ---------------- T4: more backup, less chatter -------------------------
    m_a = rng.random((B, n_p))
    Z_a = 0.5 * rng.random((B, n_a, n_a))
    m_b = m_a + rng.random((B, n_p)) * (1.0 - m_a)          # more backup
    Z_b = Z_a * rng.random((B, n_a, n_a))                   # less chatter
    variants = {"base": (m_a, Z_a), "more_backup": (m_b, Z_a),
                "less_chatter": (m_a, Z_b), "both": (m_b, Z_b)}
    xfb = be.contracts(Kfb, ALPHA_BAR)[1]                   # fixed fallback witness
    for name, (m, Z) in variants.items():
        K0v, dCv = blocks(c, m, Z)
        out[f"t4_{name}_true"] = gamma_limit(be, K0v, dCv, 1.0)
        out[f"t4_{name}_best"] = gamma_limit(be, K0v, dCv, ALPHA_BAR)
        gc = gamma_cert(be, K0v, dCv, ALPHA_BAR)
        out[f"t4_{name}_cert"] = gc
        # the Week 4 convention: witness fixed at the fallback, not re-anchored
        base = np.einsum("bij,bj->bi", K0v, xfb)
        load = np.einsum("bij,bj->bi", dCv, xfb)
        slack = ALPHA_BAR * xfb - base
        with np.errstate(divide="ignore", invalid="ignore"):
            gf = np.min(np.where(load > 0, slack / load, np.inf), axis=1)
        gf = np.where(np.all(slack >= -TOL, axis=1), gf, np.nan)   # refuse
        out[f"t4_{name}_fixed"] = gf
        for key, gg in (("cert", gc), ("fixed", gf)):
            g = np.nan_to_num(np.minimum(gg, GAMMA_CAP), nan=0.0)
            Kp = K0v + g[:, None, None] * dCv
            out[f"t4_{name}_{key}_plug"] = (be.contracts(Kp, ALPHA_BAR + TOL)[0]
                                            | np.isnan(gg))
    return out


# ===========================================================================
# T1, T4 (LP part, CPU)
# ===========================================================================
MU = (0.0, 0.25, 0.5, 0.75, 1.0)          # backup available   (m <= mu)
ZETA = (0.30, 0.20, 0.10, 0.0)            # chatter insisted on (z >= zeta)


def lp_tests(seeds, n_p, n_a):
    n, nA, nM, nZ = len(seeds), len(ALPHAS), len(MU), len(ZETA)
    R = {}
    for k in ("anchor", "alt", "warm"):
        R[f"lp1_{k}"] = np.full((n, nA), np.nan)
        R[f"lp1_obj_{k}"] = np.full((n, nA), np.nan)
    for k in ("fixed", "anchor", "alt", "warm", "alt_auth", "warm_auth"):
        R[f"lp4_{k}"] = np.full((n, nM, nZ), np.nan)
        R[f"lp4_obj_{k}"] = np.full((n, nM, nZ), np.nan)
        R[f"lp4_agent_{k}"] = np.full((n, nM, nZ, n_a), np.nan)
    R["lp3_nosight"] = np.full((n, 2), np.nan)      # [anchor, alt] total authority
    R["lp3_noeffect"] = np.full(n, np.nan)
    plug = dict(n=0, bad=0, worst=-np.inf)

    def keep(sol, a):
        if sol is not None:
            plug["n"] += 1
            plug["bad"] += not sol["plug_ok"]
            plug["worst"] = max(plug["worst"], sol["rho"] - a)
        return sol

    for i, sd in enumerate(seeds):
        s = make_system(int(sd), n_p, n_a)
        # ---- T1: sweep alpha_bar (anchor = Week 4 fallback: m = 1, z = 0) ----
        prev = None
        for j, a in enumerate(ALPHAS):
            a = float(a)
            sols = {k: keep(design(s, a, mode=k), a) for k in ("anchor", "alt")}
            w = sols["alt"]
            if prev is not None:      # a witness valid at a smaller alpha_bar
                w = better(w, keep(design(s, a, mode="warm", v_start=prev["v"]), a))
            sols["warm"] = prev = w
            for k, sol in sols.items():
                if sol is not None:
                    R[f"lp1_{k}"][i, j], R[f"lp1_obj_{k}"][i, j] = sol["g"].sum(), sol["obj"]
        # ---- T4: caps on backup and floors on chatter -------------------------
        v_fb = anchor_witness(s, ALPHA_BAR)
        for cost, tag in ((None, ""), (AUTH_ONLY, "_auth")):
            grid = {}
            for p, mu in enumerate(MU):                 # more backup ...
                for q, ze in enumerate(ZETA):           # ... and less chatter
                    sols = {}
                    if not tag:
                        sols["fixed"] = keep(design(s, ALPHA_BAR, mu, ze, "fixed",
                                                    v_fb), ALPHA_BAR)
                        sols["anchor"] = keep(design(s, ALPHA_BAR, mu, ze, "anchor"),
                                              ALPHA_BAR)
                    alt = keep(design(s, ALPHA_BAR, mu, ze, "alt", cost=cost), ALPHA_BAR)
                    sols["alt" + tag] = alt
                    w = alt
                    for pp, qq in ((p - 1, q), (p, q - 1)):     # tighter neighbours
                        if (pp, qq) in grid and grid[pp, qq] is not None:
                            w = better(w, keep(design(s, ALPHA_BAR, mu, ze, "warm",
                                                      grid[pp, qq]["v"], cost),
                                               ALPHA_BAR))
                    grid[p, q] = sols["warm" + tag] = w
                    for k, sol in sols.items():
                        if sol is not None:
                            R[f"lp4_{k}"][i, p, q] = sol["g"].sum()
                            R[f"lp4_obj_{k}"][i, p, q] = sol["obj"]
                            R[f"lp4_agent_{k}"][i, p, q] = sol["g"]
        # ---- T3: what the joint LP approves when a channel is cut -------------
        s_ns = copy.deepcopy(s)
        s_ns["D"] = np.zeros_like(s["D"])
        for j, k in enumerate(("anchor", "alt")):
            sol = keep(design(s_ns, ALPHA_BAR, mode=k), ALPHA_BAR)
            if sol is not None:
                R["lp3_nosight"][i, j] = sol["g"].sum()
        s_ne = copy.deepcopy(s)
        s_ne["C0"] = np.zeros_like(s["C0"])
        sol = keep(design(s_ne, ALPHA_BAR, mode="alt"), ALPHA_BAR)
        if sol is not None:
            R["lp3_noeffect"][i] = sol["g"].sum()
    R.update(lp_plug_n=np.array([plug["n"]]), lp_plug_bad=np.array([plug["bad"]]),
             lp_worst=np.array([plug["worst"]]))
    return R


# ===========================================================================
# Report
# ===========================================================================
def _z(x):                       # refused counts as zero authority
    return np.nan_to_num(x, nan=0.0)


def _mono_viol(a, b, tol=TOL):   # count b < a - tol   (b should be >= a)
    return int(np.sum(_z(b) < _z(a) - tol))


def report(R, t2, meta):
    S = {}                        # the scorecard, also written to JSON
    line = "=" * 78
    B = len(R["t1_true"])
    print(f"\n{line}\nWEEK 8 --- extreme cases     backend: {meta['backend']}\n"
          f"cities (batched): {B}     cities (LP): {len(R['lp1_anchor'])}     "
          f"size: {meta['n_p']} sectors, {meta['n_a']} agents\n{line}")

    # ---------------------------------------------------------------- T2
    print("\nT2  WEEK 1 CITY: code vs pencil")
    print(f"  {'quantity':<56}{'pencil':>10}{'code':>10}")
    worst = 0.0
    for lab, hand, code in t2["rows"]:
        flag = "" if abs(hand - code) < 1e-6 else "   <-- differs"
        if "one-shot" not in lab and "sharpening" not in lab:
            worst = max(worst, abs(hand - code))
        print(f"  {lab:<56}{hand:>10.4f}{code:>10.4f}{flag}")
    print(f"  largest |pencil - code| over the Week 1 answers: {worst:.1e}")
    print("  sharpening path (c):", " -> ".join(f"{h:.4f}" for h in t2["sharpen_hist"]), "...")
    S["T2"] = dict(max_abs_diff=worst, rows=t2["rows"])

    # ---------------------------------------------------------------- T1
    cert, best, true = R["t1_cert"], R["t1_best"], R["t1_true"]
    print(f"\nT1  LOOSENING THE TARGET  (m = 0.5, links at 0.20; scalar authority)")
    print(f"  {'alpha_bar':>9}{'refused':>9}{'approved':>10}{'best cert':>11}"
          f"{'true limit':>12}{'approved/true':>15}")
    for j, a in enumerate(ALPHAS):
        ok = ~np.isnan(cert[:, j])
        row = (f"  {a:>9.3f}{np.mean(~ok):>9.3f}")
        if ok.any():
            row += (f"{np.median(cert[ok, j]):>10.4f}{np.median(best[ok, j]):>11.4f}"
                    f"{np.median(true[ok]):>12.4f}"
                    f"{np.median(cert[ok, j] / true[ok]):>15.3f}")
        print(row)
    v_mono = sum(_mono_viol(cert[:, j], cert[:, j + 1]) for j in range(len(ALPHAS) - 1))
    v_best = sum(_mono_viol(best[:, j], best[:, j + 1]) for j in range(len(ALPHAS) - 1))
    v_le_best = int(np.sum(_z(cert) > _z(best) + TOL))
    v_le_true = int(np.sum(_z(best) > _z(true)[:, None] + TOL))
    n_pairs = B * (len(ALPHAS) - 1)
    print(f"  approved authority never falls as alpha_bar rises : "
          f"{v_mono} violations / {n_pairs} pairs")
    print(f"  best certificate never falls                      : {v_best} / {n_pairs}")
    print(f"  approved <= best certificate <= true limit        : "
          f"{v_le_best} + {v_le_true} violations / {cert.size}")
    print(f"  plug-back (rho < alpha_bar at the approved value) : "
          f"{int(np.sum(~R['t1_plug']))} failures / {cert.size}")
    # refusal: exact?
    should = R["t1_rho_fb"][:, None] >= ALPHAS_FB[None, :]
    said = R["t1_refused_fb"]
    print(f"  refusal (alpha_bar from {ALPHAS_FB[0]} to {ALPHAS_FB[-1]}, {said.size} "
          f"city-target pairs): said no {int(said.sum())} times; "
          f"no-when-a-safe-setup-exists {int(np.sum(said & ~should))}; "
          f"yes-when-none-exists {int(np.sum(~said & should))}")
    print(f"  (rho of the fallback across cities: min {R['t1_rho_fb'].min():.3f}, "
          f"median {np.median(R['t1_rho_fb']):.3f}, max {R['t1_rho_fb'].max():.3f})")
    S["T1"] = dict(mono_viol=v_mono, best_mono_viol=v_best, le_best_viol=v_le_best,
                   le_true_viol=v_le_true, pairs=n_pairs,
                   plug_fail=int(np.sum(~R["t1_plug"])),
                   false_refusals=int(np.sum(said & ~should)),
                   missed_refusals=int(np.sum(~said & should)),
                   refusals=int(said.sum()))
    for k in ("anchor", "alt", "warm"):
        g, o = R[f"lp1_{k}"], R[f"lp1_obj_{k}"]
        vg = sum(_mono_viol(g[:, j], g[:, j + 1], TOL_LP) for j in range(len(ALPHAS) - 1))
        vo = int(np.sum(_z(o[:, 1:]) > _z(o[:, :-1])
                        + TOL_LP * np.maximum(1, np.abs(_z(o[:, :-1])))))
        drop = np.max(_z(g[:, :-1]) - _z(g[:, 1:]))
        print(f"  joint LP [{k:>6}]: total authority falls as alpha_bar rises in "
              f"{vg} / {g[:, 1:].size} pairs (largest drop {max(drop, 0):.3f}); "
              f"objective worsens in {vo}")
        S["T1"][f"lp_{k}_authority_drops"] = vg
        S["T1"][f"lp_{k}_objective_worse"] = vo
        S["T1"][f"lp_{k}_largest_drop"] = float(max(drop, 0))
        S["T1"][f"lp_{k}_pairs"] = int(g[:, 1:].size)
    print(f"  joint LP total authority (of {meta['n_a']}) by alpha_bar, median "
          f"[anchor | alt]:")
    print("   ", "  ".join(f"{a:.2f}: {np.nanmedian(R['lp1_anchor'][:, j]):.2f}|"
                           f"{np.nanmedian(R['lp1_alt'][:, j]):.2f}"
                           for j, a in enumerate(ALPHAS)
                           if not np.all(np.isnan(R['lp1_anchor'][:, j]))))

    # ---------------------------------------------------------------- T3
    print(f"\nT3  AGENTS DISCONNECTED FROM THE CITY  (no mitigation, authority 1 "
          f"unless stated)")
    S["T3"] = {}
    for tag, lab in (("quiet", "links at 0.20"), ("loud", "all links fully on")):
        rA = R[f"t3_{tag}_rhoA"]
        print(f"  --- {lab}: agent network alone is stable in "
              f"{np.mean(rA < 1):.3f} of cities (median rho(A) {np.median(rA):.3f}) ---")
        print(f"  {'case':<26}{'rho(K)<1':>9}{'city cascade after a shock in':>34}"
              f"{'code approves':>16}")
        print(f"  {'':<26}{'':>9}{'the city':>17}{'an agent':>17}{'(median)':>16}")
        for name, nice in (("connected", "connected (control)"),
                           ("no_authority", "no authority (gamma=0)"),
                           ("no_effect", "no effect on city (C=0)"),
                           ("no_sight", "no sight of city (D=0)")):
            r = R[f"t3_{tag}_{name}_rho"]
            cc = np.mean(R[f"t3_{tag}_{name}_city_cityT"] > 0.1)
            ca = np.mean(R[f"t3_{tag}_{name}_agent_cityT"] > 0.1)
            ce = R[f"t3_{tag}_{name}_cert"]
            if name == "no_authority":
                ap = "n/a"
            elif np.all(np.isnan(ce)):
                ap = "refused"
            else:
                med = np.nanmedian(ce)
                ap = ("unlimited" if np.isinf(med) else f"{med:.3f}")
                if np.isnan(ce).any():
                    ap += f" ({np.mean(np.isnan(ce)):.2f} ref.)"
            print(f"  {nice:<26}{np.mean(r < 1):>9.3f}{cc:>17.3f}{ca:>17.3f}{ap:>16}")
            S["T3"][f"{tag}_{name}"] = dict(stable=float(np.mean(r < 1)),
                                            cascade_city_shock=float(cc),
                                            cascade_agent_shock=float(ca),
                                            approves=ap)
        ide = max(R[f"t3_{tag}_{n}_iderr"].max()
                  for n in ("no_authority", "no_effect", "no_sight"))
        print(f"  rho(K) = max(rho(P), rho(A)) in all three cut cases: "
              f"largest error {ide:.1e}")
        # condition: cascade in the city  <=>  agent network unstable (no-sight, agent shock)
        casc = R[f"t3_{tag}_no_sight_agent_cityT"] > 0.1
        print(f"  no-sight + agent-origin error: city cascades in {int(casc.sum())} "
              f"cities; of those, agent network unstable alone in "
              f"{int(np.sum(casc & (rA >= 1)))}; stable-alone cities that cascade: "
              f"{int(np.sum(casc & (rA < 1)))}")
        ns_c, ns_t = R[f"t3_{tag}_no_sight_cert"], R[f"t3_{tag}_no_sight_true"]
        okc = ~np.isnan(ns_c)
        if okc.any():
            print(f"  no-sight: true limit is the cap in "
                  f"{np.mean(ns_t[okc] >= GAMMA_CAP):.3f} of admitted cities, "
                  f"yet the one-shot code approves a median of only "
                  f"{np.median(ns_c[okc]):.3f} (below 1 in {np.mean(ns_c[okc] < 1):.3f})")
        S["T3"][f"{tag}_identity_err"] = float(ide)
        S["T3"][f"{tag}_agent_stable_frac"] = float(np.mean(rA < 1))
        S["T3"][f"{tag}_nosight_cascades"] = int(casc.sum())
        S["T3"][f"{tag}_nosight_cascades_with_stable_agents"] = int(np.sum(casc & (rA < 1)))

    # ---------------------------------------------------------------- T4
    print(f"\nT4  MORE BACKUP, LESS CHATTER  (random designs; scalar authority at "
          f"alpha_bar = {ALPHA_BAR})")
    print(f"  {'reading of safe authority':<40}{'more backup':>13}{'less chatter':>14}"
          f"{'both':>8}   violations / {B}")
    S["T4"] = {}
    for key, nice in (("true", "true limit (rho < 1)"),
                      ("best", "best certificate (rho < alpha_bar)"),
                      ("cert", "code, witness re-anchored (one-shot)"),
                      ("fixed", "code, witness fixed at the fallback")):
        vs = [_mono_viol(R[f"t4_base_{key}"], R[f"t4_{v}_{key}"])
              for v in ("more_backup", "less_chatter", "both")]
        print(f"  {nice:<40}{vs[0]:>13}{vs[1]:>14}{vs[2]:>8}")
        S["T4"][f"{key}_viol"] = vs
    for key, nice in (("cert", "re-anchored"), ("fixed", "fixed at fallback")):
        ref = np.mean(np.isnan(R[f"t4_base_{key}"]))
        ref2 = np.mean(np.isnan(R[f"t4_both_{key}"]))
        ok = ~np.isnan(R[f"t4_both_{key}"])
        ratio = (np.median(R[f"t4_both_{key}"][ok] / R["t4_both_true"][ok])
                 if ok.any() else float("nan"))
        fail = sum(int(np.sum(~R[f"t4_{v}_{key}_plug"]))
                   for v in ("base", "more_backup", "less_chatter", "both"))
        print(f"  witness {nice:<18}: refuses {ref:.3f} of base designs, "
              f"{ref2:.3f} after both changes; approved/true median {ratio:.3f}; "
              f"plug-back failures {fail} / {4*B}")
        S["T4"][f"{key}_refuse_base"] = float(ref)
        S["T4"][f"{key}_refuse_both"] = float(ref2)
        S["T4"][f"{key}_ratio"] = float(ratio)
        S["T4"][f"{key}_plug_fail"] = fail
    print(f"\n  joint LP with caps (m <= mu: backup available; z >= zeta: chatter "
          f"insisted on)")
    print(f"  {'witness':<28}{'refused':>8}{'value worsens':>15}{'total auth. falls':>19}"
          f"{'largest fall':>14}{'an agent loses':>16}")
    names = (("fixed", "fixed at fallback"), ("anchor", "re-anchored, one LP"),
             ("alt", "re-anchored + alternation"), ("warm", "+ inherited witness"),
             ("alt_auth", "max authority: alternation"),
             ("warm_auth", "max authority: + inherited"))
    for k, nice in names:
        g, ga, o = _z(R[f"lp4_{k}"]), _z(R[f"lp4_agent_{k}"]), _z(R[f"lp4_obj_{k}"])
        tot = ag = cmp_ = ob = 0
        drop = 0.0
        for p1 in range(len(MU)):
            for q1 in range(len(ZETA)):
                for p2 in range(p1, len(MU)):
                    for q2 in range(q1, len(ZETA)):
                        if (p1, q1) == (p2, q2):
                            continue
                        dlt = g[:, p1, q1] - g[:, p2, q2]
                        tot += int(np.sum(dlt > TOL_LP))
                        ob += int(np.sum(o[:, p2, q2] > o[:, p1, q1]
                                         + TOL_LP * np.maximum(1, np.abs(o[:, p1, q1]))))
                        drop = max(drop, float(dlt.max()))
                        ag += int(np.sum(np.any(
                            ga[:, p1, q1] > ga[:, p2, q2] + 1e-4, axis=1)))
                        cmp_ += len(g)
        refd = float(np.mean(np.isnan(R[f"lp4_{k}"])))
        print(f"  {nice:<28}{refd:>8.3f}{ob:>15}{tot:>19}{max(drop, 0):>14.3f}{ag:>16}")
        S["T4"][f"lp_{k}"] = dict(total_falls=tot, value_worsens=ob, agent_loses=ag,
                                  largest_drop=max(drop, 0), comparisons=cmp_,
                                  refused=refd)
    print(f"  (each row: {cmp_} ordered comparisons, tighter -> looser conditions)")
    for k, nice in (("alt", "re-anchored + alternation"),
                    ("warm_auth", "max authority + inherited witness")):
        print(f"  median total authority of {meta['n_a']}, {nice}  "
              f"(columns zeta = " + ", ".join(map(str, ZETA)) + ")")
        med = np.median(_z(R[f"lp4_{k}"]), axis=0)
        for p, mu in enumerate(MU):
            print("    mu=%.2f  " % mu + "  ".join(f"{x:6.2f}" for x in med[p]))
        S["T4"][f"lp_{k}_median_table"] = med.tolist()
    print("  at Week 4's own setting (mu = 1, zeta = 0), median over LP cities:")
    for k, nice in (("alt", "fallback anchor + alternation"),
                    ("warm", "+ inherited witness")):
        print(f"    {nice:<32} objective {np.nanmedian(R[f'lp4_obj_{k}'][:, -1, -1]):9.3f}"
              f"   total authority {np.nanmedian(R[f'lp4_{k}'][:, -1, -1]):.2f}")
        S["T4"][f"lp_{k}_week4_cell"] = [float(np.nanmedian(R[f"lp4_obj_{k}"][:, -1, -1])),
                                         float(np.nanmedian(R[f"lp4_{k}"][:, -1, -1]))]
    gain = R["lp4_obj_alt"][:, -1, -1] - R["lp4_obj_warm"][:, -1, -1]
    print(f"    inherited witness finds a better objective in "
          f"{int(np.sum(gain > 1e-6))} of {len(gain)} cities")
    S["T4"]["lp_warm_better_cities"] = [int(np.sum(gain > 1e-6)), int(len(gain))]
    ns = R["lp3_nosight"]
    print(f"  T3 follow-up, joint LP: no-sight city -> total authority median "
          f"{np.nanmedian(ns[:, 0]):.2f} (one LP), {np.nanmedian(ns[:, 1]):.2f} "
          f"(alternation) of {meta['n_a']}; no-effect city -> "
          f"{np.nanmedian(R['lp3_noeffect']):.2f} of {meta['n_a']}")
    S["T3"]["lp_nosight_median"] = [float(np.nanmedian(ns[:, 0])),
                                    float(np.nanmedian(ns[:, 1]))]
    S["T3"]["lp_noeffect_median"] = float(np.nanmedian(R["lp3_noeffect"]))
    n, bad = int(R["lp_plug_n"].sum()), int(R["lp_plug_bad"].sum())
    print(f"  plug-back, every LP design approved in T1 and T4: {bad} failures / {n} "
          f"(largest rho - alpha_bar: {R['lp_worst'].max():+.1e})")
    S["T4"]["lp_plug"] = dict(n=n, bad=bad, worst=float(R["lp_worst"].max()))
    return S


# ===========================================================================
def helper_edge_cases():
    """Two inputs on which the Week 4 helper week3_gamma_star misbehaves."""
    from week4_design import fallback_witness
    s = make_system(20260829)
    v = fallback_witness(s)
    out = {}
    s0 = copy.deepcopy(s)
    s0["C0"] = np.zeros_like(s["C0"])
    try:
        out["C0_zero"] = str(week3_gamma_star(s0, v, np.ones(s["n_p"]),
                                              np.zeros(s["n_e"])))
    except Exception as exc:                              # noqa: BLE001
        out["C0_zero"] = f"{type(exc).__name__}: {exc}"
    m0 = np.zeros(s["n_p"])
    z0 = np.zeros(s["n_e"])
    g = week3_gamma_star(s, v, m0, z0)
    K = assemble(s, m0, z0, np.zeros(s["n_a"]))
    out["m0_value"] = float(g)
    out["m0_worst_row_ratio_at_gamma0"] = float(np.max(K @ v / v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", type=int, default=None,
                    help="batched cities (default 2000 CPU / 100000 GPU)")
    ap.add_argument("--lp-cities", type=int, default=24)
    ap.add_argument("--n-p", type=int, default=24)
    ap.add_argument("--n-a", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--shard", type=str, default=None, help="i/k, e.g. 0/2")
    ap.add_argument("--merge", type=int, default=None, help="merge k shards")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.merge:
        parts = [np.load(args.out / f"shard_{i}.npz", allow_pickle=True)
                 for i in range(args.merge)]
        R = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files
             if k != "meta"}
        meta = json.loads(str(parts[0]["meta"]))
        meta["backend"] = " + ".join(json.loads(str(p["meta"]))["backend"]
                                     for p in parts)
        be = Backend(want_gpu=False)
    else:
        be = Backend(want_gpu=not args.cpu)
        n_city = args.cities or (200 if args.quick else
                                 (100000 if be.torch is not None else 2000))
        n_lp = 4 if args.quick else args.lp_cities
        seeds = args.seed + np.arange(n_city)
        lp_seeds = args.seed + 10_000_000 + np.arange(n_lp)
        if args.shard:
            i, k = map(int, args.shard.split("/"))
            seeds, lp_seeds = seeds[i::k], lp_seeds[i::k]
        meta = dict(backend=be.dev, n_p=args.n_p, n_a=args.n_a)
        t0 = time.time()
        R = {}
        step = 20000
        for s in range(0, len(seeds), step):
            part = batched_tests(be, seeds[s:s + step], args.n_p, args.n_a)
            for k_, v_ in part.items():
                R.setdefault(k_, []).append(v_)
        R = {k_: np.concatenate(v_) for k_, v_ in R.items()}
        t1 = time.time()
        R.update(lp_tests(lp_seeds, args.n_p, args.n_a))
        meta["seconds_batched"], meta["seconds_lp"] = t1 - t0, time.time() - t1
        if args.shard:
            np.savez_compressed(args.out / f"shard_{i}.npz", meta=json.dumps(meta), **R)
            print(f"shard {i}/{k}: {len(seeds)} cities + {len(lp_seeds)} LP cities on "
                  f"{be.dev} in {time.time()-t0:.0f}s")
            return

    t2 = t2_week1(be)
    S = report(R, t2, meta)
    S["helper_edge_cases"] = helper_edge_cases()
    print("\nEDGE CASES IN THE WEEK 4 HELPER week3_gamma_star")
    for k_, v_ in S["helper_edge_cases"].items():
        print(f"  {k_:<34}{v_}")
    S["meta"] = meta
    (args.out / "week8_extreme.json").write_text(json.dumps(S, indent=2, default=float))
    print(f"\nwritten to {args.out/'week8_extreme.json'}")


if __name__ == "__main__":
    main()
