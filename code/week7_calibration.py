#!/usr/bin/env python3
"""WEEK 7 --- Calibration: where the guarantee actually comes from.

Weeks 4-6 all assumed the envelope dominates the truth:  K_true <= Kbar.
Nothing has tested that, and nothing CAN test it from inside the model. This
week builds the estimation procedure, states precisely what its probability is
over, and runs the audits that catch the two ways it silently fails.

  E7.1  the exact finite-sample level (no randomness; arithmetic)
  E7.2  joint-marginal coverage  -- the object the audit estimates
  E7.3  per-fit conditional coverage -- the object it does NOT control
  E7.4  the (L3) counterexample, executable
  E7.5  product-cell lifting with analytic constants: full / no-y / no-theta
  E7.6  conditional vs unconditional interior audit (the E14 correction)

GPU: E7.2 and E7.3 are the expensive ones -- thousands of independent
calibrate-then-predict cycles, each a reduction over N replicates and L cells.
They are written as batched tensor ops and run on an A6000 in minutes. Torch is
optional; without it everything falls back to NumPy at reduced sizes.

    python week7_calibration.py --all                  # everything, full size
    python week7_calibration.py --only E7.2 E7.3       # the GPU ones
    python week7_calibration.py --all --quick          # ~2 min smoke test, CPU
    python week7_calibration.py --exercise
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict

import numpy as np

try:
    import torch
    HAVE_TORCH = True
except Exception:
    torch = None
    HAVE_TORCH = False

SEED = 20260829
DELTA = 0.10          # target familywise miss probability
N_CAL = 3999          # calibration replicates
L_CELLS = 32          # cells in the Bonferroni family


# ===========================================================================
def pick_device(min_free_gb=4.0, verbose=True):
    if not (HAVE_TORCH and torch.cuda.is_available()):
        if verbose:
            print("[gpu] no CUDA device; running on CPU (NumPy)")
        return None
    best, bi = -1, 0
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        if verbose:
            print(f"[gpu] cuda:{i} {torch.cuda.get_device_name(i)} "
                  f"free {free/2**30:.1f}/{total/2**30:.1f} GiB")
        if free / 2**30 > best:
            best, bi = free / 2**30, i
    if best < min_free_gb:
        print(f"[gpu] only {best:.1f} GiB free; falling back to CPU")
        return None
    print(f"[gpu] selected cuda:{bi}")
    return torch.device(f"cuda:{bi}")


# ===========================================================================
# E7.1 --- the exact finite-sample level
# ===========================================================================
def e71(n_cal=N_CAL, L=L_CELLS, delta=DELTA) -> Dict:
    """One-sided order statistic with Bonferroni allocation over L cells.

    Per cell we allocate delta/L and take the order statistic of rank

        q = ceil( (N+1) * (1 - delta/L) ).

    For exchangeable scores with strict exceedance, the probability that a
    fresh score falls at or below the q-th of N is exactly q/(N+1). Union over
    the L cells gives the simultaneous level. Note that it is NOT 1 - delta:
    the ceiling rounds in our favour, and reporting the rounded target instead
    of the achieved one understates the guarantee.
    """
    per = delta / L
    q = math.ceil((n_cal + 1) * (1 - per))
    abstain = q > n_cal
    per_cell = q / (n_cal + 1)
    simultaneous = 1.0 - L * (1.0 - per_cell)
    return dict(n_cal=n_cal, L=L, delta=delta, per_cell_level=per,
                order_index=q, abstain=abstain,
                exact_per_cell_coverage=per_cell,
                exact_simultaneous_bound=simultaneous,
                rounded_target=1.0 - delta,
                understatement=simultaneous - (1.0 - delta))


# ===========================================================================
# the model used by E7.2, E7.3, E7.6
# ===========================================================================
def score_batch(xp, n, L, rng_or_gen, device=None, dtype=None):
    """Draw n x L exchangeable nonconformity scores.

    One REPLICATE is an entire episode: a single latent draw from which every
    declared vertex is scored. Positive dependence across cells is deliberate
    -- it is what makes the union bound conservative in practice, and the
    audit should see it.
    """
    if xp is np:
        g = rng_or_gen
        common = g.standard_normal((n, 1))
        idio = g.standard_normal((n, L))
        return 0.55 * common + 0.85 * idio
    common = torch.randn((n, 1), generator=rng_or_gen, device=device, dtype=dtype)
    idio = torch.randn((n, L), generator=rng_or_gen, device=device, dtype=dtype)
    return 0.55 * common + 0.85 * idio


def e72(cycles=10000, n_cal=N_CAL, L=L_CELLS, delta=DELTA,
        device=None, chunk=None, quick=False) -> Dict:
    """JOINT-MARGINAL coverage: probability over (D_cal, W_new) jointly.

    Each cycle: draw a fresh calibration sample, fit the envelope (take the
    order statistic per cell), draw ONE fresh episode, check whether every cell
    is covered. The fraction of covered cycles estimates

        P_{D_cal, W_new}( all L cells covered )

    This is statement (b). It is the object the finite-library audit estimates,
    and the one that legitimises choosing a design AFTER calibration -- because
    the guarantee is already averaged over which calibration sample you got.
    """
    if quick:
        cycles, n_cal = 1200, 999
    info = e71(n_cal, L, delta)
    q = info["order_index"]
    t0 = time.perf_counter()

    if device is not None:
        gen = torch.Generator(device=device); gen.manual_seed(SEED)
        dt = torch.float32
        chunk = chunk or max(1, int(2.0e8 // (n_cal * L)))
        covered = 0; done = 0
        while done < cycles:
            b = min(chunk, cycles - done)
            s = score_batch(torch, b * n_cal, L, gen, device, dt).view(b, n_cal, L)
            thr = torch.kthvalue(s, q, dim=1).values            # (b, L)
            fresh = score_batch(torch, b, L, gen, device, dt)    # (b, L)
            covered += int((fresh <= thr).all(dim=1).sum().item())
            done += b
        rate = covered / cycles
    else:
        g = np.random.default_rng(SEED)
        covered = 0
        for _ in range(cycles):
            s = score_batch(np, n_cal, L, g)
            thr = np.sort(s, axis=0)[q - 1]
            fresh = score_batch(np, 1, L, g)[0]
            covered += int(np.all(fresh <= thr))
        rate = covered / cycles

    z = 1.959964
    d = 1 + z * z / cycles
    c = (rate + z * z / (2 * cycles)) / d
    h = z * math.sqrt(rate * (1 - rate) / cycles + z * z / (4 * cycles ** 2)) / d
    return dict(cycles=cycles, n_cal=n_cal, L=L, order_index=q,
                joint_marginal_coverage=rate,
                wilson_ci=[max(0.0, c - h), min(1.0, c + h)],
                exact_bound=info["exact_simultaneous_bound"],
                above_bound=rate >= info["exact_simultaneous_bound"],
                seconds=time.perf_counter() - t0,
                device=str(device) if device else "cpu")


def e73(fits=400, holdout=4000, n_cal=N_CAL, L=L_CELLS, delta=DELTA,
        device=None, quick=False) -> Dict:
    """PER-FIT CONDITIONAL coverage: P(covered | D_cal) for ONE fitted envelope.

    Statement (c). For each of `fits` calibration samples we estimate the
    conditional coverage of THAT envelope using `holdout` fresh episodes. The
    joint-marginal number of E7.2 is the MEAN of this distribution. Its spread
    is what (b) does not control -- and reporting a single held-out coverage
    from a single fitted envelope estimates one draw from this distribution,
    not the guarantee.
    """
    if quick:
        fits, holdout, n_cal = 60, 600, 999
    info = e71(n_cal, L, delta); q = info["order_index"]
    t0 = time.perf_counter()

    if device is not None:
        gen = torch.Generator(device=device); gen.manual_seed(SEED + 7)
        dt = torch.float32
        rates = []
        per = max(1, int(1.5e8 // (max(n_cal, holdout) * L)))
        done = 0
        while done < fits:
            b = min(per, fits - done)
            s = score_batch(torch, b * n_cal, L, gen, device, dt).view(b, n_cal, L)
            thr = torch.kthvalue(s, q, dim=1).values                 # (b, L)
            h = score_batch(torch, b * holdout, L, gen, device, dt).view(b, holdout, L)
            ok = (h <= thr.unsqueeze(1)).all(dim=2).to(dt).mean(dim=1)
            rates.extend(ok.cpu().tolist()); done += b
        rates = np.array(rates)
    else:
        g = np.random.default_rng(SEED + 7)
        rates = []
        for _ in range(fits):
            s = score_batch(np, n_cal, L, g)
            thr = np.sort(s, axis=0)[q - 1]
            h = score_batch(np, holdout, L, g)
            rates.append(float(np.all(h <= thr, axis=1).mean()))
        rates = np.array(rates)

    return dict(fits=fits, holdout=holdout, n_cal=n_cal,
                mean_conditional=float(rates.mean()),
                sd_conditional=float(rates.std(ddof=1)),
                q05=float(np.percentile(rates, 5)),
                q50=float(np.percentile(rates, 50)),
                q95=float(np.percentile(rates, 95)),
                frac_fits_below_bound=float(
                    (rates < info["exact_simultaneous_bound"]).mean()),
                exact_bound=info["exact_simultaneous_bound"],
                seconds=time.perf_counter() - t0,
                device=str(device) if device else "cpu")


# ===========================================================================
# E7.4 --- the (L3) counterexample, executable
# ===========================================================================
def e74(grid=2001) -> Dict:
    """Kbar == 0, K_true(theta) = 4 theta (1 - theta), theta in [0, 1].

    Both uncertainty VERTICES are dominated: K_true(0) = K_true(1) = 0 <= 0.
    The design-direction Lipschitz constant is Lambda_y = 0 -- the field does
    not depend on y at all. Yet domination fails in the interior.

    This is why Proposition (lifting) needs hypothesis (L3): affinity of the
    FITTED envelope in theta says nothing about the TRUE gain. Lemma (vertex)
    applies to the residual only when the residual is itself vertex-extremal.
    """
    th = np.linspace(0.0, 1.0, grid)
    k_true = 4 * th * (1 - th)
    k_bar = np.zeros_like(th)
    lam_theta = 4.0                      # sup |d/dtheta 4t(1-t)| on [0,1]
    diam = 1.0
    plain = k_true - k_bar
    lifted = k_true - (k_bar + lam_theta * diam)
    return dict(grid=grid,
                vertices_dominated=bool(k_true[0] <= 0 and k_true[-1] <= 0),
                lambda_y=0.0, lambda_theta=lam_theta, diam_theta=diam,
                worst_plain_violation=float(plain.max()),
                theta_at_worst=float(th[int(np.argmax(plain))]),
                plain_violation_rate=float((plain > 0).mean()),
                worst_lifted_violation=float(lifted.max()),
                lifted_violation_rate=float((lifted > 0).mean()),
                verdict=("vertex domination does NOT imply interior domination; "
                         "the theta-inflation repairs it"
                         if plain.max() > 0 >= lifted.max() else
                         "unexpected -- investigate"))


# ===========================================================================
# E7.5 --- product-cell lifting with analytic constants
# ===========================================================================
def e75(cells=24, tests=4000, n=4, dy=3, quick=False) -> Dict:
    """Audit the full inflation against dropping either constant.

    True field, chosen so BOTH constants are known analytically AND neither
    direction is vertex-extremal -- the whole point:

        K_true[r,s](y, th) = base + amp * tent_h(y.w - u_mid)
                                  + gain * 4 th (1 - th)

      tent_h(d) = max(0, 1 - |d| / h)   peaks in the cell INTERIOR, zero at
                                        the vertices, Lipschitz constant 1/h

      d/dy : |amp| * |w| / h   -> Lambda_y
      d/th : |gain| * 4        -> Lambda_theta

    If instead the y-term were |tanh(3 y.w)| -- maximised at the vertices --
    dropping Lambda_y would cost nothing, and the audit would wrongly suggest
    the design-direction constant is optional. Quasiconvex test fields hide
    exactly the failure you are trying to detect.

    Three arms: full inflation, y-only, theta-only. The point is that dropping
    EITHER produces violations -- the two directions are not substitutes.
    """
    if quick:
        cells, tests = 6, 800
    rng = np.random.default_rng(SEED + 11)
    out = {k: dict(viol=0, worst=-np.inf, tot=0)
           for k in ("full", "no_theta", "no_y")}
    for c in range(cells):
        r = np.random.default_rng(SEED + 97 * c)
        verts = r.random((dy + 1, dy))
        r_c = float(max(np.linalg.norm(verts[a] - verts[b])
                        for a in range(dy + 1) for b in range(dy + 1)))
        base = r.random((n, n)) * 0.30
        amp = r.random((n, n)) * 0.40
        gain = r.random((n, n)) * 0.25
        w = r.normal(size=dy)
        u_v = verts @ w
        u_mid = float(u_v.mean())                       # interior peak
        h = 0.35 * float(u_v.max() - u_v.min() + 1e-9)
        lam_y = amp * np.linalg.norm(w) / h              # analytic
        lam_th = gain * 4.0                              # analytic
        diam_th = 1.0

        def k_true(y, th):
            tent = max(0.0, 1.0 - abs(float(y @ w) - u_mid) / h)
            return base + amp * tent + gain * 4 * th * (1 - th)

        # envelope: biaffine through the (cell-vertex, theta-vertex) corners
        kv = np.stack([k_true(v, t) for v in verts for t in (0.0, 1.0)])
        k_bar = kv.max(axis=0)                           # dominates the corners

        for _ in range(tests):
            lam = r.dirichlet(np.ones(dy + 1))
            y = lam @ verts
            th = r.random()
            kt = k_true(y, th)
            for name, infl in (("full", lam_y * r_c + lam_th * diam_th),
                               ("no_theta", lam_y * r_c),
                               ("no_y", lam_th * diam_th)):
                gap = float(np.max(kt - (k_bar + infl)))
                d = out[name]
                d["tot"] += 1; d["viol"] += int(gap > 0)
                d["worst"] = max(d["worst"], gap)
    for k, d in out.items():
        d["rate"] = d["viol"] / max(d["tot"], 1)
        d["worst"] = float(d["worst"])
    out["verdict"] = ("both constants are required: dropping either produces "
                      "violations, the full inflation produces none"
                      if out["full"]["viol"] == 0 and out["no_theta"]["viol"] > 0
                      and out["no_y"]["viol"] > 0 else
                      "unexpected pattern -- read the numbers before concluding")
    return out


# ===========================================================================
# E7.6 --- conditional vs unconditional interior audit
# ===========================================================================
def e76(cells=8, per_stratum=800, n=4, dy=3, n_cal=1999, quick=False) -> Dict:
    """The correction that matters: condition on the calibration event.

    An interior test can fail for TWO reasons: the lifting argument is wrong,
    or the calibration event failed at its declared rate. The proposition is
    stated ON the calibration event, so an audit that does not condition is
    measuring the union of both and will report a violation that is not one.
    We record, for each test, whether the vertex bound held for that same
    latent draw, and report rates both ways.
    """
    if quick:
        cells, per_stratum, n_cal = 3, 150, 499
    strata = [0.1, 0.3, 0.5, 0.7, 0.9]
    rows = []
    for c in range(cells):
        r = np.random.default_rng(SEED + 977 * c)
        verts = r.random((dy + 1, dy))
        r_c = float(max(np.linalg.norm(verts[a] - verts[b])
                        for a in range(dy + 1) for b in range(dy + 1)))
        base = r.random((n, n)) * 0.35
        amp = r.random((n, n)) * 0.45
        w = r.normal(size=dy)
        noise = 0.04
        lam_y = amp * 3.0 * np.linalg.norm(w)

        def k_true(y, eps):
            return np.maximum(base + amp * abs(np.tanh(3.0 * (y @ w)))
                              + noise * eps, 0.0)

        L = n * n
        q = math.ceil((n_cal + 1) * (1 - DELTA / L))
        sc = np.stack([np.max([k_true(v, r.normal(size=(n, n))) for v in verts],
                              axis=0) for _ in range(n_cal)])
        cal = np.sort(sc, axis=0)[min(q, n_cal) - 1]
        centre = verts.mean(0)

        rec = dict(cell=c, r_c=r_c, strata={})
        for s in strata:
            tot = vfail = up = ui = ct = cp = ci = 0
            worst_c = -np.inf
            for _ in range(per_stratum):
                lw = r.dirichlet(np.ones(dy + 1))
                y = centre + (lw @ verts - centre) * float(s)
                eps = r.normal(size=(n, n))
                kt = k_true(y, eps)
                vtx_ok = all(np.all(k_true(v, eps) <= cal + 1e-12) for v in verts)
                gp = float(np.max(kt - cal))
                gi = float(np.max(kt - (cal + lam_y * r_c)))
                tot += 1; up += int(gp > 0); ui += int(gi > 0)
                if vtx_ok:
                    ct += 1; cp += int(gp > 0); ci += int(gi > 0)
                    worst_c = max(worst_c, gi)
                else:
                    vfail += 1
            rec["strata"][f"{s:.1f}"] = dict(
                tests=tot, vertex_fail_rate=vfail / tot,
                uncond_plain=up / tot, uncond_inflated=ui / tot,
                cond_tests=ct,
                cond_plain=(cp / ct if ct else None),
                cond_inflated=(ci / ct if ct else None),
                worst_cond_inflated=(float(worst_c) if ct else None))
        rows.append(rec)

    def agg(k):
        v = [d[k] for r in rows for d in r["strata"].values() if d[k] is not None]
        return float(np.mean(v)) if v else None
    worst = max(d["worst_cond_inflated"] for r in rows
                for d in r["strata"].values()
                if d["worst_cond_inflated"] is not None)
    ci_ = agg("cond_inflated"); up_ = agg("uncond_plain"); ui_ = agg("uncond_inflated")
    return dict(cells=len(rows),
                mean_vertex_fail_rate=agg("vertex_fail_rate"),
                uncond_plain_rate=up_, uncond_inflated_rate=ui_,
                cond_plain_rate=agg("cond_plain"), cond_inflated_rate=ci_,
                worst_cond_inflated_gap=float(worst),
                inflation_absorbs_factor=(up_ / ui_ if ui_ and ui_ > 0 else None),
                verdict=("lifting holds conditionally; unconditional violations "
                         "are calibration failing at its declared rate"
                         if worst <= 0 else
                         "lifting VIOLATED conditionally -- Lambda or the "
                         "partition is wrong"),
                rows=rows)


# ===========================================================================
EXERCISES = """
See week7.pdf for the full question set. Each question names the command that
answers it; run it and report the output you actually got, not the output in
the guide.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*",
                    choices=["E7.1", "E7.2", "E7.3", "E7.4", "E7.5", "E7.6"])
    ap.add_argument("--cycles", type=int, default=10000)
    ap.add_argument("--fits", type=int, default=400)
    ap.add_argument("--holdout", type=int, default=4000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--output", type=Path, default=Path("out/week7.json"))
    ap.add_argument("--exercise", action="store_true")
    args = ap.parse_args()
    if args.exercise:
        print(EXERCISES); return

    todo = args.only or ["E7.1", "E7.2", "E7.3", "E7.4", "E7.5", "E7.6"]
    dev = None if args.cpu else pick_device()
    res = {}
    print("=" * 74)

    if "E7.1" in todo:
        r = e71(); res["E7.1"] = r
        print(f"\nE7.1  exact finite-sample level")
        print(f"  N={r['n_cal']}  L={r['L']}  delta={r['delta']}  "
              f"per-cell={r['per_cell_level']:.6f}")
        print(f"  order index q = {r['order_index']}  (abstain: {r['abstain']})")
        print(f"  exact per-cell coverage   = {r['exact_per_cell_coverage']:.5f}")
        print(f"  exact simultaneous bound  = {r['exact_simultaneous_bound']:.5f}")
        print(f"  rounded target would say  = {r['rounded_target']:.5f}   "
              f"(understates by {r['understatement']:.5f})")

    if "E7.2" in todo:
        r = e72(args.cycles, device=dev, quick=args.quick); res["E7.2"] = r
        print(f"\nE7.2  joint-marginal coverage over (D_cal, W_new)   [{r['device']}]")
        print(f"  {r['cycles']} cycles, N={r['n_cal']}, L={r['L']}, q={r['order_index']}")
        print(f"  coverage = {r['joint_marginal_coverage']:.4f}  "
              f"Wilson {[round(x,4) for x in r['wilson_ci']]}")
        print(f"  exact bound {r['exact_bound']:.4f}   above bound: {r['above_bound']}"
              f"   ({r['seconds']:.1f}s)")

    if "E7.3" in todo:
        r = e73(args.fits, args.holdout, device=dev, quick=args.quick)
        res["E7.3"] = r
        print(f"\nE7.3  per-fit CONDITIONAL coverage   [{r['device']}]")
        print(f"  {r['fits']} fitted envelopes x {r['holdout']} held-out episodes")
        print(f"  mean {r['mean_conditional']:.4f}  sd {r['sd_conditional']:.4f}")
        print(f"  5th/50th/95th percentile: {r['q05']:.4f} / {r['q50']:.4f} / {r['q95']:.4f}")
        print(f"  fraction of fits BELOW the exact bound: "
              f"{r['frac_fits_below_bound']:.3f}   ({r['seconds']:.1f}s)")

    if "E7.4" in todo:
        r = e74(); res["E7.4"] = r
        print(f"\nE7.4  the (L3) counterexample")
        print(f"  both theta-vertices dominated : {r['vertices_dominated']}")
        print(f"  Lambda_y = {r['lambda_y']}   (field does not depend on y)")
        print(f"  plain   : worst violation {r['worst_plain_violation']:+.4f} "
              f"at theta={r['theta_at_worst']:.3f}, rate {r['plain_violation_rate']:.3f}")
        print(f"  lifted  : worst violation {r['worst_lifted_violation']:+.4f}, "
              f"rate {r['lifted_violation_rate']:.3f}")
        print(f"  -> {r['verdict']}")

    if "E7.5" in todo:
        r = e75(quick=args.quick); res["E7.5"] = r
        print(f"\nE7.5  product-cell lifting, analytic constants")
        for k in ("full", "no_theta", "no_y"):
            d = r[k]
            print(f"  {k:9s}: violations {d['viol']:>6}/{d['tot']:<6} "
                  f"rate {d['rate']:.4f}   worst {d['worst']:+.4e}")
        print(f"  -> {r['verdict']}")

    if "E7.6" in todo:
        r = e76(quick=args.quick); res["E7.6"] = r
        print(f"\nE7.6  conditional vs unconditional interior audit")
        print(f"  vertex-event failure rate      {r['mean_vertex_fail_rate']:.4f}")
        print(f"  UNconditional  plain {r['uncond_plain_rate']:.4f}   "
              f"inflated {r['uncond_inflated_rate']:.6f}")
        print(f"  CONDITIONAL    plain {r['cond_plain_rate']:.6f}   "
              f"inflated {r['cond_inflated_rate']:.6f}")
        print(f"  worst conditional inflated gap {r['worst_cond_inflated_gap']:+.5f}")
        if r["inflation_absorbs_factor"]:
            print(f"  inflation absorbs calibration misses: "
                  f"{r['inflation_absorbs_factor']:.0f}x fewer violations")
        print(f"  -> {r['verdict']}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        {k: ({kk: vv for kk, vv in v.items() if kk != "rows"}
             if isinstance(v, dict) else v) for k, v in res.items()},
        indent=2, default=str))
    print(f"\nwritten to {args.output}")


if __name__ == "__main__":
    main()
