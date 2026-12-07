# Week 7 — calibration experiments

Six experiments. Only E7.2 and E7.3 use the GPU.

```bash
./run_a6000.sh --quick                 # ~2 min, CPU, validates the harness
./run_a6000.sh                         # full run
CYCLES=50000 ./run_a6000.sh            # tighter Monte Carlo on E7.2
ONLY="E7.2 E7.3" ./run_a6000.sh        # GPU experiments only
python3 week7_calibration.py --all --cpu   # force CPU
```

Requires NumPy. PyTorch is optional — without it, E7.2/E7.3 fall back to NumPy
loops at reduced sizes and everything still runs.

## What each experiment establishes

| ID | Question | GPU |
|---|---|---|
| **E7.1** | What is the *exact* finite-sample level? (Not the rounded target.) | no |
| **E7.2** | Joint-marginal coverage over (D_cal, W_new) — statement **(b)** | yes |
| **E7.3** | Per-fit conditional coverage — statement **(c)**, and its *spread* | yes |
| **E7.4** | Does vertex domination imply interior domination? (No.) | no |
| **E7.5** | Are Λ_y and Λ_θ substitutes? (No — dropping either fails.) | no |
| **E7.6** | Conditional vs unconditional interior audit | no |

## Expected output (full size)

```
E7.1  q = 3988, exact per-cell 0.99700, simultaneous bound 0.90400
      (the rounded 0.90 target understates by 0.004)
E7.2  coverage 0.9269, Wilson [0.9216, 0.9318], above the 0.9040 bound
E7.3  mean 0.9277, sd 0.0061, 5-95 range [0.9175, 0.9367], 0.000 below bound
E7.4  vertices dominated, yet 99.9% of interior points violated; lifted: none
E7.5  full 0/96000 | no_theta 37792/96000 (0.3937) | no_y 22081/96000 (0.2300)
E7.6  vertex-event failure 0.0483; unconditional plain 0.0201, inflated 2.5e-4;
      conditional: zero violations, worst gap -0.01298; inflation absorbs 80x
```

## Two traps the code walks into on purpose

**E7.5 — the quasiconvex test field.** The first version used |tanh(3 y·w)| for
the design direction. That is maximised at the cell *vertices*, so the envelope
already captured it and dropping Λ_y cost nothing — the audit wrongly suggested
the design constant was optional. The released version uses a tent peaking in
the cell interior. Question Q11 asks you to reproduce the failure.

**E7.6 — the unconditioned audit.** Our first run reported the lifting
*violated*. It was not. An interior test can fail because the lifting is wrong,
or because calibration failed at its declared rate; the proposition is stated
**on** the calibration event, so an audit that does not condition measures both.
Conditioned properly: zero violations in every cell and stratum.

## Do not

- Do not report a single held-out coverage as evidence for the guarantee. That
  estimates one draw of statement (c), not (b), and bounds neither. E7.3 shows
  the spread you would be hiding.
- Do not replace the order-statistic rank with a quantile shortcut. The ceiling
  in q = ⌈(N+1)(1−δ/L)⌉ is what makes per-cell coverage exactly q/(N+1).
- Do not conclude from E7.2 exceeding its bound that the bound is loose and can
  be weakened. The gap is positive dependence across cells; it is a property of
  this generative model, not a theorem.
