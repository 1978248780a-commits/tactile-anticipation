# How Much Warning Does Touch Give?

**Measuring the Anticipation Horizon of Tactile Slip Prediction**

Zehao Ma, Shuanglin Li, Shuquan Ye — Shenzhen Loop Area Institute

---

Predictive tactile world models assume touch can forewarn a failed grasp. We measured how much
warning it actually gives.

> **Tactile slip is predictable about 42 ms ahead.** AUC ≥ 0.8 out to 42 ms; 0.68 by 58 ms.
> That is enough for one reflex loop, not enough to plan on.

**Project page:** https://1978248780a.github.io/tactile-anticipation/

---

## Key results

| Measurement | Result |
|---|---|
| Anticipation horizon for load-induced slip | **≈ 42 ms** (AUC ≥ 0.8) |
| Frame-index-only control (excludes time confound) | AUC = 0.49–0.50 — no information |
| Model prediction vs. two stacked frames | 0.605 vs. **0.602** balanced accuracy |
| Event re-weighting: under-prediction | 0.165 → 1.375 (repaired) |
| Event re-weighting: control accuracy | 0.576 → 0.562 (not improved) |
| Contact coverage (4 geometries) | 1 of 4 actually sensed (13.4% vs 0–0.2%) |

## Why it matters

The horizon is a **physical bound**, not a capacity bound. It explains three results that
otherwise read as unrelated pathologies of world models:

1. **MSE predictors reproduce only 10–15% of the transition** — a 42 ms window permits little more.
2. **Event re-weighting fixes prediction and not control** — the information to act earlier does
   not exist to be weighted toward.
3. **A world model adds nothing over two stacked frames** when the decision is settled by the
   current contact state.

Constructive implication: tactile prediction should be **action-conditioned** — forecasting the
consequence of one's own motion, which is known now and can be extrapolated arbitrarily far —
rather than event-anticipating.

## Datasets

| Set | Trials | Composition | Sampling |
|---|---|---|---|
| Standard | 1203 lifted | 476 held / 727 slipped | 8 frames |
| High-rate | 700 lifted | 186 held / 514 slipped | 127 frames @ 4.2 ms |

Both generated in TACTO + PyBullet with a parallel-jaw gripper.

## Repository layout

```
paper/       main.tex, refs.bib, compiled PDF, figures
code/        collection, horizon measurement, ablations
docs/        experiment log, submission notes
```

## Reproducing the horizon measurement

```bash
# 1. collect high-rate data (~35 min)
python code/collect_highrate.py --n_samples 700 --out_dir data/highrate \
    --objects cube p_A q_A \
    --lift_end 300 --sample_start 450 --perturb_start 450 --end_step 700

# 2. measure the horizon
python code/horizon_test.py --dir data/highrate --n_comp 20
```

> **Do not shrink `--lift_end`, `--sample_start`, or raise `--lift_dz`.** A faster lift drops the
> object during lifting, so the "slip" events are drops rather than load-induced slips. This
> artifact cost us one full collection round.

## Three things that will silently ruin a tactile dataset

1. **Lifting too fast.** 86% of "slips" became lift-phase drops in our first attempt.
2. **Ignoring IK tracking lag.** The arm keeps rising after the lift command ends, so the height
   peak lands inside the sampling window and onset detection collapses to frame 1.
3. **Not checking contact coverage.** A grasp can succeed mechanically while the sensor records
   nothing. `code/measure_contact.py` reports the fraction of tactile pixels in contact.

## Limitations

Simulation only; the 42 ms figure must be confirmed on hardware. One task family
(grasp–slip) with a parallel jaw. The horizon depends on loading rate and is not a universal
constant. Long-horizon estimates (Δ ≥ 14 steps) rest on a shrinking, late-slipping subsample.
Only one geometry passed contact-coverage verification.

## Citation

```bibtex
@article{ma2026warning,
  title   = {How Much Warning Does Touch Give? Measuring the
             Anticipation Horizon of Tactile Slip Prediction},
  author  = {Ma, Zehao and Li, Shuanglin and Ye, Shuquan},
  journal = {arXiv preprint},
  year    = {2026}
}
```
