"""Low-prevalence Hemisphere experiment: structured vs. factorized PG-LSGP.

Reproduces the paper's low-prevalence synthetic comparison: 36 cohorts crossing six cohort sizes
with six numbers of surveys per patient, at about 4% event prevalence (``gamma = 12``,
``delta = 0.757``). Each cohort is fit with both variational families across several restarts;
the restart with the highest validation log-likelihood is kept.

Fits are cached as JSON under ``results_dir``, so a sweep can be interrupted and resumed, and run
in parallel by calling ``run_grid`` from several processes on disjoint ``cohort_sizes`` or
``surveys``. From the command line::

    python hemisphere_experiment.py --results results          # the full grid (GPU recommended)
    python hemisphere_experiment.py --results results --quick  # 2 cohorts, shorter fits
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import jax.random as jr
import numpyro.distributions.constraints as C

from hemisphere import generate_hemisphere, split_and_scale
from lsgp import (AmortizedZPosterior, ConstantMean, DecoupledPolyaGammaLSGP, DeepSet,
                  InducingPoints, SparsePolyaGammaLSGP, kernel_initialization)
from metrics import is_collapsed, log_likelihood, mods, per_patient_ap, recovery

# The paper's grid and settings.
COHORT_SIZES = (10, 28, 46, 64, 82, 100)
SURVEYS_PER_PATIENT = (36, 59, 82, 105, 128, 150)
STEEPNESS, OFFSET = 12.0, 0.757
RESTARTS = (0, 1, 2, 3, 4)
NUM_STEPS = 6000
CODE_DRAWS = 64            # J for the factorized q(U)
NUM_INDUCING = 100
LEARNING_RATE = 1e-2
NUM_CODE_SAMPLES = 3       # Monte Carlo code samples per step (structured model)
NUM_CAVI_STEPS = 15
VARIANTS = ("structured", "factorized")


def cohort(n, rows):
    """The ``(data, splits)`` of one cohort (identical to the paper's)."""
    data = generate_hemisphere(n, rows, STEEPNESS, OFFSET, seed=0)
    return data, split_and_scale(data, train_frac=0.5)


def build_model(variant, n_patients, input_dim=2, seed=0, code_draws=CODE_DRAWS):
    """The paper's PG-LSGP: linear ``K^x`` x ARD ``K^z`` with a 1-D code, 100 inducing points
    (x-block in ``[0, 1]``), an amortized DeepSet code posterior and a constant mean warm-started
    to the base-rate logit. ``variant`` is ``"structured"`` (``q(U | Z)``) or ``"factorized"``
    (closed-form ``q(U)`` over ``code_draws`` code draws)."""
    kernel = kernel_initialization("linear_x", "ard_z", input_dim, 1, key=jr.PRNGKey(seed))
    common = dict(
        total_num_patients=n_patients, seed=seed, mean_fn=ConstantMean(),
        q_z=AmortizedZPosterior(lambda i, o, k: DeepSet(i, 64, 2, o, k), center_inputs=True))
    inducing = InducingPoints(NUM_INDUCING, x_constraint=C.unit_interval)
    if variant == "structured":
        return SparsePolyaGammaLSGP(kernel, inducing, **common)
    return DecoupledPolyaGammaLSGP(kernel, inducing, q_u_cavi_samples=code_draws, **common)


def fit_model(model, X, y, seed=0, num_steps=NUM_STEPS, progress_bar=True):
    """Fit with the paper's optimizer settings. Returns the per-step losses."""
    return np.asarray(model.fit(
        jr.PRNGKey(seed), X, y, learning_rate=LEARNING_RATE, num_steps=num_steps,
        num_mc_samples=NUM_CODE_SAMPLES, num_cavi_steps=NUM_CAVI_STEPS,
        progress_bar=progress_bar))


def fit_one(n, rows, variant, seed, *, num_steps=NUM_STEPS, code_draws=CODE_DRAWS):
    """Fit one model on one cohort and evaluate it. Returns a JSON-serializable record."""
    data, sp = cohort(n, rows)
    model = build_model(variant, n, seed=seed, code_draws=code_draws)
    t0 = time.time()
    losses = fit_model(model, *sp["train"], seed=seed, num_steps=num_steps)
    (Xva, yva), (Xte, yte) = sp["val"], sp["test"]
    val_logits = model.predictive_logits(jr.PRNGKey(seed + 2), Xva)
    test_logits = model.predictive_logits(jr.PRNGKey(seed + 1), Xte)
    prob = model.proba_from_logits(test_logits)
    A = np.asarray(model.compute_adjacency_matrix(jr.PRNGKey(seed + 3)))
    Xtr, ytr = sp["train"]
    ytr, ptr = ytr.to_numpy(), Xtr["ppt_id"].to_numpy()
    yte, pte = yte.to_numpy(), Xte["ppt_id"].to_numpy()
    train_pos = np.bincount(ptr, weights=ytr, minlength=n) > 0
    ap = per_patient_ap(yte, prob, pte)
    patients = [dict(pid=int(p), ap=ap.get(int(p)), n_pos=int(yte[pte == p].sum()),
                     sre_in_train=bool(train_pos[p])) for p in np.unique(pte)]
    return dict(
        N=n, rows=rows, variant=variant, seed=seed, num_steps=num_steps, steps_run=len(losses),
        code_draws=code_draws if variant == "factorized" else None,
        val_ll=log_likelihood(model.row_log_likelihood_from_logits(val_logits, yva)),
        test_ll=log_likelihood(model.row_log_likelihood_from_logits(test_logits, yte)),
        per_patient_ap=float(np.mean(list(ap.values()))) if ap else float("nan"),
        mods=mods(A), collapsed=bool(is_collapsed(A)), recovery=recovery(A, data["normals"]),
        has_no_train_positive=bool((~train_pos).any()),
        recovery_no_train_positive=(recovery(A, data["normals"], rows=~train_pos)
                                    if (~train_pos).any() else float("nan")),
        patients=patients, final_loss=float(np.mean(losses[-50:])),
        seconds=round(time.time() - t0, 1))


def _path(results_dir, n, rows, variant, seed, num_steps, code_draws):
    """Cache file of one fit; the fit settings are part of the name, so fits made with different
    settings never stand in for one another."""
    j = f"_J{code_draws}" if variant == "factorized" else ""
    return os.path.join(results_dir,
                        f"N{n}_rows{rows}_{variant}_seed{seed}_steps{num_steps}{j}.json")


def _json_safe(x):
    """Replace non-finite floats by ``None`` so the cache is standard JSON."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_json_safe(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def run_grid(results_dir, cohort_sizes=COHORT_SIZES, surveys=SURVEYS_PER_PATIENT,
             variants=VARIANTS, restarts=RESTARTS, num_steps=NUM_STEPS, code_draws=CODE_DRAWS,
             verbose=True):
    """Fit every (cohort, variant, restart) not already cached under ``results_dir`` with these
    settings."""
    os.makedirs(results_dir, exist_ok=True)
    path = lambda n, r, v, s: _path(results_dir, n, r, v, s, num_steps, code_draws)
    todo = [(n, r, v, s) for n in cohort_sizes for r in surveys for v in variants for s in restarts
            if not os.path.exists(path(n, r, v, s))]
    for i, (n, r, v, s) in enumerate(todo, 1):
        rec = fit_one(n, r, v, s, num_steps=num_steps, code_draws=code_draws)
        # Write to a temporary file and rename it, so an interrupted sweep never leaves a
        # truncated file that would count as done.
        tmp = path(n, r, v, s) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(_json_safe(rec), f)
        os.replace(tmp, path(n, r, v, s))
        if rec["steps_run"] < num_steps:
            print(f"  warning: stopped early at step {rec['steps_run']}; excluded from results")
        if verbose:
            print(f"[{i}/{len(todo)}] N={n} rows={r} {v} seed={s}: MODS {rec['mods']:.2f}  "
                  f"recovery {rec['recovery']:.2f}  per-patient AP {rec['per_patient_ap']:.2f}  "
                  f"({rec['seconds']:.0f}s)", flush=True)


def load_results(results_dir, num_steps=NUM_STEPS, code_draws=CODE_DRAWS):
    """The cached fit records made with these settings (``code_draws`` applies to the
    factorized fits only). Fits that stopped early (non-finite steps) are left out."""
    out = []
    for f in sorted(os.listdir(results_dir)):
        if not f.endswith(".json"):
            continue
        with open(os.path.join(results_dir, f)) as fh:
            r = json.load(fh)
        if r["num_steps"] != num_steps or (r["variant"] == "factorized"
                                           and r["code_draws"] != code_draws):
            continue
        if r.get("steps_run", num_steps) < num_steps:
            print(f"skipping {f}: stopped early at step {r['steps_run']}")
            continue
        out.append(r)
    return out


def _num(x):
    """A record's number, with ``None`` (a non-finite value in the cache) read as NaN."""
    return float("nan") if x is None else float(x)


def select_restarts(records):
    """Per (cohort, variant), the restart with the highest validation log-likelihood (a NaN
    validation log-likelihood ranks last)."""
    best = {}
    for r in records:
        key = (r["N"], r["rows"], r["variant"])
        score = _num(r["val_ll"])
        score = -np.inf if np.isnan(score) else score
        if key not in best or score > best[key][0]:
            best[key] = (score, r)
    return {k: r for k, (_, r) in best.items()}


def summarize(selected):
    """The numbers the paper reports, from the selected restarts.

    As in the paper, mean recovery averages every selected fit's recovery, including fits whose
    similarity has collapsed (where it is not meaningful); only an undefined recovery (an exactly
    constant similarity) is counted as 0.
    """
    cohorts = sorted({(n, r) for n, r, _ in selected})
    both = [(n, r) for n, r in cohorts
            if (n, r, "structured") in selected and (n, r, "factorized") in selected]
    pc = {v: [selected[(n, r, v)]["collapsed"] for n, r in both] for v in VARIANTS}
    out = dict(cohorts=len(both),
               collapsed={v: int(np.sum(pc[v])) for v in VARIANTS},
               structured_escapes=int(np.sum([f and not s for s, f in zip(pc["structured"],
                                                                            pc["factorized"])])),
               factorized_escapes=int(np.sum([s and not f for s, f in zip(pc["structured"],
                                                                            pc["factorized"])])))
    for v in VARIANTS:
        # Undefined recovery (a constant learned similarity) counts as 0.
        rec = [_num(selected[(n, r, v)]["recovery"]) for n, r in both]
        out[f"recovery_{v}"] = float(np.mean(np.nan_to_num(rec, nan=0.0)))
        # Cohorts with no patient lacking a training-window positive have no such pairs.
        sub = [_num(selected[(n, r, v)]["recovery_no_train_positive"]) for n, r in both
               if selected[(n, r, v)]["has_no_train_positive"]]
        out[f"recovery_no_train_positive_{v}"] = float(np.mean(np.nan_to_num(sub, nan=0.0)))
    # First-event patients: no training-window positive, at least one test positive, AP defined.
    diffs = []
    for n, r in both:
        s = {p["pid"]: p for p in selected[(n, r, "structured")]["patients"]}
        f = {p["pid"]: p for p in selected[(n, r, "factorized")]["patients"]}
        for pid, ps in s.items():
            pf = f.get(pid)
            if (pf and not ps["sre_in_train"] and ps["n_pos"] > 0
                    and ps["ap"] is not None and pf["ap"] is not None):
                diffs.append(ps["ap"] - pf["ap"])
    diffs = np.asarray(diffs)
    out["first_event_n"] = int(len(diffs))
    out["first_event_ap_gain"] = float(diffs.mean()) if len(diffs) else float("nan")
    out["first_event_ap_gain_se"] = (float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
                                     if len(diffs) > 1 else float("nan"))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    p.add_argument("--quick", action="store_true",
                   help="2 cohorts x 1 restart x 1,500 steps, J = 8 (a check, not the paper's "
                        "settings; tens of minutes on a CPU)")
    a = p.parse_args()
    settings = dict(num_steps=1500, code_draws=8) if a.quick else {}
    if a.quick:
        run_grid(a.results, cohort_sizes=(28, 46), surveys=(59,), restarts=(0,), **settings)
    else:
        run_grid(a.results)
    print(json.dumps(summarize(select_restarts(load_results(a.results, **settings))), indent=2))
