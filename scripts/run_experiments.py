"""Run the spectral-vs-physics experiments and write results/results.json and results/REPORT.md."""
import json, pathlib, time
import numpy as np
from multing.physics import *
from multing.analysis import *
from multing.ic import initial_cloud, hubble_diag
from multing.runs import run
from multing.spectral import *

OUT = pathlib.Path(__file__).resolve().parents[1] / "results"; OUT.mkdir(exist_ok=True)
LAW = Law(1.4233e10, 7.7443e17); M0 = m0_from_gas_fraction()
NEWT = Law(0.0, 0.0)
H_GYR = lambda kms: kms * 1e3 / MPC_M * GYR_S
res = {}

def case(seed, n=120):
    x, v, m, p = initial_cloud(n=n, seed=seed)
    return x, v, m, p, q_of(p, LAW)

# ---- 1. rotation vs perturbation floor ---------------------------------------------------
t0 = time.time()
rows_out = {"cartesian": [], "scalar": [], "floor_scalar": [], "floor_cartesian": []}
for seed in (1, 2, 3):
    x, v, m, p, q = case(seed)
    for name, enc in (("cartesian", encode_cartesian), ("scalar", encode_scalar)):
        rows = enc(x, v, m, p, M0); base = arrowspace_readout(rows)[0]
        rng = np.random.default_rng(seed)
        rows_out["floor_" + name] += [spearman(base, arrowspace_readout(rows + 1e-12 * rng.normal(size=rows.shape))[0]) for _ in range(6)]
        for k in range(8):
            R = random_rotation(np.random.default_rng(100 * seed + k))
            rows_out[name].append(spearman(base, arrowspace_readout(enc(x @ R.T, v @ R.T, m, p, M0))[0]))
res["rotation"] = {k: dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)), n=len(v)) for k, v in rows_out.items()}

# ---- 2. encoding redundancy ---------------------------------------------------------------
x, v, m, p, q = case(1)
res["redundancy"] = dict(
    spearman_mass_radius=spearman(m, p.r), spearman_mass_k=spearman(m, p.k),
    initial_pair_net_signs=pair_sign_fractions(x, m, q, LAW),
    initial_global_budget={k: float(val) for k, val in global_budget(x, m, q, LAW).items()})

# ---- 3. dilation: spectral readout vs exact cancellation, held-out clouds -------------------
scales = np.geomspace(0.5, 6.0, 12)
recs = []
for seed in range(1, 9):
    x, v, m, p, q = case(seed, n=100)
    for s in scales:
        xs = dilate(x, s); vs = v * 1.0   # velocities unchanged: this is a configuration scan, not a trajectory
        C = node_cancellation(xs, m, q, LAW)
        rows = encode_scalar(xs, vs, m, p, M0)
        lam, ev, _ = arrowspace_readout(rows)
        nn1 = nn_distances(xs, 1)[:, 0]
        recs.append(dict(seed=seed, s=float(s), C=C, lam=lam, nn1=nn1, mass=m, rr=np.linalg.norm(xs - xs.mean(0), axis=1)))
def avg_sp(key_a, key_b, seeds):
    return float(np.nanmean([spearman(r[key_a], r[key_b]) for r in recs if r["seed"] in seeds]))
held = set(range(5, 9)); train = set(range(1, 5))
# within-configuration ranking of nodes by cancellation
res["dilation_within_cloud"] = {k: dict(train=avg_sp(k, "C", train), heldout=avg_sp(k, "C", held)) for k in ("lam", "nn1", "mass", "rr")}
# linear held-out predictor of C_i: baselines vs baselines + lambda
def feats(rs, use_lam):
    cols = [np.concatenate([r["nn1"] for r in rs]), np.concatenate([r["mass"] for r in rs]), np.concatenate([r["rr"] for r in rs])]
    cols += [c**2 for c in cols[:1]]
    if use_lam: cols.append(np.concatenate([r["lam"] for r in rs]))
    X = np.column_stack(cols); X = np.column_stack([np.ones(len(X)), X]); return X
def r2(use_lam):
    tr = [r for r in recs if r["seed"] in train]; te = [r for r in recs if r["seed"] in held]
    Xa, Xb = feats(tr, use_lam), feats(te, use_lam)
    ya, yb = np.concatenate([r["C"] for r in tr]), np.concatenate([r["C"] for r in te])
    mu, sd = Xa[:, 1:].mean(0), Xa[:, 1:].std(0) + 1e-12
    Xa[:, 1:] = (Xa[:, 1:] - mu) / sd; Xb[:, 1:] = (Xb[:, 1:] - mu) / sd
    w = np.linalg.solve(Xa.T @ Xa + 1e-6 * np.eye(Xa.shape[1]), Xa.T @ ya)
    pred = Xb @ w
    return float(1 - ((yb - pred) ** 2).sum() / ((yb - yb.mean()) ** 2).sum())
res["dilation_heldout_R2"] = dict(baselines_only=r2(False), baselines_plus_lambda=r2(True))
# across-scale: does mean lambda follow global cancellation as the cloud is dilated?
across = []
for seed in range(1, 9):
    rs = sorted([r for r in recs if r["seed"] == seed], key=lambda r: r["s"])
    across.append(dict(seed=seed,
        sp_meanlam_vs_C=spearman([r["lam"].mean() for r in rs], [r["C"].mean() for r in rs]),
        sp_meannn_vs_C=spearman([r["nn1"].mean() for r in rs], [r["C"].mean() for r in rs])))
res["dilation_across_scale"] = across
res["dilation_C_range"] = dict(min=float(min(r["C"].min() for r in recs)), max=float(max(r["C"].max() for r in recs)))

# ---- 4. time series: MULTING vs Newtonian vs ballistic -------------------------------------
x, v, m, p, q = case(1)
dt, T, every = 0.005, 8.0, 80
runs = {"multing": run(LAW, x.copy(), v.copy(), m, q, dt, T, every),
        "newtonian": run(NEWT, x.copy(), v.copy(), m, np.zeros_like(q), dt, T, every),
        "ballistic": run(LAW, x.copy(), v.copy(), m, q, dt, T, every, ballistic=True)}
ts = {}
for name, r in runs.items():
    lawn = LAW if name != "newtonian" else NEWT
    qn = q if name != "newtonian" else np.zeros_like(q)
    series = []
    for t, xx, vv in zip(r["t"], r["x"], r["v"]):
        lam, ev, _ = arrowspace_readout(encode_scalar(xx, vv, m, p, M0))
        H, s_rms = hubble_diag(xx, vv, m)
        gb = global_budget(xx, m, q, LAW)         # tier budget evaluated on the configuration (hypothetical for control runs)
        series.append(dict(t=float(t), lam_mean=float(lam.mean()), lam_std=float(lam.std()), ev_mean=float(ev.mean()),
                           H_kmsMpc=float(H / H_GYR(1.0)), rms=float(s_rms), cancellation=float(gb["cancellation"]),
                           attractive_pairs=pair_sign_fractions(xx, m, q, LAW)["attractive"],
                           dmin=float(np.sort(nn_distances(xx, 1)[:, 0])[0])))
    ts[name] = series
def col(n, k): return [r[k] for r in ts[n]]
res["timeseries"] = ts
res["timeseries_corr"] = {n: {k: spearman(col(n, "lam_mean"), col(n, k)) for k in ("rms", "cancellation", "H_kmsMpc", "attractive_pairs")} for n in ts}
res["timeseries_divergence"] = dict(
    rms_multing_minus_ballistic_last=ts["multing"][-1]["rms"] - ts["ballistic"][-1]["rms"],
    lam_mean_multing_minus_ballistic_last=ts["multing"][-1]["lam_mean"] - ts["ballistic"][-1]["lam_mean"])
# energy drift in the MULTING run
def E(xx, vv):
    com = (m[:, None] * vv).sum(0) / m.sum()
    return 0.5 * (m * ((vv - com) ** 2).sum(1)).sum() + potential(xx, m, q, LAW)
E0, E1 = E(runs["multing"]["x"][0], runs["multing"]["v"][0]), E(runs["multing"]["x"][-1], runs["multing"]["v"][-1])
res["multing_energy_relative_drift"] = float(abs(E1 - E0) / abs(E0))

# ---- 5. probe response (tidal) ----------------------------------------------------------------
x, v, m, p, q = case(2, n=60); com = x.mean(0)
probe_rows = []
for qm_label, qm in (("q/m=0", 0.0), ("typical", float(q.mean() / m.mean())), ("x3", 3 * float(q.mean() / m.mean()))):
    for lab, law in (("multing", LAW), ("newtonian", NEWT)):
        stretch, trace = [], []
        for k in range(10):
            xp = com + np.random.default_rng(k).normal(0, 60, 3)
            J = probe_jacobian_analytic(xp, qm, M0, x, m, q, law)
            a, b = tidal_stretch(J); stretch.append(a); trace.append(b)
        probe_rows.append(dict(probe=qm_label, law=lab, mean_max_stretch_per_Gyr2=float(np.mean(stretch)), mean_trace=float(np.mean(trace))))
res["probe_response"] = probe_rows
res["runtime_s"] = time.time() - t0

(OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
R = res
rep = [
 "# MULTING spectral-check results", "",
 "Generated by `scripts/run_experiments.py`. Synthetic 100-120-node clouds, paper couplings (Table 2, H0 anchor 73.04), fixed ArrowSpace parameters "
 f"{DEFAULT_PARAMS}. Not a fit to data.", "",
 "## 1. Rotation vs perturbation floor (rank correlation of per-node lambda)", "",
 "| Quantity | mean | min | max | n |", "|---|---|---|---|---|"]
for k, d in R["rotation"].items(): rep.append(f"| {k} | {d['mean']:.3f} | {d['min']:.3f} | {d['max']:.3f} | {d['n']} |")
rep += ["", "floor_* = 1e-12 input noise, no rotation. A rotation result is only meaningful relative to this floor.", "",
 "## 2. Encoding redundancy and initial network", "",
 f"- Spearman(mass, radius) = {R['redundancy']['spearman_mass_radius']:.3f}; Spearman(mass, thermal energy) = {R['redundancy']['spearman_mass_k']:.3f}",
 f"- Initial pair signs: {R['redundancy']['initial_pair_net_signs']}",
 f"- Initial global tier budget: {R['redundancy']['initial_global_budget']}", "",
 "## 3. Dilation scan: can lambda identify nodes with strong within-pair cancellation?", "",
 f"Range of exact node cancellation C_i over the scan: {R['dilation_C_range']['min']:.3f} to {R['dilation_C_range']['max']:.3f}.", "",
 "Mean within-configuration Spearman with C_i (train clouds 1-4, held-out clouds 5-8):", "",
 "| Predictor | train | held-out |", "|---|---|---|"]
for k, d in R["dilation_within_cloud"].items(): rep.append(f"| {k} | {d['train']:.3f} | {d['heldout']:.3f} |")
rep += ["", f"Held-out R^2 for C_i, linear model: baselines only (nn distance, nn^2, mass, radius) = {R['dilation_heldout_R2']['baselines_only']:.3f}; baselines + lambda = {R['dilation_heldout_R2']['baselines_plus_lambda']:.3f}.", "",
 "Across scale (mean lambda vs mean C_i over the 12 dilations), per cloud:", "", "| seed | Spearman(lambda, C) | Spearman(nn1, C) |", "|---|---|---|"]
for a in R["dilation_across_scale"]: rep.append(f"| {a['seed']} | {a['sp_meanlam_vs_C']:.3f} | {a['sp_meannn_vs_C']:.3f} |")
rep += ["", "## 4. Time series (8 Gyr): lambda against physical series", "", "Spearman of mean lambda(t) with each series:", "", "| run | rms radius | cancellation | H | attractive-pair fraction |", "|---|---|---|---|---|"]
for n, d in R["timeseries_corr"].items(): rep.append(f"| {n} | {d['rms']:.3f} | {d['cancellation']:.3f} | {d['H_kmsMpc']:.3f} | {d['attractive_pairs']:.3f} |")
rep += ["", f"MULTING minus ballistic at 8 Gyr: rms radius {R['timeseries_divergence']['rms_multing_minus_ballistic_last']:.1f} Mpc, mean lambda {R['timeseries_divergence']['lam_mean_multing_minus_ballistic_last']:.4f}.",
 f"MULTING relative energy drift over the run: {R['multing_energy_relative_drift']:.2e}.", "",
 "## 5. Probe response (analytic Jacobian, frozen network)", "", "| probe | law | mean largest stretch (1/Gyr^2) | mean trace |", "|---|---|---|---|"]
for r in R["probe_response"]: rep.append(f"| {r['probe']} | {r['law']} | {r['mean_max_stretch_per_Gyr2']:.3e} | {r['mean_trace']:.3e} |")
(OUT / "REPORT.md").write_text("\n".join(rep) + "\n")
print("\n".join(rep)); print("runtime", res["runtime_s"])
