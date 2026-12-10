# HANDOVER (temporary)

State at 2026-12-05. Delete this file when the steps below are done or moved into issues.

## Where things are
- Repo: https://github.com/tuned-org-uk/multiing-cosmological-model (private, branch main, last code commit e9795bb).
- Local dir: `/home/user/workspace/multing-sim` (uv, Python 3.13, arrowspace 0.30.0). Run `uv run pytest -q` (39 tests pass).
- EPICs #1 to #5. Stage B comments on #2: issuecomment-7414521905 (audit) and issuecomment-7435058278 (pair runs, rule decision, network runs).
- Pinned archive for checks: `/tmp/multing-v25.zip` (Zenodo 10.5281/zenodo.24448265, md5 6e4b181560e94e7aefbca3846c3267f2). Tests that need it skip if absent.

## Done
- Stage A passed. Stage B audit, matched pair runs, accretion rule memo, network runs with the departure test.
- Rule chosen (pending owner confirmation of sign and direction of B): A comoving smooth accretion + B merger term (both signs), C as stress test, D reservoir nodes deferred.

## Next steps
1. Update the EPIC 2 body checklist (not done). Preview in full, post only after an explicit yes.
2. Larger peculiar velocities: scan sigma_v (0.3 now) and T. Check whether rule A damping (peculiar fraction -0.0095) grows.
3. Node-level readout: per-node change in lambda against change in node departure. Compare with nearest-neighbour distance and row speed baselines. Explain the -0.53 seen for rule A (unexplained).
4. Test without velocities in the rows (positions, mass, radius, k only). The current scalar rows contain vr and vt, so the speed baseline is not independent.
5. Noise: mean lambda floor is 1.4e-2 (1e-12 row noise). Reruns shift rho by about 0.01. Use more seeds and a larger effect before any claim.
6. Merger term B: sign and direction are open (paper says the sign is first-pass). Its effect on H at cloud scale is about 0.15 km/s/Mpc, so the cloud cannot fix the sign. Pair runs can. Compare sign + and - on the pair with the archive curve.
7. Pair run: replace archive mdot = 1.1 H_LCDM m with 1.1 H_self m and report the change.
8. Option D (reservoir nodes): design only after the owner confirms. Needs a source for the m(z) growth and a conservation check. Present options with the interview-me skill first.
9. Stage C (chronometer fit) stays gated until steps 6 to 8 are done.
10. Email to the paper author: draft sent to the owner in chat. Send nothing without an explicit yes.

## Cautions
- Eq. 15 has the square root (author confirmed; page re-checked 2026-12-10). My earlier claim of a missing radical was an extraction error. Corrected in the decision memo.
- The archive Q is -dH/dt, not s_ddot/s. Both readings are in `results/STAGE_B_AUDIT.md`.
- Public items (issues, emails) cite public sources only.

## Author reply (received 2026-12-10, as relayed by the owner)
- Q1: addot_over_a is -dH/dt in the code; all reported numbers reproduce from it. Sec. 2.3 text (s_ddot/s) will be corrected; the identification becomes a postulate of the protocol. The literal s_ddot/s reading fails with the paper's signs but fits if both signs flip.
- Q2 to Q4, Q6: refit variants. Accretion off, half, double, flipped, own-H rate: chi-squared 15.4 to 15.9 (baseline 15.75). A u = 0 stand-in: 18.05. A 1 percent change in either coupling alone doubles chi-squared.
- Q5: answered above.
- Q9: node mass about 6.0e14 solar masses will be stated. Accretion-rate input will be disclosed. Q6 to Q8 stay open.
- The author asks for our chronometer fit with the archive data and the -dH/dt reading.

## Consequences (to confirm with the owner)
1. The N-node simulator integrates s_ddot (mechanical reading). The paper's H(z) uses the -dH/dt postulate. The simulator does not test the paper's H(z) claim directly. Decide whether to add a -dH/dt-protocol layer.
2. The accretion rule has low leverage on chi-squared. The stage B accretion work stays valid for the dynamics question only.
3. Stage C gate: the author's reply meets the condition "questions 1 to 4 settled". Stage C needs an explicit go from the owner.

## Done 2026-12-10 (owner asked: run 1, 2, 3)
1. Stage C fit: `scripts/stage_c_fit.py` -> `results/STAGE_C_FIT.md`. Table 2 reproduced with own force code (15.781, 15.752, r 0.9660). Accretion variants refit to 15.47 to 15.95. A single coupling +/-1% gives about 28 to 33; both +1% together gives 15.95, so the fit has one tight direction (a ridge). Against LCDM with free H0 and Om (chi2 16.31, k = 2) MULTING (15.78, k = 2) is a tie: AIC 19.78 against 20.31, BIC 22.77 against 23.31. Fixed Planck LCDM gives 36.95. Literal s_ddot/s reading: paper signs fail; both signs flipped gives 13.9 in a short refit (not global).
2. Protocol layer on the network: `src/multing/protocol.py`, `scripts/stage_b_protocol.py` -> `results/STAGE_B_PROTOCOL.md`. Protocol gives dH/dt = -Q, mechanics give dH/dt = Q - H^2; they agree only at Q = H^2/2. Gap in the cloud: 1 to 2 km/s/Mpc after 6 Gyr.
3. Eq. 15 correction comment for issue #2: drafted, awaits an explicit yes.

## Open questions after stage C
- Which parameters does a fair comparison with LCDM count? The archive also tunes T0 and f_gas.
- Chronometer covariance is not modelled. Add it before any claim.
- Flipped-sign mechanical reading fits well. Ask whether a physical story exists (tier 1 attractive, tier 2 repulsive).
