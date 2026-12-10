# Decision memo: accretion rule for the N-node network

Date: 2026-12-05. Status: recommendation. Updated 2026-12-10 with the author's reply (see HANDOVER.md): accretion variants move chi-squared only between 15.4 and 15.9 (baseline 15.75), except the u = 0 stand-in (18.05).

## Question
Eq. (6) of the paper gives m dv/dt = F + mdot (u - v). Which velocity u does incoming matter have?

## Evidence
1. Paper, Sec. 2.2 and 4.7: u = 0 is only the "special case" (Eq. 5). Smooth, isotropic accretion has u = v, so the term vanishes. Only merger-driven accretion has u != v. https://www.preprints.org/manuscript/202608.0943
2. Paper Sec. 2.5: the archive term is F_acc = mdot * f_coh * f_merge * v_infall, with f_merge = 0.25 and f_coh = 1/3. The paper flags f_coh and the sign as unproven first-pass choices.
3. Paper Eq. (15) reads v_infall = sqrt(G m / r) in the posted manuscript (checked 2026-12-10, v2 page). An earlier note here said the radical was missing. That was a text-extraction error on my side. The archive code agrees: `sqrt(G * M / R)`.
4. Simulations: subhalo infall speed is log-normal and peaks near the host virial velocity (median about 1.15-1.2 V_h, weak mass and redshift dependence). https://arxiv.org/pdf/2008.05710v2
5. Simulations: halo outskirts join the Hubble flow smoothly; turnaround is at about 2-2.8 R200m, where mean radial velocity relative to the halo is zero. Matter near turnaround is therefore comoving with the node, not at rest in a distant frame. https://arxiv.org/pdf/1401.1216 and https://arxiv.org/html/1912.08216v1
6. Simulations: infall is anisotropic (about 15% on 500 kpc scales) and follows filaments. https://academic.oup.com/mnras/article/352/2/376/1010322
7. Simulations: mergers give about 20-30% of mass growth at cluster mass, so smooth accretion dominates. Source cited by the paper (refs 26, 27).

## Own numbers (pair, z = 0 to 2)
- Node speed in the pair frame, H s / 2: 1340-1525 km/s.
- Archive coherent velocity, dv_coh: 110-117 km/s.
- "Matter at rest" drag, 1.1 H sdot, is 12-13 times larger than the archive F_acc/mu at every z.
- Matter at rest: no turnaround, H(z=2.33) = 590 km/s/Mpc (flat LCDM: 236.5).

## Options
| Rule | u | Verdict |
|---|---|---|
| A. Comoving smooth accretion | u = ambient flow velocity at the node | Baseline. Matches the paper (Sec. 4.7) and sims (items 4-5). |
| B. Merger term on A | u - v = f_coh f_merge v_infall n_i | Add as a parameterised layer. Sign and direction are open. |
| C. Matter at rest in pair frame | u = 0 | Reject as default. A node moving at the Hubble speed would see its own surroundings at rest, which contradicts the paper's premise that node separation follows the expansion. Keep as a stress test. |
| D. Reservoir nodes | explicit external mass nodes | Defer. Needs a source for m(z) growth and adds free parameters. Use later as a conservation check. |

## Recommendation
Build A + B in stages.
1. A: define the ambient flow at node i as a kernel-weighted mean of neighbour velocities (no external H needed). Accretion then adds mass only; momentum term is zero for a node in the flow.
2. B: add the merger term with sign s = +1 or -1 and direction toward the cloud centre, using the sqrt form of v_infall. Run both signs.
3. For the pair, also test mdot = 1.1 H_self m against the archive mdot = 1.1 H_LCDM m. The archive input is a LCDM quantity inside a model that claims no background.
4. Keep C as a labelled stress test.

## Limits
No source found tests u for cluster-scale nodes in a two-body kinematic mapping. The sims are dark-matter halos in LCDM. The choice rests on internal consistency with the paper and on halo-scale kinematics.
