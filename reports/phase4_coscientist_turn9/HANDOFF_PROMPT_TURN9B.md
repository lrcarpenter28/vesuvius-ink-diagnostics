# Co-Scientist Turn-9B Workbench Handoff Prompt (Companion Sprint & CT Physics)

Copy-paste the prompt below directly into **Google Labs Co-Scientist (Science Workbench)** alongside `CO_SCIENTIST_TURN9B_BRIEF.md` (attach `p4_wave8_neural_tournament_summary.json`, `reports/phase4_wave9/SUMMARY.md`, `p4_wave9_5scroll_sweep_public.json`, `SCROLL_ANATOMY.md`, and optionally `p4_13scroll_habitat_profile_public.json`). Runs cleanly in parallel with or right after **Commission 9A**.

---

```text
Please execute a full Round-9B Companion Hypothesis Tournament based on `CO_SCIENTIST_TURN9B_BRIEF.md` and the attached Phase 4 Wave-8 / Wave-9 / SCROLL_ANATOMY.md context files.

Context: Our undefeated unseen PHerc0841 champion is `fusion_v2_b20_3reader` (3D-AUC=0.8326, AP=0.7149, neg_sheet_p99=0.5220, air_spill=0.0089), paired with `h7c3_t33_3reader` (3D-AUC=0.8078, AP=0.6896, lower neg_sheet_p99=0.4493, air_spill=0.0078). Full SO(3) rotation before frozen DinoVol CompassRoPE (`H8B-3`) collapsed PHerc0841 to 0.3837 and raw-CT-conditioned MLP calibration (`H8C-3`) amplified blank-sheet noise to p99=0.8304 — both are retired. Across 9/9 Wave-8+9 unread scrolls (0/12 confirmed letters on initial single-band sweeps), almost all false positives originated from air/tear phase-contrast halos, fold echoes, or ~1.0 mm high-Z inclusions across two scan regimes (4 x 8.640 um / 116 keV and 9 x 9.362 um / 113 keV, body_p50 = 94-128 uint8).

Solve two focused, zero-retraining tracks:
1. T9-E (Jan 10, 2027 3D Ink Sprint Inference Optimization): Design `+Z`-preserving planar `D4` dihedral TTA in (Y, X) (k in {1, 2, 4, 8} views — strictly NO SO(3) rotation!), comparing mean/geomean/median/epistemic-penalized logit aggregation within a <=15 s/cube G4 budget (and <=8.5 GiB RTX 3080 chunking); calibrated rank/log-odds/PoE fusion of `FusionV2-b20` + `H7C-3` targeting neg_sheet_p99 <= 0.42 and PHerc0841 >= 0.840 AUC / >= 0.725 AP (calibrated strictly without PHerc0841!); and seam-free 3D Hann/Gaussian/distance-transform blending + optional mass-preserving normal sharpening.
2. T9-F (Propagation Phase-Contrast Dipole-Fringe Physics & Cross-Energy Transfer): Grounded in SCROLL_ANATOMY.md and linearized TIE propagation phase-contrast physics, derive a closed-form, um-parameterized 3D dipole-fringe detector (`p_fringe`) + isotropic high-Z inclusion detector (`p_inclusion`) separating tear-rim halos and ~1.0 mm inclusions from thin raised carbon ink/crackle (ROC-AUC >= 0.92, >=95% faint-ink mass retained, 0 B CT/P_3d mutation). Also derive a noise-variance-safe, zero-learned-parameter two-point air/parenchyma radiometric + 8.640 <-> 9.362 um PSF matching operator avoiding H8C-3's noise amplification.

Strictly enforce all prize firewalls (0 disallowed weights, <=2.50 mm crops, 0 segmentation input, 0 upper-1/3 axial voxels in training/calibration, 0 PHerc0841 tuning, 0 generative hallucination, Windows Py 3.12 + Linux Py 3.14 compatibility with `try: import resource except ImportError: resource = None`), and keep all outputs 100% coordinate-free.

Deliver in `Round 9B Co-scientist/Return/`:
1. `Round_9B_Co_Scientist_Hypothesis_Tournament.md` (with D4 latency/VRAM/CU table, live `scrollprize.org` sprint-rule pre-commit checklist, and promotion/kill gates)
2. `turn9b_operators.py` (self-contained reference module implementing all T9-E + T9-F functions + synthetic TIE-dipole/mineral-sphere/thin-ink/crackle/shifted-energy 3D phantoms + `--benchmark-cuda`)
3. `test_phase4_turn9b_operators.py` (deterministic pytest suite covering D4 equivariance, +Z invariance, blending seams, 0 B SHA-256 read-only, dipole/inclusion AUC >= 0.92, 8.640 vs 9.362 um scale invariance, and zero forbidden keys)
```
