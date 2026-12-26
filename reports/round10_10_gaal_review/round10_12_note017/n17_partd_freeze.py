"""Note 017, step 3: the design freeze of Round 10.12 Part D, written before any world of 1069600|10696123 is drawn.

This script builds no world and draws no random number.  It writes `n17_partd_freeze.json`: the authority, the worlds, the
scenes and their stream codes, the statistics, the candidate rules and how their cut-points are taken, how the result will be
read, my predictions with what I knew when I wrote them, the limits, and what I do afterwards.  It names the digests of the
run script, of the module that derives the statistics and of the script that takes the cut-points; `n17_partd.py run` refuses
to draw a world if the run script or the statistics module has changed since, or if the self-test does not hold for the run
script as it stands, and `n17_partd_select.py` refuses to take a cut if it or the statistics module has changed.

Run:  python -B -W error::RuntimeWarning n17_partd.py freeze
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "n17_partd_freeze.json"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


AUTHORITY = {
    "note": "Fellowship Note 016, commit 8189ba6fc589d80d437540f06754bd565e41c31a",
    "section_3_item_3": "Round `10.12` `Part D` Distribution Study (`1069600|10696123`, Freeze & Predictions First): Using `src/vesuvius_lab/round10_11_v2_builder.py` (including "
                        "`materialize_shift_on_oblique_observations`) and the safe outward envelope (`d_A, d_B <= 3.75 vx`), measure distributions across many independent `(texture, noise)` draws per scene "
                        "(no surrogate nulls, fast lag/coherence extraction) for: oblique shared structure alone (`shares = 0.35, 0.50, 0.65, 0.80`; `slopes = 0.5, 1.0, 2.0, 3.0 um/vx`; `along` & `across`), "
                        "real shift alone (`15`, `18 um`), real shift superimposed on oblique shared structure (`shift_on_oblique`), tilted real shift (`0.5-3.0 um/vx`, `along` & `across`), across both noise "
                        "models, both lattice positions, and both directions. Include `5 x 5` cross-sheet station-pair lag matrices (adding `(0, 0)` and asymmetric `(d_A, d_B)` pairs), within-side coherence "
                        "(`A(0) vs A(-d)`, `B(0) vs B(+d)`), and an explicit diagnostic of negative lag-drop ratios (`ratio << 0`, Decision `42d`). Do not draw `1069700|10697006` yet; keep `1070000` and "
                        "`1080000` untouched.",
    "decision_42_clauses": {
        "a": "Oblique shared structure tail measurement: Evaluate across many independent `(texture, noise)` draws per scene (not just the 8 scenes of one slot) at `share = 0.50` - plus `0.35`, `0.65`, and `0.80` - "
             "across slopes `0.5-3.0 um/vx`, both noise models, both lattice positions, and both directions, reporting the measured guard pass rate and its one-sided 95% upper bound.",
        "b": "Matched yield & tilt cost: Measure the exact same statistic on pure real shifts (`15`, `18 um`), real shifts beside static common (`0.35`), real shifts superimposed on oblique shared structure "
             "(`shift_on_oblique`), and tilted real shifts (`along` and `across`, `0.5-3.0 um/vx`) so the yield/safety frontier is visible before choosing a rule.",
        "c": "Zero threshold leakage from `10697005`: No limit or cut-point may be chosen from the `64` seen parents of `10697005` (e.g., do not adopt `x13c_limit = 0.125`).",
        "d": "Explicit treatment of negative lag-drop ratios (`ratio << 0`): Every candidate repair must state clearly what a ratio far below zero (`-0.25` to `-4.11` in Note `015` section 6.4) represents "
             "physically - e.g., reduced-stencil VIF amplification / inner-peak sharpening versus genuine non-monotonic demixing instability - and specify whether the rule is one-sided, two-sided, or replaced "
             "by a symmetric regression/coherence test.",
        "additional_physical_constraint": "Real Herculaneum adjacent wraps sit `10-113 um` (median `34.6 um`, `~3.7-4.0 vx`) apart, so a Real-CT guard cannot step `6-8` vx outward per side without entering "
                                          "neighboring wraps. Prioritize statistics built from the existing safe outward envelope `d_A, d_B <= 3.75 vx` - specifically full `5 x 5` cross-sheet station-pair lag "
                                          "matrices `(d_A, d_B) in {0.0, 0.75, 1.75, 2.75, 3.75}^2` (adding the central surface pair `(0, 0)` and asymmetric pairs separating `z_A` from `z_B`), within-side "
                                          "stationary-vs-drifting coherence (`A(0) vs A(-d)` and `B(0) vs B(+d)`), and local-slope / spatial-patch consistency - rather than expanding outward beyond `4 vx`.",
    },
    "decision_45_cadence": "Recommended (`Option A`): Run the `Decision 43` zero-entropy audit + Round `10.12` `Part D` (on `1069600|10696123`, statistics only, no surrogate nulls, testing the existing safe "
                           "`<= 3.75 vx` envelope ...), and return as Note `017` before drafting `Part H`. Conditional (`Option B`): Only if `Part D` yields an unambiguous, physically grounded rule with clear "
                           "safety/yield separation meeting all Decision `42` clauses and zero threshold fitting on `10697005`, you may propose the `Part H` freeze inside Note `017` (or launch a freshly frozen, "
                           "early-stopped `Part H` on `1069600|10696124` and report both in Note `017`).",
}

# Each statement is judged by `n17_partd_analyse.predictions` on the numbers of `n17_partd_analyse.PREDICTION_NUMBERS`, which this freeze copies.
# "Preview": eight seen slots of 1069700|10697005 (`n17_partd_seen_preview.json`).  "Rehearsal": two seen worlds (`n17_partd_rehearsal.json`).
PREDICTIONS = [
    {"id": "P1", "about": "a real shift alone, read by the 25 pairs",
     "statement": "K2: the median of pl25_d0_um is within 1.0 um of the built shift, for the 15 um scene and for the 18 um scene; the median of pl25_g_um_per_vx is below 0.25; at least 0.95 of the scene-directions have "
                  "pl25_d0_vx >= 1.0 (a scene-direction where the plane does not form counts against).",
     "basis": "theory (a static shift has the same lag at every separation); preview: 1.75 to 2.27 voxels in 16 scene-directions at 18 um, slope 0.05 to 0.19; rehearsal: 15.2 and 18.1 um", "confidence": "high"},
    {"id": "P2", "about": "oblique structure alone at a share of 0.80",
     "statement": "K1, share 0.80, slopes 2 and 3, along and across pooled: the median of pl25_g_um_per_vx over the built slope lies in [0.90, 1.10]; at most 0.02 of the scene-directions have pl25_d0_vx >= 0.5.",
     "basis": "theory (the shared structure dominates the cross-sheet correlation, so the lags lie on a line through zero); preview: slopes 1.95 and 2.92, largest intercept 0.38 voxel in 48 scene-directions; "
              "rehearsal (one world, along and across): ratio 0.99, largest intercept 0.15 voxel", "confidence": "medium: I have not seen the tail"},
    {"id": "P3", "about": "oblique structure alone at a share of 0.50: lag intercepts are not a clean guard at one voxel",
     "statement": "K1, share 0.50, all slopes and both oblique directions pooled: the share of scene-directions with pl25_d0_vx >= 1.0 lies in [0.005, 0.10]; the share with arm_line_d_vx >= 1.0 (C4 at its fixed cut) "
                  "lies in [0.01, 0.15]; the number with d5_d0_vx >= 1.0 is not larger than the number with pl25_d0_vx >= 1.0. A scene-direction where a statistic is not available counts as below one voxel.",
     "basis": "Note 015 (the four-lag intercept passed the false SUPPORTs); preview: 2 of 48 above one voxel for the 25-pair plane (both with a plane residual near 10 um: some pairs pick another peak), largest "
              "values of the arm's line 0.79, 1.20 and 5.14 voxels at slopes 1, 2, 3, largest of the five diagonal pairs 0.68; rehearsal (one world): none of 16 for any of the three", "confidence": "medium"},
    {"id": "P4", "about": "the asymmetric pairs",
     "statement": "The cross-sheet lag depends on the two offsets through their sum: for K2, for K5 and for K1 at a share of 0.80 the median of pl25_asym_um_per_vx is below 0.35. The 25 pairs are no better than the 5 "
                  "diagonal ones at telling a real shift on shared oblique structure from oblique structure alone: at the level 0.99 (cuts on all shares), in the second half, the yield of C7 (the 5 diagonal pairs, "
                  "line) on K4 at a share of 0.50 is at least that of C5 (25 pairs, plane) minus 0.02, and the yields of C8 (25 pairs, stack) and C10 (5 diagonal pairs, stack) differ by less than 0.15.",
     "basis": "theory: in these planar scenes every component of the cross-sheet correlation depends on the two offsets through their sum, and the five diagonal pairs already use all ten stations; what the 20 "
              "further pairs add is averaging of station noise, and they add pairs that can pick another peak (preview at a share of 0.50: intercepts of the 25-pair plane up to 1.56 voxel where the five diagonal "
              "pairs stayed at or below 0.68). Rehearsal: median asymmetry 0.06 (K2), 0.17 (K5), 0.21 (K1 at 0.80); it grows with the slope for drifts across (0.6 to 0.8 at slope 3)", "confidence": "medium"},
    {"id": "P5", "about": "the lag inside a side is the drift diluted by the share",
     "statement": "Median of `dilution` (the drift inside a side over the cross-sheet slope), slopes 1 to 3 pooled: K1 at shares 0.35, 0.50, 0.65, 0.80 in [0.28, 0.60], [0.45, 0.72], [0.58, 0.86], [0.74, 0.95], and "
                  "rising with the share; K5 in [0.90, 1.10] at each of the slopes 1, 2 and 3 (along, across and opposing pooled); K4 along at a share of 0.50 in [0.90, 1.20].",
     "basis": "theory: inside a side the sheet's own texture stays put and only the shared part moves, so the lag of the summed field moves at about share times slope, while across sheets only the shared part "
              "correlates and the lag moves at the full slope; a real shift, tilted or on shared structure, moves at the same rate inside a side and across. Preview: 0.48 to 0.60 at 0.50, 0.81 to 0.85 at 0.80, "
              "0.99 to 1.06 for the tilted shift, 1.03 to 1.12 for the shift on oblique structure along. Rehearsal (one world): 0.43, 0.67, 0.80, 0.92 at the four shares, higher than the preview where both "
              "exist; 0.98 to 1.04 for the tilted shift; 0.99 for the shift on oblique structure", "confidence": "medium"},
    {"id": "P6", "about": "the drift beyond what the sides show",
     "statement": "K1, at each share and at each of the slopes 2 and 3 (along and across pooled): the median of drift_excess_um_per_vx lies in [0.50, 1.15] x (1 - share) x slope at shares 0.50, 0.65 and 0.80 and in "
                  "[0.50, 1.60] x (1 - share) x slope at 0.35. K2, K3 and K5 pooled (all slopes and directions): median below 0.20 and 90th percentile below 0.45.",
     "basis": "the same theory; preview: 0.83 and 0.91 of the built value at a share of 0.50, 0.90 and 0.92 at 0.80; rehearsal (one world): 0.61 and 0.78 at 0.50, 0.58 and 0.71 at 0.65, 0.55 and 0.59 at 0.80, "
              "1.04 and 1.42 at 0.35, where some lags sit on chance bumps. Real shifts: preview at most 0.34 in 16 scene-directions of each kind; rehearsal median 0.08, 90th percentile 0.13", "confidence": "medium"},
    {"id": "P7", "about": "a real shift on oblique shared structure is read between the two peaks",
     "statement": "K4 along (drift with the shift), all slopes pooled: the median of pl25_d0_um lies in [10.5, 15.5], [5.0, 11.0], [2.0, 6.5], [0.8, 4.0] um at shares 0.35, 0.50, 0.65, 0.80 and falls as the share "
                  "rises; at slopes 2 and 3 the median of pl25_g_um_per_vx over the built slope lies in [0.40, 0.70] at a share of 0.50 and rises with the share.",
     "basis": "theory: two peaks, one static at the shift and one moving with the separation; where they are closer than the width of the texture's correlation they merge into one near the weighted mean "
              "((1 - share) x 18 um: 11.7, 9.0, 6.3, 3.6), and where one is the taller the peak sits nearer to it. Preview at a share of 0.50: about 9 um (0.98 to 1.01 voxel in the median, 0.58 to 1.44 over 48 "
              "scene-directions), slope ratio 0.50. Rehearsal (one world): 12.3, 6.3, 2.9, 1.3 um and slope ratios 0.34, 0.57, 0.77, 0.91: below the weighted mean from 0.50 on. The intervals span both",
     "confidence": "medium at 0.35 and 0.50; low to medium at 0.65 and 0.80"},
    {"id": "P8", "about": "the stack: how much allowing a lag at zero separation raises the stacked correlation",
     "statement": "st_dint. K1: the 99th percentile lies in [0.0010, 0.0050] at a share of 0.80, [0.0020, 0.0080] at 0.65, [0.0030, 0.0100] at 0.50 and [0.0100, 0.0500] at 0.35. K2: median above 0.06. K5: median "
                  "above 0.05 at every slope and direction of tilt. K3: median in [0.015, 0.045]. K4 at a share of 0.50, along and across pooled: median in [0.004, 0.025].",
     "basis": "preview: K1 at most 0.0047 at a share of 0.50 (the five largest of 48 all from the slot of Note 015's false SUPPORTs) and 0.0024 at 0.80; K2 0.060 to 0.132; K5 0.056 to 0.126; K3 0.011 to 0.053; K4 "
              "at 0.50 0.005 to 0.039 with medians 0.009 to 0.023. Rehearsal (one world each): K1 at most 0.0006, 0.0011, 0.0020 at 0.80, 0.65, 0.50 and 0.0133 at 0.35 (one scene-direction of 16; the next 0.0039); "
              "static shared structure at 0.35 (K6): one of two at 0.0185. At a share of 0.35 a chance bump of the two unrelated sheet textures competes with the shared peak. K4 at 0.50 in the rehearsal world: "
              "median 0.002, far below the preview's, because there the shared structure's peak was the taller one", "confidence": "medium for the ordering by share, low for the numbers"},
    {"id": "P9", "about": "real shifts on shared oblique structure are only partly recoverable at 1 % of the oblique-alone volumes",
     "statement": "In the second half, among the operating points of a family at which at most 1 % of the family's K1 volumes pass (in either direction), the highest yield on K4 at a share of 0.50 (along and across) "
                  "lies in [0.25, 0.70] for the family cut on all shares and in [0.40, 0.85] for the family cut on shares 0.50 to 0.80.",
     "basis": "a real shift on 50 % shared oblique structure leaves about half the shift, one voxel, at zero separation; oblique structure alone can reach that by chance, more often the lower the share. Preview: "
              "every K4 value of st_dint (at least 0.0049) lay above every K1 value at 0.50 (at most 0.0047); rehearsal world: only a quarter to a half of the K4 scene-directions lay above K1's largest value",
     "confidence": "low"},
    {"id": "P10", "about": "plain and tilted real shifts are separable from oblique structure alone inside the envelope",
     "statement": "C8 (st_dint) at the level 1.0 cut on the K1 rows of H1 at shares 0.50 to 0.80 (the largest value oblique structure alone reached there): in the second half at least 0.85 of the K2 scene-directions "
                  "and at least 0.85 of the K5 scene-directions (all slopes; along, across and opposing) pass, and at most 8 of the 2,304 K1 volumes at shares 0.50 to 0.80 pass in either direction.",
     "basis": "preview: K2 and K5 at least 0.056, K1 at shares 0.50 and 0.80 at most 0.0047; rehearsal: the same order of magnitude apart. The extreme of 4,608 scene-directions is not known to me",
     "confidence": "medium"},
    {"id": "P11", "about": "the arm's lag-drop ratios (Decision 42d)",
     "statement": "Where the first ratio forms: (a) K1 at shares 0.50 to 0.80, all slopes: median in [0.75, 1.25]. (b) K2: median of |r1| below 0.10 and fewer than 0.03 of the values below -0.25. (c) K5 along at "
                  "slope 1: median in [0.25, 0.45]; K5 across at slope 1: median in [0.10, 0.30]. (d) K5 opposing (the tilt runs against the shift): median in [-0.60, -0.20] at slope 0.5 and in [-2.0, -0.7] at "
                  "slope 1. (e) K4 along at a share of 0.50, all slopes: median in [0.35, 0.65]; K4 opposing at a share of 0.50, all slopes: fewer than 0.25 of the first ratios lie within 0.25 of zero. (f) K1, both "
                  "ratios formed: the share of scene-directions with the smaller ratio below -0.25 is under 0.05 at shares 0.65 and 0.80 pooled and under 0.15 at shares 0.35 and 0.50 pooled. A part whose rows "
                  "form no ratio counts as failed.",
     "basis": "the ratio is the part of the lag that goes away when outer stations are dropped, over what a lag proportional to the span would lose. Committed rows of cell 14: median 0.91 over 93 rows. Preview: K1 "
              "medians 0.77 to 1.08 (single values 0.15 to 2.05), static shared structure alone -1.16 to 1.65 (with a lag near zero the ratio is all noise), K2 -0.08 to 0.10, K5 along at slope 1 0.22 to 0.38, across 0.04 to 0.26, K4 along 0.42 to 0.49. Rehearsal: K2 -0.07 to -0.03; K4 along at 0.50 0.53 to 0.89; K4 opposing 0.96 to 3.05: "
              "there the peak sat on the shared structure, so the lag was short and moved with the span, and the ratio came out large and positive, not negative as a merged peak would give. With a span near "
              "10 voxels a tilt of t against an 18 um shift gives -10 t / (18 - 10 t): -0.38 at 0.5 and -1.25 at 1. I have seen no opposing tilted scene with a ratio formed and no negative ratio on a K1 scene",
     "confidence": "medium for (a) to (c) and (e); low to medium for (d) and (f)"},
    {"id": "P12", "about": "lattice position and direction",
     "statement": "K2: the share of scene-directions with pl25_d0_vx >= 1.0 differs by less than 0.05 between the four combinations of lattice position and direction, and the median of x_corr00 by less than 0.05; "
                  "the share for which every gate before the null passed differs by a factor of more than 1.5 between the best and the worst combination.",
     "basis": "the station lags are peaks of normalised correlations and do not use the covariance that Decision 43 is about; the committed rows show the swing in the reference's gates (signed 1,710 / 1,256 / 768 "
              "/ 1,810), and the audit of this note (step 2) traced it to that covariance", "confidence": "medium"},
    {"id": "P13", "about": "fields differenced inside a side",
     "statement": "K1 and K4 along at slope 3 and shares 0.50 to 0.80: the median of dx_corr_44 is above 0.50 and the median of dx_h_um_per_vx within 0.6 of 3. K5 at slope 3, along and across: the median of dx_e_um "
                  "lies in [14, 21]. K2: the median of dx_corr_44 is below 0.30.",
     "basis": "differencing inside a side removes what does not move with depth; preview: 0.66 to 0.75 and 2.95 to 3.19; 16.6 and 17.5; 0.19. Rehearsal: 0.78, 2.95, 15.9, 0.17", "confidence": "medium to high"},
    {"id": "P14", "about": "coherence inside a side does not tell the kinds apart",
     "statement": "The median of w_coherence_375 of K1 (all shares and slopes pooled) and of K2 differ by less than 0.12.",
     "basis": "preview: 0.75 to 0.90 for every kind; rehearsal: 0.88 against 0.91", "confidence": "medium to high"},
    {"id": "P15", "about": "unrelated sheets and static shared structure",
     "statement": "K0: where the 25-pair plane forms, at least 0.60 of the scene-directions have pl25_d0_vx >= 1.0, and the median of st_dint is above 0.03: the intercept and stack rules pass unrelated sheets, "
                  "which are the business of the reference's null, not of this guard. K6 at a share of 0.80: at least 0.95 of the scene-directions have pl25_d0_vx < 0.5 (not formed counts against), and the 99th "
                  "percentile of st_dint is below 0.005.",
     "basis": "preview: K0 2.1 to 14.0 voxels and 0.006 to 0.174; K6 at a share of 0.50 at most 0.50 voxel and 0.0028. Rehearsal: K0 0.109 and 0.156; K6 at 0.80 at most 0.08 voxel and 0.0002", "confidence": "medium"},
    {"id": "P16", "about": "at a share of 0.35 oblique structure alone falls back towards unrelated sheets",
     "statement": "The share of K1 scene-directions with st_dint >= 0.01 is, at a share of 0.35, more than zero and at least four times that at a share of 0.50; and of the K1 scene-directions of the second half that "
                  "pass C8 at the level 0.99 (cut on all shares), at least 0.70 are at a share of 0.35.",
     "basis": "the shared peak has a height of about the share times the texture's peak, a chance bump of the two unrelated sheet textures about (1 - share) times a chance correlation of up to 0.3: at 0.35 the two "
              "are comparable. Rehearsal: 1 of 16 at 0.35 and 1 of 2 for static shared structure at 0.35, none of 16 at 0.50; preview: none of 48 at 0.50. This is why the cuts are also taken on shares 0.50 to "
              "0.80 alone", "confidence": "medium"},
    {"id": "P17", "about": "the conclusion",
     "statement": "The rule R1 (a clean rule) is met in neither family.", "basis": "P9: the yield on real shifts over 50 % shared oblique structure that R1 asks for (0.50, with at most 3 of 3,072 or 2 of 2,304 "
                                                                                    "oblique-alone volumes passing) is more than I expect the envelope to give", "confidence": "about two chances in three"},
]

NEGATIVE_RATIO = ("Written before any row exists. The arm's ratio is `along / pred`: `along` is the part of the lag at the frozen stencil that is lost at the reduced stencil, measured along that lag and divided by its "
                  "length; `pred` is what a lag proportional to the stencil's span would lose. So: a lag that does not change gives 0 (a static shift); a lag proportional to the span gives 1 (shared oblique "
                  "structure alone); a lag that grows when outer stations are dropped gives a negative ratio. A lag grows that way when something drifts against it: a real shift whose tilt opposes it, or a real "
                  "shift on shared structure whose drift opposes it while the two peaks are merged; the ratio is then minus the drifting part of the lag over the lag itself, and it runs away as the two nearly "
                  "cancel. Noise at the reduced stencil scatters the ratio to both sides, more widely the shorter the lag at the frozen stencil and the smaller `pred`. For oblique structure alone a ratio far below "
                  "zero therefore cannot come from the structure; it has to come from noise or from the lag sitting on a chance bump of the sheet textures. The one-sided rule (pass below 0.25) accepts every such "
                  "row; a two-sided rule (pass inside -0.25 to 0.25, candidate C2) refuses them and also refuses real shifts with an opposing tilt. Part D measures both sides of that trade: the opposing scenes "
                  "are in the scene list for this purpose. The candidates C5 to C14 do not use the ratio at all: they replace it by a regression over the pairs (C5 to C7, C12), by a stack over the pairs (C8 to "
                  "C10, C13, C14) or by the agreement of the drift across sheets with the drift inside a side (C11, C12, C14), all of which are symmetric in the sign of the drift.")

READING = {
    "halves": "The 32 parents are halved by fold sign, a factor these planar scenes do not use: H1 (fold sign +1; parents 0, 1, 2, 3, 12, 13, 14, 15, 32, 33, 34, 35, 44, 45, 46, 47) and H2 (fold sign -1; parents 20 to "
              "27 and 52 to 59). Each half holds every combination of lattice position, noise model and faint corner twice. Per half: 96 units, 8,256 volumes, 16,512 scene-directions, of which 3,072 volumes are "
              "K1 (768 at each share, 96 at each share, slope and oblique direction). The halves are replicates of one design: reading H2 with the cuts of H1 measures the chance in taking a cut from one "
              "sample; it is not a test on another kind of world.",
    "families": "Two families of operating points, each with its own cut population among the K1 rows of H1: `all_shares` (every K1 row) and `shares_0p50_to_0p80` (the K1 rows at shares 0.50, 0.65 and 0.80; 2,304 "
                "volumes per half). The second family exists because at a share of 0.35 oblique structure alone may behave like unrelated sheets (prediction P16), which no guard of this kind can refuse and which "
                "the reference's null has to refuse; what a rule of the second family lets pass at a share of 0.35 is reported beside it. A fixed cut belongs to both families.",
    "cuts": "A candidate is a set of conditions on derived statistics (`n17_partd_derive.CANDIDATES`); a row where a statistic of a condition is not available does not pass. The cut-points are read from rows of H1 "
            "by `n17_partd_select.operating_points`. One condition: at a level q of `QUANTILE_CUTS`, the cut that lets at most a share 1 - q of the population's rows where the statistic is available pass; at 1.0 "
            "none passes. Two conditions (C12, C14), one of them on drift_excess_um_per_vx: that one is cut where a share 0.95 of the K2, K3 and K5 rows of H1 where it is available pass it, so that it costs "
            "real shifts about 5 % by construction; the other is cut, at the level q, where at most a share 1 - q of the whole population pass both. C1 to C4 also have the cuts that exist already (0.25 for the "
            "ratios, one voxel for the four-pair intercept). No cut is taken from any world of 1069700|10697005 or of 1069600|10696199, and none from H2.",
    "primary_operating_point": "For each family, on H1, for every operating point of the family: safety = the number of the family's K1 volumes with a passing direction; yield_plain = the share of passing "
                               "scene-directions among K2 and K3; yield_on_oblique = the share among K4 at a share of 0.50, along and across; yield_tilt = the share among K5 at slopes 0.5 and 1.0 (along, across, "
                               "opposing). The family's primary operating point is the one with the largest min(yield_plain, yield_on_oblique, yield_tilt) among those with safety at most 0.5 % (15 of 3,072; 11 of "
                               "2,304); ties go to the higher level (a fixed cut counts as the highest), then to the lower candidate number. If no operating point within that safety has all three yields at 0.25 or "
                               "more, the primary is the one with the largest min(yield_plain, yield_tilt) within that safety, and that is said. All operating points and the two primaries are written to "
                               "`n17_partd_selected.json` by `n17_partd_select.py` before a row of H2 is gathered (`tables --half H2` refuses otherwise; the unit files of H2 may be on disk by then, unread). H2 is "
                               "then read once.",
    "what_is_reported": "For every operating point, in H1 and in H2: K1 pass counts by scene-direction and by volume (a volume passes when either direction passes) with the one-sided 95 % Clopper-Pearson upper bound "
                        "on the volume rate, overall and by share, slope, oblique direction, lattice position, noise model, direction, family, pitch and faint corner; the same counts for K0 and K6; the yields on "
                        "K2 (15 and 18 um), K3, K4 (by share, slope and oblique direction, the opposing scenes apart) and K5 (by slope and direction of tilt). Distributions (5th, 25th, 50th, 75th, 95th, 99th "
                        "percentiles) of every derived statistic by kind, share and slope. The 5 x 5 matrices: the median lag along the expected direction at each pair for each kind, and pl25_asym. The lag "
                        "inside a side, its coherence, `dilution` and `drift_excess`. The ratios: by kind, how many form, their quantiles, the shares below -0.25 and below -1, and C1 against C2. The same pass "
                        "counts among the scene-directions where every gate of the reference before the null passed and the gate of one voxel is met (the nearest thing to 'the reference could sign' that a "
                        "run without surrogate nulls has).",
    "bound": "The volumes of a kind are independent draws of textures and noise (each scene has its own stream); the two directions of a volume are not independent, so bounds are computed on volumes. The 86 scenes "
             "and two pitches of one (parent, family) share the jump direction of that parent block; nothing else is shared.",
    "rules_for_my_conclusion": {
        "applied": "to each family apart, on H2 with the cuts of H1, over the operating points of the family",
        "R1_a_clean_rule": "Some operating point has: at most 3 of the 3,072 K1 volumes passing (family `all_shares`) or at most 2 of the 2,304 at shares 0.50 to 0.80 (family `shares_0p50_to_0p80`), and at most 2 of "
                           "768 at each share of the family; yield at least 0.80 on K2 and K3, at least 0.50 on K4 at a share of 0.50 (along and across), at least 0.50 on K5 at slopes 0.5 and 1.0. Then I say so "
                           "and propose Part H as the confirmation of that one rule against the committed arm.",
        "R2_a_usable_frontier": "No R1, but some operating point has a one-sided 95 % upper bound of at most 1 % on the rate of the family's K1 volumes passing, yield at least 0.80 on K2 and K3 and at least 0.50 on "
                                "K5 at slopes 0.5 and 1.0. Then I propose Part H with the family's primary operating point if it is among them (otherwise with the one among them that the primary rule ranks "
                                "highest on H1) and say plainly how much of the real shifts on shared oblique structure is given up.",
        "R3_neither": "I propose no rule and say what else would have to be measured.",
        "in_every_case": "Part H is proposed, not run, in Note 017: 1069600|10696124 is not drawn by me in this note (Option A of Decision 45). A rule of the family `shares_0p50_to_0p80` is proposed only together "
                         "with what it lets pass at a share of 0.35.",
    },
}

LIMITS = [
    "Statistics only. No verdict of any arm is read. The committed arm is called with two surrogates, the smallest number its base evaluator accepts here, and with the stencil policy that forms the lag statistics "
    "whenever the anchor stage is reached; with two surrogates the null can never reject, so the reason field is used for one thing only: whether every gate before the null passed.",
    "A pass rate of a guard statistic over all draws of a kind is not the rate of false SUPPORT: that is the rate at which the reference signs and the guard passes. The unconditional pass rate bounds it from above; "
    "the rate among signed rows can be higher than the unconditional one, and only a run with the full arm (Part H) measures it.",
    "The scenes are planar sheets with a constant drift, at the unequal chart pitch (1.08) and the separated geometry only; the true shift is 15 or 18 um along the jump direction of the parent block. Oblique "
    "structure across the jump direction, and the opposing scenes, are compositions of mine from the builder's parts; my composition reproduces the builder's own volumes digest for digest where the builder has the "
    "scene (the self-test). K2, K3 and K4 come from the helper of `src/`. The two surfaces are 2.5 voxels apart, so the 25 pairs span separations of 2.5 to 10 voxels.",
    "The cross-sheet lags are searched within 6 voxels; the stack is read on correlations computed at the lags of its three solutions, not on an interpolation.",
    "Added after I had looked at seen worlds (the two previews and the rehearsal): the candidates C11 to C14, the statistic drift_excess_um_per_vx, the nested polish of the stack, the cut of the two-condition "
    "candidates anchored on real shifts, the second family of cuts (shares 0.50 to 0.80), and prediction P16. No cut-point was taken from a seen world: every cut of every level is read from rows of H1 of the fresh "
    "worlds. The intervals of the predictions were set with the seen numbers in view, as their bases say.",
    "The selection and the reading code were run once on the rehearsal rows (seen worlds, each half a copy of the same 172 rows) as a test of the code; I saw the cut-points that gave, and none of them is used.",
    "The reading script `n17_partd_analyse.py` is not fixed by digest (its digest at the freeze is recorded); the run script, the statistics module and the selection script are.",
    "Seventeen predictions and fourteen candidates at six levels in two families are many comparisons; each family's primary operating point is fixed by rule on H1 and read once on H2, everything else is description.",
]


def main() -> None:
    import sys

    for p in (str(REPO / "src"), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import n17_partd as R
    import n17_partd_analyse as A
    import n17_partd_derive as D
    import n17_partd_select as SEL
    from vesuvius_lab import round10_11_v2_builder as v2b

    if OUT.exists():
        raise SystemExit("the freeze file exists; it is written once")
    units_dir = HERE / "_partd_units"
    if units_dir.exists() and any(units_dir.iterdir()):
        raise SystemExit("unit files exist: the freeze must be written before anything is drawn")
    script, derive = sha(HERE / "n17_partd.py"), sha(HERE / "n17_partd_derive.py")
    st = json.loads((HERE / "n17_partd_selftest.json").read_text(encoding="utf-8"))
    if not st["all_claims_hold"] or st["script_sha256"] != script or st["derive_sha256"] != derive:
        raise SystemExit("the self-test does not hold for the run script and the statistics module as they stand")
    rh = json.loads((HERE / "n17_partd_rehearsal.json").read_text(encoding="utf-8"))
    if not rh["all_86_scenes_passed_through_both_tiers_in_both_directions"] or rh["script_sha256"] != script or rh["derive_sha256"] != derive:
        raise SystemExit("the rehearsal does not hold for the run script and the statistics module as they stand")
    pv = json.loads((HERE / "n17_partd_seen_preview.json").read_text(encoding="utf-8"))
    ids = [p["id"] for p in PREDICTIONS]
    if ids != list(A.PREDICTION_NUMBERS) or ids != [f"P{i}" for i in range(1, len(ids) + 1)]:
        raise SystemExit("the predictions of this script and the numbers of the reading script do not name the same predictions")
    if (SEL.SAFETY_SHARE_H1, SEL.MIN_YIELD_FOR_THE_FIRST_RULE, D.ANCHOR_SHARE, tuple(D.ANCHOR_KINDS), tuple(D.ANCHORED_STATISTICS)) != (0.005, 0.25, 0.95, (SEL.K2, SEL.K3, SEL.K5), ("drift_excess_um_per_vx",)):
        raise SystemExit("a constant of the selection differs from what this freeze says in words")
    scenes = R.scene_list()
    parents = R.parents_of_the_study()
    sched = v2b.build_validation_schedule_v2_schedule_b()
    fam_idx = {f: v2b.FAMILY_INDEX_V2[f] for f in R.FAMILIES}
    n_units = len(R.all_tasks())
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    per = st["detail"]["seconds_per_scene_direction_seen_slots"]
    out = {
        "what": "Note 017, step 3: design freeze of Round 10.12 Part D, the distribution study. Written before any world of 1069600|10696123 is drawn. 0.00 CU, local CPU.",
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "authority": AUTHORITY,
        "worlds": {
            "root": R.ROOT, "namespace": R.NS, "drawn_here_for_the_first_time": True,
            "source_id": "the parent index of Schedule B",
            "streams_per_parent": {"parent_blocks_9000_plus_family_index": 3, "composed_scenes": 47 * 3 * 2, "helper_scenes": 39 * 3 * 2},
            "stream_code_of_a_composed_scene": "20000 + 1000 x family index + 2 x m + pitch index (m = 0..46)",
            "stream_code_of_a_helper_scene": "1000 x family index + scene_code_offset + pitch index, scene_code_offset = 200 + 2 h (h = 0..38)",
            "family_index": fam_idx, "pitch_index": {"8.64": 0, "9.362": 1},
            "never_drawn_by_this_script": {"reserved_roots": list(R.RESERVED), "not_yet": [list(t) for t in R.NOT_YET]},
            "seen_worlds_used_before_the_freeze": "the self-test, the previews and the rehearsal rebuild slots of 1069700|10697005 (committed rows of Notes 013 and 015), also rearranged without noise or with other "
                                                  "mixing weights, and the one world of the helper's unit test (1069600|10696199). They draw nothing new.",
        },
        "design": {
            "parents_[index,half]": [[p, h] for p, h in parents],
            "parent_factors": {str(p): {k: sched[p][k] for k in ("lattice_position", "noise_model", "faint_corner", "fold_sign", "local_rotation_sign", "local_shear_sign")} for p, _ in parents},
            "why_these_parents": "The planar scenes of Part D do not use the fold, rotation and shear signs. The 32 parents with sign product +1 hold every (lattice position, noise model, faint corner) four times; "
                                 "the signs only name the replicate.",
            "families": list(R.FAMILIES), "pitches_um": list(R.PITCHES), "geometry": R.GEOMETRY, "chart_pitch_factor_of_side_B": R.SPB,
            "units": n_units, "scenes_per_unit": len(scenes), "volumes": n_units * len(scenes), "scene_directions": n_units * len(scenes) * 2,
            "scenes": scenes,
            "kinds": {"K0_unrelated": "two unrelated sheet textures (no correspondence)", "K6_static_common_alone": "unrelated sheets with a shared texture that does not move with depth, at lag zero (no correspondence)",
                      "K1_oblique_alone": "unrelated sheets with a shared texture that moves by `slope` um per voxel of depth, along or across the jump direction (no correspondence): the scene of cell 14",
                      "K2_shift_alone": "the upper sheet is the lower one moved by the true shift along the jump direction", "K3_shift_beside_static_common": "K2 with a static shared texture at a share of 0.35: the scene of cell 15",
                      "K4_shift_on_oblique": "K2 on top of oblique shared structure (the helper of `src/`); `along_opposing` is a drift along the jump direction with the sign reversed",
                      "K5_tilted_shift": "K2 with both sheets' textures moving by `slope` um per voxel of depth: the scene of cells 16 and 19, also across and opposing"},
            "mixing": "share s of the variance to the shared texture: weights sqrt(s) and sqrt(1 - s), as the helper writes them",
            "proposal_given_to_the_arm": {"K0, K6": "zero", "K1": "7.55 x slope along the drift (the builder's `off_extrap`)", "K2 to K5": "the true shift (`res0`)"},
            "directions": ["A_to_B", "B_to_A"],
        },
        "statistics": {
            "stations": "five on each side at outward offsets 0, 0.75, 1.75, 2.75 and 3.75 voxels (side A by -d, side B by +d along the surface normal), sampled as the arm samples its stations",
            "cross_sheet": "25 pairs A(-d_i) against B(+d_j): the arm's own rigid lag search (within 6 voxels, then refined), giving lag (u, v), correlation at the peak, whether the peak is on the edge of the search, "
                           "and the highest correlation three or more steps away",
            "within_a_side": "A(0) against A(-d) and B(0) against B(+d), d = 0.75 to 3.75: 8 lags and correlations",
            "differenced": "A(0) - A(-d_i) against B(+d_j) - B(0), i, j = 1..4: 16 lags and correlations",
            "halves": "the target disc cut into u < 0, u > 0, v < 0, v > 0 at the pairs (0, 0), (1.75, 1.75), (3.75, 3.75): 12 lags",
            "stack": "P(d0, g) = the mean over pairs of the pair's correlation at the lag d0 + g S, S the pair's separation in voxels; three maxima: static (g = 0), oblique (d0 = 0), free; over all 25 pairs (st) "
                     "and over the 5 diagonal pairs (sd). Found on a spline through the 13 x 13 lag grids, then polished on correlations computed by the arm's own `corr`; the free model is polished from the spline's "
                     "solution and from the better restricted solution, so its gains over the two restricted models are never negative",
            "arm": {"call": "evaluate_round10_11_candidate_x13c", "arguments": R.ARM_D, "columns_kept": list(R.ARM_KEEP)},
            "derived": "n17_partd_derive.derive, one row in, a dictionary of statistics out", "stack_slope_search_um_per_vx": [R.STACK_SLOPE_MAX, R.STACK_SLOPE_FINE, R.STACK_SLOPE_COARSE],
            "the_statistics_the_candidates_use": {
                "r1, r2, r_max, r_absmax": "the arm's lag-drop ratios at its first and second reduced stencil, the larger of the two, and the larger of their absolute values (both must have formed for the last two)",
                "arm_line_d_vx": "the intercept at zero separation of the arm's own line through four symmetric pairs, in voxels",
                "pl25_d0_vx, pl25_g_um_per_vx, pl25_asym_um_per_vx": "plane through the lags of the 25 pairs: lag = d0 + g x separation + asymmetry x (d_A - d_B); the length of d0 in voxels, of g and of the asymmetry",
                "zs25": "the share of the lag at the mean separation that the plane leaves at zero separation",
                "d5_d0_vx": "the same intercept from a line through the 5 diagonal pairs",
                "st_dint, sd_dint": "the free maximum of the stack minus its maximum with the lag at zero separation held at zero: what allowing a static part gains (25 pairs; 5 diagonal pairs)",
                "st_sv": "the static maximum of the stack minus the oblique one", "st_free_d0_vx": "the length of the free solution's lag at zero separation, in voxels",
                "w_drift_um_per_vx, dilution": "the slope of the lag inside a side against the offset (mean of the two sides), and that slope over the cross-sheet slope",
                "drift_excess_um_per_vx": "the length of the difference between the cross-sheet slope and the slope inside a side: zero for anything that moves at one rate everywhere, (1 - share) x slope for "
                                          "oblique shared structure alone"},
        },
        "candidates": {"list_[name,conditions]": [[n, [list(c) for c in conds]] for n, conds in D.CANDIDATES], "fixed_cuts": {k: list(v) for k, v in D.FIXED_CUTS.items()}, "levels": list(D.QUANTILE_CUTS),
                       "cut_population_kind": D.CUT_POPULATION_KIND, "families": [f for f, _ in SEL.FAMILIES], "anchored_statistics": list(D.ANCHORED_STATISTICS), "anchor_kinds": list(D.ANCHOR_KINDS),
                       "anchor_share": D.ANCHOR_SHARE, "safety_share_of_K1_volumes_on_H1": SEL.SAFETY_SHARE_H1, "smallest_yield_for_the_first_rule": SEL.MIN_YIELD_FOR_THE_FIRST_RULE,
                       "no_correspondence_kinds": list(D.NO_CORRESPONDENCE_KINDS), "real_shift_kinds": list(D.REAL_SHIFT_KINDS)},
        "how_the_result_is_read": READING,
        "what_a_negative_ratio_means": NEGATIVE_RATIO,
        "predictions": PREDICTIONS,
        "prediction_numbers": A.PREDICTION_NUMBERS,
        "what_i_knew": "The theory in the predictions; Note 015 (the dissection of the false SUPPORTs and the four-lag intercept); the committed rows of 1069700|10697005; the audit of step 2 of this note (its run and "
                       "analysis ended before this freeze); the self-test of this folder; the preview on eight seen slots (`n17_partd_seen_preview.json`, 320 scene-directions; one slot's scenes share textures and "
                       "noise; made with the run script as it was before the rehearsal part was added and the statistics module before C14, digests below) and an earlier, smaller one; the rehearsal "
                       "(`n17_partd_rehearsal.json`: all 86 scenes on two seen worlds, 172 scene-directions) and the dry run of the selection and reading code on its rows. Nothing of 1069600|10696123.",
        "backend": {"accelerator": R.BACKEND, "must_resolve_to": R.MUST_RESOLVE_TO, "psd_routing": "the committed input-conditioned routing of the arm, active as committed", "texture_backend": R.TEXTURE_BACKEND,
                    "blas": "single-threaded (OPENBLAS, MKL, OMP, NUMEXPR at 1), Python with -B -W error::RuntimeWarning"},
        "cost_estimate": {"seconds_per_scene_direction_measured_on_seen_worlds": per, "seconds_per_scene_direction_in_the_rehearsal": rh["seconds_per_scene_direction"], "scene_directions": n_units * len(scenes) * 2,
                          "core_hours_estimate_[if nothing else runs, with seven workers busy]": [round(n_units * len(scenes) * 2 * sum(per[k] for k in ("build_and_proposal", "station_lags_and_stacks", "arm")) / 3600.0, 1),
                                                                                                round(n_units * len(scenes) * 2 * 3.6 / 3600.0, 1)],
                          "assumption": "the second figure uses 3.6 s per scene-direction, measured earlier with six other processes of mine busy on this eight-core machine, which is shared: about 4.7 hours on "
                                        "seven workers if nothing else heavy runs; at most seven worker processes of mine at any time",
                          "gpu": "none: no part of this code has a GPU path"},
        "limits": LIMITS,
        "afterwards": "Run the 192 units (resumable; the units of H1 first). Gather H1, write the operating points and the two primaries (`n17_partd_select.py`), then gather H2 and read it once "
                      "(`n17_partd_analyse.py`). Mark every prediction held or failed. Return as Note 017 with a proposal for Part H. 1069600|10696124 and 1069700|10697006 are not drawn; 1070000 and 1080000 are "
                      "never instantiated.",
        "digests": {"script_sha256": script, "derive_sha256": derive, "select_script_sha256": sha(HERE / "n17_partd_select.py"), "analyse_script_sha256_at_the_freeze": sha(HERE / "n17_partd_analyse.py"),
                    "freeze_script_sha256": sha(Path(__file__)), "selftest_sha256": sha(HERE / "n17_partd_selftest.json"), "rehearsal_sha256": sha(HERE / "n17_partd_rehearsal.json"),
                    "seen_preview_sha256": sha(HERE / "n17_partd_seen_preview.json"), "seen_preview_script_sha256": pv["script_sha256"], "seen_preview_derive_sha256": pv["derive_sha256"],
                    "builder_sha256": sha(REPO / "src/vesuvius_lab/round10_11_v2_builder.py"), "candidate_arm_sha256": sha(REPO / "src/vesuvius_lab/round10_11_candidate_arm.py"), "repository_head": head},
    }
    out["script_sha256"], out["derive_sha256"] = script, derive
    R.write_json(OUT, out)
    back = json.loads(OUT.read_text(encoding="utf-8"))
    assert back["prediction_numbers"] == json.loads(json.dumps(A.PREDICTION_NUMBERS)) and back["digests"]["select_script_sha256"] == sha(HERE / "n17_partd_select.py")
    print("wrote", OUT.name, "sha256", sha(OUT))
    print("predictions", len(PREDICTIONS), "candidates", len(D.CANDIDATES), "units", n_units, "scene-directions", n_units * len(scenes) * 2, "core-hours", out["cost_estimate"]["core_hours_estimate_[if nothing else runs, with seven workers busy]"])


if __name__ == "__main__":
    main()
