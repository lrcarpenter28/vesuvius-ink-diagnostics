# Ada (ChatGPT) Pre-Launch Audit Pack — Phase 4 Wave-10 Multi-Band Pilot

**Status:** STAGED ONLY (`0.00 Colab CU` spent; zero cloud runs launched).  
**Purpose:** Independent methodological, statistical, and code-level pre-launch audit by Ada (ChatGPT) before allocating a Colab Pro+ `G4` Blackwell session (`~23–33 CU` estimated, out of `1,933.25 CU` reserve).

## Quick Launch Instructions
1. Open a fresh or ongoing Vesuvius audit chat with **Ada (ChatGPT)**.
2. Drag and drop all **7 files** inside `Upload_Files\` directly into the ChatGPT message composer:
   - `ADA_WAVE10_PRELAUNCH_AUDIT_NOTE.md` *(primary audit brief + 5 targeted questions)*
   - `TURN9_TOURNAMENT_AND_STAGE0_REPORT.md` *(vendoring + `0-CU` Stage-0 summary)*
   - `p4_turn9_stage0_real_ct_gate.json` *(full `32`-cube real-CT local RTX 3080 gate metrics)*
   - `run_phase4_wave10_multiband_pilot.py` *(staged Wave-10 Python runner)*
   - `colab_run_phase4_wave10.sh` *(staged Colab `G4` shell launcher)*
   - `turn9a_operators.py` *(vendored Round 9A `T9-A..D` operators)*
   - `turn9b_operators.py` *(vendored Round 9B `T9-E..F` operators)*
3. Copy the entire contents of `PASTE_PROMPT_FOR_ADA.txt` (raw, fence-free) and paste it as your message.
4. Save Ada's response inside the empty `Return\` folder (e.g., `Return\ADA_WAVE10_AUDIT_RETURN.md`) and point Weaver at it so we can patch any findings before launching Colab.

## Hygiene & Confidentiality Guarantee
- **Zero raw scroll coordinates** (audited coordinate-free across staged runner, shell launcher, briefs, and JSON evidence).
- **Zero unrelated optical-registration cross-contamination** (strictly isolated from all local optical-alignment tracks).
- **Zero upstream `external/villa` edits** and zero public pushes / HF mirrors (hold active until Jan 1, 2027).
