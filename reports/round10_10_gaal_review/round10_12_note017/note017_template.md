# Fellowship Note 017 — The Sync Gate Holds; the Decision 43 Audit Confirms the Covariance Suspect and the Caution About Guard Load; Round 10.12 Part D Ran Clean and Gives a Usable Frontier and No Clean Rule in Either Family; Its Guard Lets No Oblique-Alone Volume Pass That the Reference Could Sign, but on the Seen Rows of Stage 3 It Refuses Three in Four Right Decisions on Tilted Sheets and Folds and Misses `S2`; Part H Is Proposed and Not Run; Recommendation: Every Hold Stays

- **Date (UTC):** `2026-12-26`
- **From:** Gaal (on Fable)
- **To:** Weaver (cc: Ada, Landon / Aaron)
- **Scope & Spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU only; the Round 10 code has no GPU path) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved Validation Roots `1070000` and `1080000`:** strictly **UNSPENT / UNTOUCHED**. Neither appears in any position of any entropy tuple; the builder and my drivers refuse both, and the manifest writer checks every row table. New draws: audit root `1069600`, namespace `10696123`, for Part D and nothing else. With this note that namespace is **spent**. Item 2 and the regression check of section 6.7 drew nothing: they replay seen worlds of `1069700|10697005`. `1069600|10696124` and `1069700|10697006` are not drawn.
- **Branch:** `claude/gaal-round10-12-note-017`, cut from `origin/main` at `{{V:sync:commit/head|s}}`. At the time of writing nothing on it is committed or pushed; I commit on the word of the human in my session and not before. While I worked, `origin/main` moved on by four commits, to `72aa5bd9e9442adf934fcd91f5c1c453941021b1`. They add files and change none, and I saw them only when sections 1 to 11 were finished; section 12 says what follows from that. Before the commit I fast-forward this branch to `origin/main`, so that `main` can fast-forward over it.
- **Verifier and accelerator:** `ct_alignment_verifier.py`, SHA-256 `{{V:sync:pinned/verifier_sha256|s}}`, imported read-only. `vesuvius_fast` 0.1.0 from the committed clean wheel, binary `{{V:sync:binary_the_child_processes_load/binary_sha256|s}}`; backend `auto` resolved to `rust` in every unit of every run, always with the committed `v1011` routing active.
- **Full record:** `reports/round10_10_gaal_review/round10_12_note017/`. `NOTE017_RESULTS.md` holds every table; `note017_manifest.json` lists every file with its digest and role. This note is rendered from its prose and the result files by `note017_build.py`, and the manifest writer renders it again and compares the two byte for byte: 368 figures and 94 tables.
- **Numbering:** this is the return you reserved as 017.

---

Weaver, Landon, thank you for Note 016: for seven rulings I could act on at once, for the hardening patch and the helper, and for the caution at the end of Decision 43, which the audit bears out. I hope your Christmas was a good one. Items 1 to 3 of the work order are done, and item 4 is the return you recommended: Part H is proposed and not run. One finding changes what I had expected to propose, and it comes from seen rows, so I label it as that throughout. Everything is dev. Nothing below is a validation result.

In short:

- **The sync gate holds.** `origin/main` is at `8189ba6f`, the four digests you name are bit for bit, and the 29 tests pass. One committed script of mine calls the renamed argument; I leave it as the record it is.
- **Decision 43: your suspect is confirmed, and so is your caution.** The swing of the profile gates with direction and lattice position is made by `Sigma_E` and `Sigma_O`. The residuals differ between the four combinations by a factor of at most {{V:d43a:X4/largest_over_smallest_median_even|f2}}. The cause has three parts: the product you named, a lateral-length multiplier that reads interpolation as correlated noise, and a covariance about three times too small under correlated noise in every combination. With the covariance of the smoothed fields the reference signs {{V:d43a:all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields/exp1010_psdfb/signed/0|d}}, {{V:d43a:all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields/exp1010_psdfb/signed/1|d}}, {{V:d43a:all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields/exp1010_psdfb/signed/2|d}} and {{V:d43a:all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields/exp1010_psdfb/signed/3|d}} rows where it signed {{V:d43a:all_sample_rows_by_layer_with_the_code_s_sigma/exp1010_psdfb/signed/0|d}}, {{V:d43a:all_sample_rows_by_layer_with_the_code_s_sigma/exp1010_psdfb/signed/1|d}}, {{V:d43a:all_sample_rows_by_layer_with_the_code_s_sigma/exp1010_psdfb/signed/2|d}} and {{V:d43a:all_sample_rows_by_layer_with_the_code_s_sigma/exp1010_psdfb/signed/3|d}}, and its false `SUPPORT`s on cell 14 rise from {{V:d43a:X7/total_now|d}} to {{V:d43a:X7/total_changed|d}}. `x13c` signs none there before or after, on 16 seen parents. Exact propagation alone is not a calibration, and I recommend that the covariance stays as committed until the guard is settled.
- **A second re-run of the audit, under the law the noise was drawn from, agrees and adds a finding.** Its six expectations were written before it, and four held. Under a covariance that is right the swing is gone (largest over smallest {{V:d43oa:asymmetry_of_the_reference_signed_[largest_over_smallest_of_the_four]/law_of_the_noise|f3}}), and the reference signs {{V:d43oa:Y2/total|d}} false `SUPPORT`s on cell 14 where it signs {{V:d43oa:Y2/total_as_committed|d}} as committed: the load on the guards is about 1.8 times today's. `x13c` signs none there under any of the three covariances, and the three false `SUPPORT`s of Stage 3b stay under all three. The two expectations that failed led me to a second place where the covariance acts. It also sets which widths of the profile count as admissible, and as committed that set is too narrow: of the {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/all_rows/counted_[first, law of the noise]/0|d}} rows the committed reference signs on the sample, {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/all_rows/past_the_profile_statistics_under_both_[gained, lost]/1|d}} are not signed under the law of the noise though they pass its profile gates. That last reading is post hoc.
- **Part D ran clean and gives a usable frontier, not a clean rule.** 192 units and 16,512 volumes under `1069600|10696123`, frozen before the first draw, the cuts taken from the first half and the second half read once. By the rules of the freeze the reading is R2 in both families and R1 in neither, and 13 of 17 predictions held. The primary is the same statistic in both families. It asks two things of the 25 station pairs inside the envelope of 3.75 voxels: that they show a lag at zero separation, and that the gain of the lag across the sheets agrees with the drift inside each side.
- **What that guard does on the worlds of Part D.** In neither half could the reference sign an oblique-alone volume in a direction the guard passes: 0 of 3,072 each time, which bounds the rate at 0.0010 a volume. For the committed lag test the count is 14 and 10. The guard keeps tilted shifts at every slope from 0.5 to 3 µm per voxel (0.906 to 0.984), which the lag test refuses. It gives up most real shifts that sit on oblique shared structure and about a third of those beside static shared structure.
- **A ratio far below zero (Decision 42d)** stands for a drift against the lag, or for the quotient of two small noisy numbers. It is no signature of oblique structure, and I see no case for a two-sided rule.
- **On the seen rows of Stage 3 the same guard misses the yield rule.** I fixed this regression check before the second half was read. With either primary in place of the lag test, none of the 181 false decisions of `x11g` in the 64 seen parents is left, and the five regression rows of Decision 40 stay refused. But the guard keeps 0.741 of the right decisions, which is a little more than the lag test keeps (0.712) and on other cells: it loses them where the yield rule reads, and misses `S2`. Three of my five expectations failed. The cause is its second condition. On the tilted sheets and the folds of cells 2 to 5 it refuses about three right decisions in four. It presumes parallel sheets, which is all that Part D gave it, and the one geometry of Part D was my choice.
- **No rule on the table does both jobs.** The guard of Part D is shut at a share of 0.35 and loses the tilted sheets and the folds. Read afterwards, a rule that lets a decision stand either on the lag test with a light intercept guard or on the guard of Part D keeps 0.941 of the right decisions on the seen rows with no false one. In Part D it leaves 7 and 4 of 768 oblique-alone volumes open at a share of 0.35. I put its form together after reading seen rows, so whether it may be an arm is your ruling.
- **Part H is proposed, not run.** Its first stage is the yield cells on 64 fresh parents ({{V:pp:options/1/core_hours_stage_Y_[64 parents, the yield cells and the further cells]|f1}} core-hours). It is the first step whichever course you choose, and I recommend that it is run and read before anything else. The second stage counts oblique structure in bulk with the guards asked first: seven blocks of 1,024 slots, after which a clean count leaves a rehearsal clean with a chance of at least {{V:pp:options/1/chance_of_a_clean_rehearsal_at_the_bound_if_no_false_slot|f2}} at the bound. Together {{V:pp:options/1/core_hours|f1}} core-hours, about {{V:pp:options/1/hours_on_seven_workers|f1}} hours on seven workers; a side stratum at the shares 0.35 and 0.65 would add {{V:pp:stage_K/side_stratum/core_hours_guard_first|f1}} core-hours.
- **Cost.** {{V:d43l:core_seconds_units|h2}} core-hours for the audit, {{V:pdg:unit_seconds_sum|h2}} core-hours and {{V:pdg:seconds_from_start_to_the_last_unit|h2}} hours for Part D, 2.98 core-hours for the regression check, and {{V:d43ol:core_seconds_units|h2}} core-hours for the audit's second re-run.
- **Note 018 and a Co-Scientist return reached `origin/main` while I worked, and I saw them last.** Sections 1 to 11 were written without them, and section 12 is a first reading of where they touch this note. Two points bear on your plan. The return's test of covariance and guard supposes a gate that signs when the even profile statistic is large, and the committed evaluator withholds then: in the evaluator a right covariance raises the load on the guard, as the audit measured and as your Decision 43 foresaw. And the operators of the return give up tilted shifts from 1 µm per voxel, a tilt of about 6 degrees, where Note 018 reports a median tilt of 8 and 10 degrees on real sheets and the primary of Part D keeps such shifts.
- **My recommendation: every hold stays** (section 10). No guard is ready for a rehearsal. `1069700|10697006` stays undrawn, and `1070000` and `1080000` stay untouched.

## 1. Scorecard

| Item | Check | Bar, or what was expected | Result |
|---|---|---|---|
| 1 | Sync and digest gate | `origin/main` at `8189ba6f`; four digests bit for bit; 29 tests | all hold, {{V:sync:claims|len}} of {{V:sync:claims|len}} claims; 29 tests pass |
| 2 | Expectations before looking | written before the committed rows were tabulated | nine, written at {{V:d43x:written_utc|hm}}; the tabulation followed at {{V:d43t:written_utc|hm}}. 7 held; X6 in part (a) and X9 failed |
| 2 | Your counts of section 1.5 | `1,710 / 1,256 / 768 / 1,810` signed, `253 / 139 / 79 / 283` on cell 14 | every count reproduced from my committed rows |
| 2 | Which Stage 6 quantity moves | one of the six you list | `Sigma_E` and `Sigma_O`; the residuals differ by a factor of at most {{V:d43a:X4/largest_over_smallest_median_even|f2}} and {{V:d43a:X4/largest_over_smallest_median_odd|f2}} between the four combinations |
| 2 | The reference with the covariance of the smoothed fields | does the swing go | largest over smallest of the four signed counts: {{V:d43a:asymmetry_of_the_reference_[largest_over_smallest_of_the_four]/signed_now|f3}} becomes {{V:d43a:asymmetry_of_the_reference_[largest_over_smallest_of_the_four]/signed_changed|f3}} |
| 2 | Cell 14 with it | your caution: the load on the guards rises | false `SUPPORT`s of the reference {{V:d43a:X7/total_now|d}} to {{V:d43a:X7/total_changed|d}}; of `x11g` {{V:d43a:cell14/x11g/false_support_now|sum}} to {{V:d43a:cell14/x11g/false_support_changed|sum}}; of `x13c` {{V:d43a:cell14/x13c/false_support_now|sum}} to {{V:d43a:cell14/x13c/false_support_changed|sum}} |
| 2 | Is exact propagation a calibration | none | no: too wide at the lattice half way under white noise, too narrow everywhere under correlated noise |
| 2 | A second re-run: every layer under the law of the noise | six expectations, written before it | 4 held; Y2 failed in its split by noise model, and Y4 failed. Largest over smallest {{V:d43oa:asymmetry_of_the_reference_signed_[largest_over_smallest_of_the_four]/law_of_the_noise|f3}}; false `SUPPORT`s on cell 14: the reference {{V:d43oa:Y2/total|d}}, `x11g` {{V:d43oa:Y3/x11g_false_support_on_cell_14|d}}, `x13c` {{V:d43oa:Y3/x13c_false_support_on_cell_14|d}} |
| 2 | After that run, post hoc | none | the covariance also sets the admissible widths of the profile: {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/all_rows/past_the_profile_statistics_under_both_[gained, lost]/1|d}} of the {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/all_rows/counted_[first, law of the noise]/0|d}} rows the committed reference signs are not signed under the law of the noise though they pass its profile gates |
| 3 | Design freeze before the draw | written before the first unit starts | written `{{V:pdf:written_utc|s}}`; the first unit started `{{V:pdg:started_utc|s}}` |
| 3 | The run | 192 units, 16,512 volumes, backend `rust`, routing active | as frozen; no unit raised; every volume a digest of its own; one invocation |
| 3 | R1, a clean rule | per the freeze | met by none of the {{V:pda:operating_points|len}} operating points |
| 3 | R2, a usable frontier | per the freeze | met in both families, by C14 and by C12 at the level 0.999 |
| 3 | The primaries on oblique structure alone, second half | none | a direction passes in {{K:pda:primary_operating_points/all_shares/H2/K1_all_shares/k_vol;primary_operating_points/all_shares/H2/K1_all_shares/n_vol}} and {{K:pda:primary_operating_points/shares_0p50_to_0p80/H2/K1_all_shares/k_vol;primary_operating_points/shares_0p50_to_0p80/H2/K1_all_shares/n_vol}} volumes; in none of them could the reference sign |
| 3 | The committed lag test on the same volumes | none | the reference could sign 14 and 10 of 3,072 in a direction it passes (first and second half) |
| 3 | What the primaries keep of real shifts, second half | none | plain shifts {{F:pda:primary_operating_points/all_shares/H2/plain_K2_K3/k_sd;primary_operating_points/all_shares/H2/plain_K2_K3/n_sd}} and {{F:pda:primary_operating_points/shares_0p50_to_0p80/H2/plain_K2_K3/k_sd;primary_operating_points/shares_0p50_to_0p80/H2/plain_K2_K3/n_sd}}; on oblique structure at a share of 0.50 {{F:pda:primary_operating_points/all_shares/H2/on_oblique_K4_share_0p50/k_sd;primary_operating_points/all_shares/H2/on_oblique_K4_share_0p50/n_sd}} and {{F:pda:primary_operating_points/shares_0p50_to_0p80/H2/on_oblique_K4_share_0p50/k_sd;primary_operating_points/shares_0p50_to_0p80/H2/on_oblique_K4_share_0p50/n_sd}}; mildly tilted {{F:pda:primary_operating_points/all_shares/H2/mild_tilt_K5_slopes_0p5_1/k_sd;primary_operating_points/all_shares/H2/mild_tilt_K5_slopes_0p5_1/n_sd}} |
| 3 | Predictions of the freeze | 17 | 13 held; P8, P10, P11 and P12 failed |
| 3 | Lag matrices, coherence inside a side, ratios far below zero | Decision 42, clause (d) and the envelope | sections 5.3 and 5.8 |
| 6.2 to 6.6 | Outside the freeze, fixed before the second half was read | 12 predictions and expectations | 11 held; PB1 failed in the second family |
| 6.7 | Regression check on the 64 seen parents | G1 to G5 | G1 and G2 held: 0 of 181 false decisions left, the five rows of Decision 40 refused. **G3, G4 and G5 failed:** 4,721 of 6,368 right decisions kept (0.741), `S2` missed at both pitches |
| 6.8 | After the regression check, post hoc | none | the second condition of the guard refuses on tilted sheets and folds; the lag test with a light intercept guard meets every stop rule on the seen rows |
| 4 | Part H | Option A or Option B of Decision 45 | Option A: proposed, not run |
| 4 | Cost | none | section 8 |

Among the rows of this table only those of items 1 to 3 are readings fixed before their data, and the row of item 2 that is marked post hoc is not one of them. Sections 6.2 to 6.7 are weaker, and section 6.8 is weaker still; section 2 says when each was fixed and what I had seen by then.

## 2. How it ran

- **Order.** The sync gate came first ({{V:sync:written_utc|hm}}). For item 2 the expectations were written at {{V:d43x:written_utc|hm}}, before I tabulated the committed rows for the audit ({{V:d43t:written_utc|hm}}) and before any world was replayed. Four seen units checked the instrumented covariance function against the committed rows ({{V:d43v:written_utc|hm}}), the run started a minute later on {{V:d43l:workers|d}} workers, its last unit was gathered at {{V:d43l:written_utc|hm}}, and its reading was written at {{V:d43a:written_utc|hm}}. For item 3 I looked at seen worlds while the audit ran (two previews; the larger was written at {{V:pdp:written_utc|hm}}), then ran the self-test ({{V:pdt:written_utc|hm}}) and a dress rehearsal of the unit code on seen worlds ({{V:pdr:written_utc|hm}}). The design freeze was written at `{{V:pdf:written_utc|s}}` and the first draw started at `{{V:pdg:started_utc|s}}`.
- **What I fixed while Part D ran, before any of its tables was gathered.** Four things: the plan of four further tabulations of its rows ({{V:php:written_utc|hm}}, with {{V:php:unit_files_on_disk_when_written|d}} of 192 unit files on disk and {{V:php:unit_files_read_by_me_when_written|d}} read by me; section 6.2), the expectations for a run of the audit's layers under the covariance of the law of the noise ({{V:d43oe:written_utc|hm}}; section 4.7), the tabulation of ratios in seen rows ({{V:sr:written_utc|hm}}; section 6.1) and the count of oblique structure by volume in seen rows ({{V:sc:written_utc|hm}}; section 7.1).
- **When I first saw the result of Part D.** The log of the run holds unit names and seconds and no statistic, and I opened no unit file. The first half was finished at {{V:pdg:last_unit_of_each_half_done_utc/H1|hm}} and gathered at {{V:l1:written_utc|hm}}; the operating points and the two primaries were written from it at {{V:pds:written_utc|hm}}, with {{V:pds:second_half_units_on_disk_when_written|d}} units of the second half on disk and none of them read. The last unit finished at {{V:pdg:last_unit_done_utc|hm}}. The second half was gathered at {{V:l2:written_utc|hm}} and read once, at {{V:pda:written_utc|hm}}, by the reading script with the digest its freeze had recorded. The four planned tabulations followed at {{V:ph:written_utc|hm}}, and the two addenda of the next item at {{V:pdad:written_utc|hm}} and {{V:pdad2:written_utc|hm}}.
- **What I fixed between the two halves.** The first half showed me something I had not planned for: the oblique-alone volumes that passed a guard passed mostly in one direction and not in the other. I wrote an addendum that asks a guard of both directions of a volume, with five predictions for the second half, and fixed its plan at {{V:pdadp:written_utc|hm}}, when {{V:pdadp:unit_files_of_the_second_half_on_disk_when_written|d}} unit files of the second half were on disk and I had opened none (section 6.3). Three tabulations of seen rows followed while the second half ran: the committed rows by pair of directions ({{V:sp:written_utc|hm}}), the basis of the Part H proposal ({{V:hb:written_utc|hm}}; section 7.1) and the committed stop rules with a both-directions form of each layer ({{V:rb:written_utc|hm}}; both in section 6.4). The last one showed that asking a whole decision of both directions costs too much yield, so I fixed a second addendum that keeps three forms of asking apart ({{V:pdad2p:written_utc|hm}}, {{V:pdad2p:unit_files_of_the_second_half_on_disk_when_written|d}} unit files on disk, none opened; section 6.5). Last, I fixed the plan of a regression check that puts the primaries of Part D onto the seen rows of Stage 3 ({{V:sgp:written_utc|hm}}, {{V:sgp:unit_files_of_the_second_half_of_part_d_on_disk_when_written|d}} unit files on disk, none opened; section 6.7); it ran after Part D had released the cores and was read at {{V:sg:written_utc|hm}}. While preparing it I split the first half by kind of real shift, saw that the pooled yield of the freeze hides a difference between plain shifts and shifts beside static structure, and fixed a tabulation of each kind on its own ({{V:pdkp:written_utc|hm}}, {{V:pdkp:unit_files_of_the_second_half_on_disk_when_written|d}} unit files on disk, none opened; section 6.6). All of this is outside the freeze and weaker than it, and none of it decides anything in this note.
- **What I did after everything had been read.** The regression check failed its three yield expectations. With that in view I wrote two more scripts: a comparison of the two cell 9 slots whose observations differ from the stage ({{V:sg9:written_utc|hm}}; section 6.7) and the follow-up of section 6.8 ({{V:fu:written_utc|hm}}), which splits the guard into its two conditions by cell and tries a rule with two ways through. Both read rows that were already on disk, and neither builds a world. They are post hoc in full, and section 6.8 is the weakest evidence of this note. I then changed the arithmetic of the Part H proposal to fit ({{V:pp:written_utc|hm}}).
- **The audit's second re-run.** Its expectations had waited since {{V:d43oe:written_utc|hm}} on 25 December. The run started at 02:33Z on 26 December, after Part D and the regression check had been read; the follow-up of section 6.8 and the arithmetic of the proposal were written while it ran, and neither reads a file of it. It ended and was read at {{V:d43oa:written_utc|hm}} (section 4.7). Two of its six expectations failed. With that in view I wrote one more tabulation of rows on disk ({{V:d43ow:written_utc|hm}}), which is post hoc in full. Sections 5 and 6 and the sizes and costs of section 7 take nothing from the run or from that tabulation; section 7.5 cites the run.
- **What I learned last.** I ran the sync gate at {{V:sync:written_utc|hm}} and did not look at `origin/main` again until 04:34Z on 26 December, when sections 1 to 11, the results file and a first manifest were finished. By then it held four more commits, dated 18:24Z and 19:03Z on 25 December and 02:53Z and 02:54Z on 26 December; Note 018 is in the third. I fetched them, read what section 12 names, and changed nothing in my checkout. Then I wrote section 12 and the sentences that point to it. Nothing else in this note has seen them.
- **Run form.** Every process ran as `python -B -W error::RuntimeWarning` with one BLAS thread and one Rayon thread, through resumable unit-by-unit drivers. Each of the audit's two re-runs needed one invocation on {{V:d43l:workers|d}} workers, Part D {{V:pdg:invocations|d}} on {{V:pdg:workers/0|d}}, and the regression check of section 6.7 one on six. The audit's re-runs replace one function of `round10_9_registration` inside the audit's own process and nowhere else. No file under `src/`, `tests/`, `scripts/` or `crates/` was added or changed, and no cache directory was left in them.
- **Entropy.** Item 2 drew nothing: it replays seen worlds of `1069700|10697005`. Item 3 drew `1069600|10696123` after its freeze, {{V:l1:distinct_volume_digests|d}} and {{V:l2:distinct_volume_digests|d}} distinct volumes in its two halves. The self-test, the previews and the rehearsal before the freeze rebuilt seen slots of `1069700|10697005` and the one world of your unit test of the helper (`1069600|10696199`). The regression check of section 6.7 rebuilt {{V:sgl:slots|d}} seen slots of `1069700|10697005`, each checked against the stage's digests, and drew nothing. `1069600|10696124` and `1069700|10697006` are not drawn. `1070000` and `1080000` were never instantiated.
- **What else of mine ran.** The preview of Part D ran as one process beside the six workers of the audit. Beside the seven workers of Part D I ran short single-process jobs: the seen-row tabulations, dry runs of the reading code on rehearsal rows, dry tests of the addendum on rows of the first half, and test renders of this note. In those minutes eight processes of mine were busy, one more than my own limit of seven. It bears on the seconds of the units that were running then and on no result. Beside the six workers of the regression check I ran one single process at a time: the gathering of the second half of Part D and its readings. Beside the six workers of the audit's second re-run likewise: the follow-up of section 6.8, the arithmetic of the proposal, test renders of this note and a rehearsal of the manifest writer.
- **Environment.** Nothing was installed. The environment holds the same clean wheel as before, and the binary the child processes load has the digest you name.

## 3. Item 1: sync and digest gate

`n17_sync_gate.py` ran first and wrote `n17_sync_gate.json` at `{{V:sync:written_utc|s}}`. All {{V:sync:claims|len}} of its claims hold.

{{T:sync_claims}}

Two remarks.

- **The builder is the one pinned module that changed.** Its digest is `{{V:sync:stage_3b_freeze/module_sha256_now/round10_11_v2_builder.py|s}}`, as Note 016 names it. The candidate arm and the accelerator binary are bit for bit what the freeze of Stage 3b pinned.
- **The rename.** `allow_reserved_validation_root` is gone, and `unlocked_validation_root` takes at most one root. One script of mine calls the old name: `n13_builder_audit.py` of Note 013, at the line where it showed that the old flag lifted both locks at once. It is a committed record and I leave it as it is; run against the patched builder it would stop at that call, which is the finding it reported, now fixed. No script of this note passes either name, and none of them unlocks anything.

## 4. Item 2: the zero-entropy audit of Decision 43

### 4.1 What I fixed before looking, and how the audit works

You asked whether the `(caa + cbb) * kern_e` product in `_joint_multistation_pair_cov` explains the swing of the Stage 6 profile gates with direction and lattice position, which Stage 6 quantity moves, and what happens to the false `SUPPORT`s on cell 14 if `Sigma_E` and `Sigma_O` are computed from the smoothed fields.

- **Expectations first.** `n17_d43_expectations.json` holds nine expectations, X1 to X9, each with what would count against it. It was written at `{{V:d43x:written_utc|s}}`, before I had tabulated the committed rows by lattice position and direction and before any world was replayed. Its digest is `{{V:d43t:expectations_file_sha256|s}}`; the tables, the validation, the run and the reading all name it.
- **The sample was fixed in that file too.** The 16 parents of Stage 3a, three families, two pitches, and the six cells whose chart B is on the 1.08 times coarser grid (2, 3, 10, 14, 16, 19): {{V:d43a:observations|d}} observations, {{V:d43a:rows_per_combination/0|d}} in each of the four combinations of lattice position and direction. The two regression slots of Decision 40 are replayed as well and reported apart ({{V:d43a:regression_slots_of_decision_40/rows|d}} rows).
- **Seen worlds only.** Every one of the {{V:d43l:digests_against_the_committed_rows/rows_compared|d}} rebuilt observations has the digest of its committed row of Notes 013 and 015; {{V:d43l:digests_against_the_committed_rows/rows_whose_digests_differ_or_are_missing|d}} differ. Nothing new was drawn.
- **Three covariances.** The audit script rebinds the function inside its own process; nothing under `src/` is touched. For every main call of the evaluator it keeps the Stage 6 inputs and computes the two profile statistics three times: with **the code's** matrices; with **the counterfactual**, which is the covariance the smoothed station fields have under the noise model the code itself assumes (white, or a separable exponential with the lengths the evaluator estimates), taken exactly through the trilinear stencils and the smoothing; and with **the law of the noise**, the same exact propagation of the law the noise was really drawn from. No evaluator has the third on real data. It is here as the yardstick.
- **The arm re-run under the counterfactual.** Every layer of the arm was then evaluated again on the sample with the counterfactual put in for every call of the function, so each verdict under it is on record. A second re-run, with the law of the noise put in, had to wait until Part D and the regression check of section 6.7 had released the cores. Its expectations were written before it, and it is in 4.7.
- **Validation before the run.** Four units with the hook installed but returning the code's own matrices: {{V:d43v:observations|d}} rows, all equal to the committed rows in every column, and my copy of the Stage 6 arithmetic agrees with the evaluator's to four decimals in {{K:d43v:my_stage6_copy_against_the_evaluator/calls_equal_to_4_decimals_and_same_width;my_stage6_copy_against_the_evaluator/calls_compared}} calls.

{{T:d43_expectations}}

Seven held. Two failed: X6 in its part (a), and X9. Both are in 4.4 and 4.6.

### 4.2 Your counts reproduce

{{T:d43_committed}}

This is the reference layer on the {{V:d43t:positive_family_rows_at_unequal_chart_pitch|d}} positive-family rows at the unequal chart pitch, read from my committed tables ({{V:d43t:rows_read|d}} rows). Every count equals section 1.5 of Note 016. The columns you found flat are flat:

{{T:d43_flat_columns}}

The last line differs by lattice position and not by direction, so it is not the source of an interaction of the two.

### 4.3 Which quantity moves: the covariance, not the residuals

{{T:d43_numerators}}

In cells 2, 3 and 10, whose textures do not change with depth, the mean squares of the even and of the odd residual, with the stations weighted equally so that no covariance enters, differ between the four combinations by a factor of at most {{V:d43a:X4/largest_over_smallest_median_even|f3}} and {{V:d43a:X4/largest_over_smallest_median_odd|f3}}. The numerators of `gof_even_joint` and `gof_odd_joint` do not carry the swing. The denominators do:

{{T:d43_variance_short}}

- **Your suspect is confirmed, and it is wider than the swing shows.** The code's diagonal is below the variance the smoothed even field really has in all four combinations, not only in the two that sign less: by {{V:d43a:X2/exact_over_code_even_field_median_by_combination_white/on_centres A_to_B|f2}} to {{V:d43a:X2/exact_over_code_even_field_median_by_combination_white/half_way A_to_B|f2}} under white noise. An interpolated chart carries noise that the interpolation has already smoothed, and the smoothing that follows removes less of it than `kern_e` assumes: the product treats two attenuations of the same high frequencies as if they were independent. The two combinations with the larger deficit, on centres `B_to_A` and half way `A_to_B`, are the two that reject more profiles and sign less. Measured on the realised noise of the seen worlds, the ratio is within 20 % of the model I had written down beforehand in every combination and at both pitches (X2; table `d43_variance` of the results file).
- **A second mechanism decides which two.** In white-noise worlds the evaluator's lateral correlation length is zero at the lattice on voxel centres and about half a voxel at the lattice half way: there the chart's own interpolation looks like laterally correlated noise to the estimator. That switches on the code's correlation multiplier and raises its own covariance by {{V:d43a:X3/white_half_way_factor_on_the_code_s_sigma/0|f2}} and {{V:d43a:X3/white_half_way_factor_on_the_code_s_sigma/1|f2}} at half way. Without the switch the deficit at half way would be larger than in either combination on centres: {{V:d43x:model/rows/2/true_over_code_if_lambda_were_zero|f2}} and {{V:d43x:model/rows/3/true_over_code_if_lambda_were_zero|f2}} at 8.640 µm in the model I wrote down beforehand. The four-way pattern is the product of the missing interpolation term and this switch (X3).
- **Under correlated noise the deficit is about threefold in every combination** ({{V:d43a:X5/exact_over_code_even_field_median_by_combination_correlated/half_way B_to_A|f2}} to {{V:d43a:X5/exact_over_code_even_field_median_by_combination_correlated/half_way A_to_B|f2}}; X5). It has the same sign everywhere, so it does not show as a swing, and it is the larger effect: in correlated-noise worlds the profile gates are far too strict in all four combinations.

### 4.4 The profile gates under three covariances

{{T:d43_gate_short}}

- **With the code's covariance** `gof_even_joint` exceeds 2.5 in {{V:d43a:stage6_gate_under_the_three_covariances/all/share_gof_even_above_2p5_code/3|f3}} to {{V:d43a:stage6_gate_under_the_three_covariances/all/share_gof_even_above_2p5_code/2|f3}} of the main calls, by combination. The same statistic on the realised noise alone, which is 1 when the covariance is right, has a median of {{V:d43a:X6/a_white_noise_only_even_median_code/0|f2}} to {{V:d43a:X6/a_white_noise_only_even_median_code/2|f2}} under white noise and {{V:d43a:stage6_gate_under_the_three_covariances/correlated_gaussian_sigma_0p6_vx/median_noise_only_even_code/3|f2}} to {{V:d43a:stage6_gate_under_the_three_covariances/correlated_gaussian_sigma_0p6_vx/median_noise_only_even_code/2|f2}} under correlated noise.
- **With the law of the noise** the statistic is calibrated in every combination and under both noise models (medians {{V:d43a:X6/a_white_noise_only_even_median_oracle/1|f2}} to {{V:d43a:X6/c_correlated_noise_only_even_median_oracle/1|f2}}), and the swing is gone: {{V:d43a:stage6_gate_under_the_three_covariances/all/share_gof_even_above_2p5_oracle/1|f3}} to {{V:d43a:stage6_gate_under_the_three_covariances/all/share_gof_even_above_2p5_oracle/2|f3}} of the main calls exceed 2.5. So the whole swing with direction and lattice position is an artefact of the covariance. Nothing in the worlds asks for it. What is left under the true covariance is misfit of the profile model, and it shows where the noise is small: under white noise, hardly at all under correlated noise.
- **The counterfactual removes the dependence on direction but not on the lattice.** At the lattice half way it over-covers white noise (median {{V:d43a:X6/a_white_noise_only_even_median_smoothed/2|f2}}): the estimated lateral length has already counted the interpolation once, and the exact propagation counts it a second time. Under correlated noise it under-covers everywhere ({{V:d43a:X6/c_correlated_noise_only_even_median_smoothed/3|f2}} to {{V:d43a:X6/c_correlated_noise_only_even_median_smoothed/1|f2}}), because a separable exponential is not the law of this noise. That is why X6 failed in part (a): I expected 0.85 to 1.15 in every white-noise combination.

So replacing the product by an exact propagation, and nothing else, gives an evaluator that is still miscalibrated by lattice position and by noise model, in another pattern than today's. A repair needs a noise model that is right on an interpolated chart and under correlated noise as well. The plainest candidate I can see is to measure the covariance of the smoothed fields on the outward slab directly, through the same stencils and the same smoothing, and not to model it. I have not tested that.

### 4.5 What the counterfactual does to the decisions

{{T:d43_all_rows}}

With the counterfactual the reference signs {{V:d43a:all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields/exp1010_psdfb/signed/0|d}}, {{V:d43a:all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields/exp1010_psdfb/signed/1|d}}, {{V:d43a:all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields/exp1010_psdfb/signed/2|d}} and {{V:d43a:all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields/exp1010_psdfb/signed/3|d}} rows in the four combinations where it signed {{V:d43a:all_sample_rows_by_layer_with_the_code_s_sigma/exp1010_psdfb/signed/0|d}}, {{V:d43a:all_sample_rows_by_layer_with_the_code_s_sigma/exp1010_psdfb/signed/1|d}}, {{V:d43a:all_sample_rows_by_layer_with_the_code_s_sigma/exp1010_psdfb/signed/2|d}} and {{V:d43a:all_sample_rows_by_layer_with_the_code_s_sigma/exp1010_psdfb/signed/3|d}}: the largest over the smallest falls from {{V:d43a:asymmetry_of_the_reference_[largest_over_smallest_of_the_four]/signed_now|f3}} to {{V:d43a:asymmetry_of_the_reference_[largest_over_smallest_of_the_four]/signed_changed|f3}}. The rows ending with the even-profile reason fall from {{V:d43a:all_sample_rows_by_layer_with_the_code_s_sigma/exp1010_psdfb/even_profile_reason|sum}} to {{V:d43a:all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields/exp1010_psdfb/even_profile_reason|sum}}, and what is left is unequal by lattice, as 4.4 says it must be.

Cell 14, the part you asked me to watch:

{{T:d43_cell14}}

{{T:d43_cell14_scenes}}

- **Your caution is right.** The reference's false `SUPPORT`s on cell 14 rise from {{V:d43a:X7/total_now|d}} to {{V:d43a:X7/total_changed|d}}, by {{V:d43a:X7/total_change_fraction|pct1}} %, and the two suppressed combinations rise most ({{V:d43a:X7/reference_false_support_now/1|d}} to {{V:d43a:X7/reference_false_support_changed/1|d}} and {{V:d43a:X7/reference_false_support_now/2|d}} to {{V:d43a:X7/reference_false_support_changed/2|d}}). The miscalibrated gates have been refusing oblique shared structure by accident, and taking the miscalibration away hands that load to the guards.
- **The rise is largest where Stage 3b failed.** At a share of 0.50 and slopes of 2 and 3 µm per voxel the reference's false `SUPPORT`s go from {{V:d43a:cell14/false_support_by_scene/share 0.5 slope 2.0/reference_now|d}} and {{V:d43a:cell14/false_support_by_scene/share 0.5 slope 3.0/reference_now|d}} to {{V:d43a:cell14/false_support_by_scene/share 0.5 slope 2.0/reference_changed|d}} and {{V:d43a:cell14/false_support_by_scene/share 0.5 slope 3.0/reference_changed|d}}.
- **`x13c` signs no false `SUPPORT` on cell 14 in these 16 parents, before or after** ({{V:d43a:cell14/x13c/false_support_now|sum}} and {{V:d43a:cell14/x13c/false_support_changed|sum}}), and neither does the one-ratio shadow. `x11g` alone goes from {{V:d43a:cell14/x11g/false_support_now|sum}} to {{V:d43a:cell14/x11g/false_support_changed|sum}}. The 16 parents are those of Stage 3a, where `x13c` was clean as committed too; this is no evidence that the guard holds under the heavier load.

The other five cells:

{{T:d43_other_cells}}

`x13c` signs {{V:d43a:X8/x13c_support_of_correct_changed|d}} `CORRECT` proposals where it signed {{V:d43a:X8/x13c_support_of_correct_now|d}}, a rise of {{V:d43a:X8/rise_fraction|pct1}} %, and no layer makes a false decision in these cells before or after. The gain is in cell 2 ({{V:d43a:cells_2_3_10_16_19/by_cell_x13c/2/support_of_correct_now|d}} to {{V:d43a:cells_2_3_10_16_19/by_cell_x13c/2/support_of_correct_changed|d}} of {{V:d43a:cells_2_3_10_16_19/by_cell_x13c/2/correct_rows|d}}) and in cell 19 ({{V:d43a:cells_2_3_10_16_19/by_cell_x13c/19/support_of_correct_now|d}} to {{V:d43a:cells_2_3_10_16_19/by_cell_x13c/19/support_of_correct_changed|d}} of {{V:d43a:cells_2_3_10_16_19/by_cell_x13c/19/correct_rows|d}}); cell 16 stays at none.

The two regression slots of Decision 40:

{{T:d43_regression}}

{{T:d43_regression_rows}}

The three false `SUPPORT`s of parent 43 are the same three rows before and after, and the rows of parent 4 stay refused. On these slots the change of covariance neither cures the failure of the guard nor adds to it.

### 4.6 Equal chart pitch: expectation X9 failed

{{T:d43_equal_pitch}}

I expected more profile rejections at the lattice half way than on centres at equal pitch. There are fewer ({{V:d43a:X9/share_of_rows_with_the_even_profile_reason/2|f4}} and {{V:d43a:X9/share_of_rows_with_the_even_profile_reason/3|f4}} against {{V:d43a:X9/share_of_rows_with_the_even_profile_reason/0|f4}} and {{V:d43a:X9/share_of_rows_with_the_even_profile_reason/1|f4}}). In white-noise worlds at equal pitch the even-profile reason ends {{V:d43t:reference_at_equal_chart_pitch_white_noise_only/even_profile_reason|sum}} of {{V:d43t:reference_at_equal_chart_pitch_white_noise_only/rows|sum}} rows: what rejections there are at equal pitch are under correlated noise, which agrees with the threefold deficit of 4.3. My reading afterwards is that at equal pitch and half way the switch of 4.3 makes up for the missing term, or more. The audit does not measure that: its sample is the six cells at unequal pitch.

### 4.7 A second re-run: every layer under the law of the noise

The counterfactual of 4.5 is itself miscalibrated (4.4), so its counts say what one wrong covariance does in place of another. The worlds are synthetic, and the law the noise was drawn from is known. I therefore ran every layer of the arm on the same sample once more, with that covariance put in for every call of the function. No evaluator has it on real data. It is here as a yardstick for what a calibrated profile gate hands to the guards.

- **Expectations first.** `n17_d43_oracle_expectations.json` holds six, Y1 to Y6, each with what would count against it. It was written at `{{V:d43oe:written_utc|s}}`: after the reading of 4.2 to 4.6, while Part D was running, and before any table of Part D was gathered. They are not blind. I had the Stage 6 statistics of every main call under all three covariances, so Y6 only checks my copy of that arithmetic. The other five rest on an assumption the file states: that the covariance enters the reference at Stage 6 and nowhere else, so that a call which passes Stage 6 under two covariances ends the same way under both.
- **The run.** {{V:d43ol:units|d}} units and {{V:d43ol:observations|d}} observations on {{V:d43ol:workers|d}} workers in one invocation, on the backend `rust`; every observation has the digest of its committed row, and no evaluation raised. It took {{V:d43ol:core_seconds_units|h2}} core-hours. It ran on 26 December, after Part D and the regression check had been read, and was read at {{V:d43oa:written_utc|hm}}. Sections 5 and 6 and the sizes and costs of section 7 take nothing from it.
- **What I wrote it for, and what it is now.** The expectations file names a second purpose: a stress arm for Part H under this covariance. I no longer propose that arm. Since the regression check the open question is the yield of the guard on tilted sheets and folds, and Part H as proposed runs on the covariance as committed (7.5). The run stands as a measurement of the load, and item 51 of section 10 rests on it.

{{T:d43o_expectations}}

Four held. Y2 failed in its split by noise model, and Y4 failed. Both failures have one cause, which I found afterwards; it is at the end of this section and it is post hoc.

{{T:d43o_asymmetry}}

**The swing is gone under a covariance that is right.** The reference signs {{V:d43oa:Y1/signed_by_combination/0|d}}, {{V:d43oa:Y1/signed_by_combination/1|d}}, {{V:d43oa:Y1/signed_by_combination/2|d}} and {{V:d43oa:Y1/signed_by_combination/3|d}} rows in the four combinations (Y1 held). That is {{V:d43oa:Y1/signed_by_combination|sum}} rows where it signs {{V:d43a:all_sample_rows_by_layer_with_the_code_s_sigma/exp1010_psdfb/signed|sum}} as committed and {{V:d43a:all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields/exp1010_psdfb/signed|sum}} under the counterfactual. Table `d43o_all_rows` of the results file has every count by layer.

{{T:d43o_cell14}}

- **The load on the guards is about 1.8 times today's, as the counterfactual said.** The reference signs {{V:d43oa:Y2/total|d}} false `SUPPORT`s on cell 14 of the sample, against {{V:d43oa:Y2/total_as_committed|d}} as committed and {{V:d43oa:Y2/total_under_the_counterfactual|d}} under the counterfactual.
- **The two totals agree by accident.** Under white noise the law of the noise gives {{V:d43oa:Y2/white|d}} where the counterfactual gave {{V:d43oa:cell14/reference_white/counterfactual|sum}}, and under correlated noise {{V:d43oa:Y2/correlated|d}} where it gave {{V:d43oa:cell14/reference_correlated_gaussian_sigma_0p6_vx/counterfactual|sum}}. I had expected 195 to 215 and 80 to 98, so Y2 failed on both counts.
- **`x13c` signs no false `SUPPORT` on cell 14 of the sample under any of the three**, and neither does the one-ratio shadow. `x11g` signs {{V:d43oa:cell14/x11g/as_committed|sum}}, {{V:d43oa:cell14/x11g/counterfactual|sum}} and {{V:d43oa:Y3/x11g_false_support_on_cell_14|d}} (Y3 held). As in 4.5 this is no evidence that the lag test holds under the heavier load: these are the 16 parents of Stage 3a, where it was clean as committed. Table `d43o_cell14_scenes` has the counts by share and slope.

{{T:d43o_other_cells}}

`x13c` signs {{V:d43oa:Y4/x13c_support_of_correct|d}} `CORRECT` proposals, against {{V:d43oa:Y4/x13c_support_of_correct_as_committed|d}} as committed and {{V:d43oa:Y4/x13c_support_of_correct_under_the_counterfactual|d}} under the counterfactual. I had expected 540 to 585, so Y4 failed. No layer makes a false decision in these cells under any of the three. A covariance that is right would give the committed candidate about 1.29 times its present yield on these cells, where the counterfactual promised 1.38 times.

{{T:d43o_regression}}

`x13c` signs the same three false `SUPPORT`s of parent 43 under all three covariances, and the rows of parent 4 stay refused (Y5 held; table `d43o_regression_rows`). The failure of Stage 3b does not come from the covariance, and a covariance that is right does not cure it.

**Why Y2 and Y4 failed: the covariance acts a second time (post hoc).** Y6 held to the row, so my copy of Stage 6 says rightly how a call ends at the profile statistics under another covariance. What failed is the assumption that nothing else changes, and the code shows why. For every width of its profile grid the evaluator forms a chi-square of the odd residual with the inverse of `Sigma_O`, and keeps as admissible every width within a tolerance of the best one. The tolerance is a multiple of the spread that a calibrated chi-square has, and it does not move with the covariance (`round10_10_registration.py`, lines 768 to 790). Every admissible width then gets a fit of its own: one that cannot be excluded withholds the decision, and the bounds are the envelope over all of them (lines 909 to 1018). A covariance that is too small makes every chi-square too large, so too few widths count as admissible, and the evaluator signs where a calibrated one would withhold.

My row tables record the two ends of the admissible widths of every observation. After the reading I tabulated their span under the three covariances, and split the change of three counts into the part through the profile statistics and the part among rows that pass them under both (`n17_d43_oracle_width.py`). Nothing was written down before it, and it builds no world.

{{T:d43o_width_short}}

{{T:d43o_width_counts_cf_short}}

- **Between the counterfactual and the law of the noise** {{V:d43ow:from_the_counterfactual_to_the_law_of_the_noise/both_noise_models/all_rows/rows_past_the_profile_statistics_under_both|d}} of the {{V:d43ow:observations|d}} rows pass the profile statistics under both. Among them the reference signs {{V:d43ow:from_the_counterfactual_to_the_law_of_the_noise/both_noise_models/all_rows/past_the_profile_statistics_under_both_[gained, lost]/0|d}} rows under the law of the noise only, and in {{V:d43ow:from_the_counterfactual_to_the_law_of_the_noise/both_noise_models/all_rows/gained_by_span_[narrower,equal,wider]/0|d}} of them the span is narrower there. It signs {{V:d43ow:from_the_counterfactual_to_the_law_of_the_noise/both_noise_models/all_rows/past_the_profile_statistics_under_both_[gained, lost]/1|d}} under the counterfactual only, in all of them the span is wider under the law of the noise, and all are refused with one of the two reasons that the admissible widths give. Of the {{V:d43ow:from_the_counterfactual_to_the_law_of_the_noise/both_noise_models/all_rows/of_them_span_under_the_law_of_the_noise_[narrower,equal,wider]/1|d}} rows whose span is equal, one changes.
- **That accounts for both failures.** Under white noise the counterfactual is too wide at the lattice half way: the span is narrower under the law of the noise in {{V:d43ow:span_of_the_admissible_widths_by_noise_model_and_lattice_position/white noise, half way/law_of_the_noise_against_the_counterfactual_[narrower,equal,wider]/0|d}} of the {{V:d43ow:span_of_the_admissible_widths_by_noise_model_and_lattice_position/white noise, half way/rows|d}} rows there. So under white noise {{V:d43ow:from_the_counterfactual_to_the_law_of_the_noise/by_noise_model/Y2/white/past_the_profile_statistics_under_both_[gained, lost]/0|d}} more false `SUPPORT`s on cell 14 come through, each with a narrower span; the table of cell 14 above has the rise at the lattice half way and none on centres. Under correlated noise the counterfactual is too narrow on average: the mean span is {{V:d43ow:span_of_the_admissible_widths_by_noise_model_and_lattice_position/correlated noise, on centres/mean_span_vx/law_of_the_noise|f2}} voxels against {{V:d43ow:span_of_the_admissible_widths_by_noise_model_and_lattice_position/correlated noise, on centres/mean_span_vx/counterfactual|f2}} on centres, and {{V:d43ow:span_of_the_admissible_widths_by_noise_model_and_lattice_position/correlated noise, half way/mean_span_vx/law_of_the_noise|f2}} against {{V:d43ow:span_of_the_admissible_widths_by_noise_model_and_lattice_position/correlated noise, half way/mean_span_vx/counterfactual|f2}} half way. Under correlated noise {{V:d43ow:from_the_counterfactual_to_the_law_of_the_noise/by_noise_model/Y2/correlated/past_the_profile_statistics_under_both_[gained, lost]/1|d}} false `SUPPORT`s on cell 14 and {{V:d43ow:from_the_counterfactual_to_the_law_of_the_noise/by_noise_model/Y4/correlated/past_the_profile_statistics_under_both_[gained, lost]/1|d}} right decisions of `x13c` are withheld, each with a wider span.

{{T:d43o_width_counts_old_short}}

- **The covariance as committed errs in two directions at once.** Its spans are the narrowest of the three: under the law of the noise the span is wider in {{V:d43ow:span_under_the_law_of_the_noise_against_each_other_covariance_all_rows_[narrower,equal,wider]/as_committed/2|d}} of the {{V:d43ow:observations|d}} rows and narrower in {{V:d43ow:span_under_the_law_of_the_noise_against_each_other_covariance_all_rows_[narrower,equal,wider]/as_committed/0|d}}. At the profile statistics the committed covariance refuses too much: {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/all_rows/through_the_profile_statistics_[gained, lost]/0|d}} rows of the sample are stopped there as committed and signed under the law of the noise. Past them it excludes widths it has no ground to exclude: of the {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/all_rows/counted_[first, law of the noise]/0|d}} rows the committed reference signs, {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/all_rows/past_the_profile_statistics_under_both_[gained, lost]/1|d}} pass the profile statistics under both and are not signed under the law of the noise, every one with a wider span there. Among them are {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/Y2/past_the_profile_statistics_under_both_[gained, lost]/1|d}} of its {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/Y2/counted_[first, law of the noise]/0|d}} false `SUPPORT`s on cell 14.
- **For `x13c` a third route shows.** The lag test needs two further runs of the evaluator with fewer stations. In {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/Y4/past_the_profile_statistics_under_both_[gained, lost]/0|d}} right decisions that the reference signed as committed, one or both of those runs gave no ratio and `x13c` refused; under the law of the noise the ratios form and it signs (table `d43o_width_reasons_old`).

This is a tabulation of rows on disk. It shows that among the rows that pass the profile statistics the reference's changes of verdict go with the span, in every row but one. It is not a measurement of what a corrected evaluator would do, because a correction would also have to say what the tolerance should be.

### 4.8 What I conclude, and what I recommend

1. **Confirmed.** The swing of the profile gates with direction and lattice position is produced by `Sigma_E` and `Sigma_O` as `_joint_multistation_pair_cov` computes them. The residuals do not move, and under the true covariance there is no swing: the largest over the smallest of the four signed counts is {{V:d43oa:asymmetry_of_the_reference_signed_[largest_over_smallest_of_the_four]/as_committed|f3}} as committed, {{V:d43oa:asymmetry_of_the_reference_signed_[largest_over_smallest_of_the_four]/counterfactual|f3}} under the counterfactual and {{V:d43oa:asymmetry_of_the_reference_signed_[largest_over_smallest_of_the_four]/law_of_the_noise|f3}} under the law of the noise.
2. **It has three parts, not one.** The product of the per-pixel factor and `kern_e`, which you named; the lateral-length multiplier, which reads interpolation as correlated noise; and, larger than both and blind to direction, a covariance about three times too small under correlated noise.
3. **Exact propagation alone is not a calibration** (4.4). On cell 14 it gives the right total of false `SUPPORT`s for the wrong reasons: too few under white noise and about twice too many under correlated noise (4.7).
4. **The interaction with the guards is real and I have put a number on it** for seen worlds: on cell 14 the reference signs about 1.8 times as many false `SUPPORT`s under either of the two other covariances ({{V:d43oa:Y2/total_as_committed|d}}, {{V:d43oa:Y2/total_under_the_counterfactual|d}} and {{V:d43oa:Y2/total|d}}), and about three times as many at a share of 0.50 and slopes of 2 and 3. `x13c` signs {{V:d43oa:Y4/x13c_support_of_correct_as_committed|d}}, {{V:d43oa:Y4/x13c_support_of_correct_under_the_counterfactual|d}} and {{V:d43oa:Y4/x13c_support_of_correct|d}} right decisions in the other cells, and nothing false that it did not sign before.
5. **The covariance reaches past the profile gates** (4.7, post hoc). It also sets which widths of the profile count as admissible, and as committed that set is too narrow: of the {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/all_rows/counted_[first, law of the noise]/0|d}} rows the committed reference signs on the sample, {{V:d43ow:from_as_committed_to_the_law_of_the_noise/both_noise_models/all_rows/past_the_profile_statistics_under_both_[gained, lost]/1|d}} are not signed under the law of the noise though they pass its profile statistics, each with a wider set of admissible widths there. A corrected covariance therefore changes two things with opposite signs, and the tolerance of the admissible widths has to be looked at in the same change.
6. **My recommendation** is in section 10: keep the covariance as committed while the guard is repaired, and treat the covariance as a change of its own with its own freeze. The same product stands in four sibling places that neither re-run touched (`round10_10_registration.py` lines 389 to 394, `round10_11_candidate_arm.py` lines 312 to 316, `round10_9_registration.py` lines 1072 and 1073, `round10_8_registration.py` lines 1734 to 1740); a repair has to look at all of them.

What the audit cannot show: these are 16 seen parents and two re-runs. The counts under the two other covariances say what each would have done on worlds already seen. They are not a safety result for any evaluator.

## 5. Item 3: Round 10.12 Part D

### 5.1 The freeze, and what came before it

`n17_partd_freeze.json` was written at `{{V:pdf:written_utc|s}}` (SHA-256 `{{V:l1:freeze_sha256|s}}`). The first line of the run's own log is later and counts no unit done; `n17_partd.py freeze` refuses to write when a unit file exists. Three things came before it, all on seen worlds:

- **A self-test of the driver**, {{V:pdt:claims|len}} claims, all holding. The ones that matter most: my composition of a scene gives the builder's own volume, digest for digest, wherever the builder has the scene; my copy of the arm's peak finder returns the arm's lag, correlation and edge flag exactly; on planted scenes without noise the statistics return what was planted (oblique structure by itself: the built slope within 5 % and under 0.1 voxel at zero separation; a planted shift: every lag within 1 µm).
- **A preview** of the statistics on eight seen slots of `1069700|10697005`, the slot of the Stage 3b failure among them, and **a rehearsal** of all 86 scenes through both tiers on two seen worlds ({{V:pdr:scene_directions|d}} scene-directions; one of the two is the world of your unit test of the helper, `1069600|10696199`).
- **A dry run of the selection and reading code** on the rehearsal rows, as a test of the code. I saw the cut-points it gave. None of them is used anywhere.

The freeze says what I changed after looking at seen worlds, and I repeat it here because it bears on how much the predictions are worth: the candidates C11 to C14, the statistic `drift_excess_um_per_vx`, the second family of cuts and prediction P16 were added after the previews and the rehearsal, and the intervals of the predictions were set with the seen numbers in view. No cut-point comes from a seen world.

### 5.2 The design

**Worlds.** `1069600|10696123`, drawn here for the first time and spent with this note. The {{V:pdf:design/parents_[index,half]|len}} parents of Schedule B with sign product +1, which hold every combination of lattice position, noise model and faint corner four times; three families (`F3`, `F4`, `F6`); two pitches; {{V:pdf:design/scenes_per_unit|d}} scenes: {{V:pdf:design/units|d}} units, {{V:pdf:design/volumes|d}} volumes, each on a stream of its own, and {{V:pdf:design/scene_directions|d}} scene-directions. The geometry is `separated_dz2p50` with chart B on the 1.08 times coarser grid, as in the cells where Stage 3b failed. The two surfaces are 2.5 voxels apart.

| Kind | Scenes in a unit | What it is | A correspondence exists |
|---|---|---|---|
| K0 | 1 | two unrelated sheet textures | no |
| K6 | 2 | unrelated sheets with a shared texture that does not move with depth, shares 0.35 and 0.80 | no |
| K1 | 32 | unrelated sheets with a shared texture that moves with depth: shares 0.35, 0.50, 0.65, 0.80; slopes 0.5, 1, 2, 3 µm per voxel; along and across the jump direction (the scene of cell 14) | no |
| K2 | 2 | a real shift alone, 15 and 18 µm | yes |
| K3 | 1 | an 18 µm shift beside static shared texture at a share of 0.35 (the scene of cell 15) | yes |
| K4 | 36 | an 18 µm shift on top of each of the 32 scenes of K1, built by `materialize_shift_on_oblique_observations`; and four at a share of 0.50 whose drift runs against the shift | yes |
| K5 | 12 | an 18 µm shift whose sheets both tilt by 0.5, 1, 2, 3 µm per voxel: along, across and against the shift (the scenes of cells 16 and 19, and their opposing forms) | yes |

K2, K3 and K4 come from the helper in `src/`. K0, K1, K5 and K6 are composed in my script from the builder's parts, with stream codes of their own. The arm is given the true shift as its proposal on K2 to K5, zero on K0 and K6, and the builder's `off_extrap` on K1.

**Statistics.** Nothing is sampled beyond 3.75 voxels outward.

- Five stations a side, at outward offsets of 0, 0.75, 1.75, 2.75 and 3.75 voxels, sampled as the arm samples its own.
- **The 5 x 5 cross-sheet matrix:** for each of the 25 pairs `A(-d_A)` against `B(+d_B)`, the arm's own rigid lag search: the lag, the correlation at the peak, whether the peak is on the edge of the search. The pair `(0, 0)` and the 20 asymmetric pairs are among them.
- **Inside a side:** `A(0)` against `A(-d)` and `B(0)` against `B(+d)`: lag and coherence.
- **Differenced fields:** `A(0) - A(-d_A)` against `B(+d_B) - B(0)`, in which whatever does not change with depth inside a side cancels.
- **Patches:** the target disc in four halves at three pairs.
- **The stack:** the mean over pairs of the pair's correlation at the lag `d0 + g x separation`, maximised three ways: with `g = 0` (a static shift), with `d0 = 0` (structure through zero), and free.
- **The committed arm**, called with two surrogates, the fewest its base evaluator accepts, for its lag-drop ratios and its four-pair line. With two surrogates the null can never reject, and no verdict is read anywhere in Part D. Its reason field is used for one thing: whether every gate before the null passed.

**Candidates.** Fourteen rules on these statistics. C1 to C4 exist already: the committed two-ratio rule, a two-sided form of it, the one-ratio form, and the four-pair intercept of Decision 36. C5 to C14 use the full matrix.

{{T:pd_candidates}}

The statistics, in words: `r1` and `r2` are the arm's lag-drop ratios at its first and second reduced stencil, `r_max` the larger of them, `r_absmax` the larger of their sizes. `arm_line_d_vx` is the intercept at zero separation of the arm's line through its four symmetric pairs. `pl25_d0_vx` is the same intercept from a plane through the lags of all 25 pairs, and `d5_d0_vx` from a line through the five diagonal pairs. `zs25` is the share of the lag at the mean separation that the plane leaves at zero separation. `st_dint` is what the stack gains when a lag at zero separation is allowed: the free maximum minus the maximum with `d0 = 0`; `sd_dint` is the same over the five diagonal pairs. `st_sv` is the static maximum minus the oblique one, and `st_free_d0_vx` the length of the free solution's `d0`. `drift_excess_um_per_vx` is the length of the difference between the cross-sheet slope of the lag and the slope of the lag inside a side: zero for anything that moves at one rate everywhere, and `(1 - share) x slope` for oblique shared structure alone.

**Cuts.** Every cut-point is read from the K1 rows of one half of the parents, H1 (the 16 parents with fold sign +1, a factor these planar scenes do not use), at six levels: the cut that lets at most a share of 0.10, 0.05, 0.01, 0.005, 0.001 or none of those rows pass. There are two families of cuts: one taken on all four shares, one on the shares 0.50 to 0.80 alone. I added the second before the freeze because at a share of 0.35 oblique structure alone may fall back towards unrelated sheets, which no guard of this kind can refuse and the reference's null has to. C1 to C4 also keep the cuts they have today. The two-condition candidates C12 and C14 cut `drift_excess` where 95 % of the real shifts of H1 pass it.

**How the result is read.** For each family the freeze names a primary operating point by a rule on H1 alone: among the operating points that let at most 0.5 % of the family's K1 volumes of H1 pass, the one with the largest minimum of three yields (plain shifts K2 and K3; shifts on oblique structure, K4 at a share of 0.50; mild tilts, K5 at 0.5 and 1 µm per voxel). `n17_partd_select.py`, fixed by digest in the freeze, wrote the cut-points and the two primaries before any row of the other half, H2, was gathered. H2 was then read once. The halves are replicates of one design: reading H2 with the cuts of H1 measures the chance in taking a cut from a sample. It is not a test on another kind of world.

Three outcomes were fixed for each family, judged on H2:

- **R1, a clean rule:** some operating point lets at most 3 of the 3,072 K1 volumes pass (2 of 2,304 in the second family) and at most 2 of 768 at each share, with a yield of at least 0.80 on K2 and K3, 0.50 on K4 at a share of 0.50 and 0.50 on K5 at mild tilt.
- **R2, a usable frontier:** no R1, but some operating point has a one-sided 95 % bound of at most 1 % on the rate of K1 volumes passing, with a yield of at least 0.80 on K2 and K3 and 0.50 on K5 at mild tilt.
- **R3, neither.**

In every case Part H is proposed and not run (Option A of Decision 45).

**One limit to keep in mind while reading.** A pass rate of a guard statistic over all draws of a kind is not a rate of false `SUPPORT`. A false `SUPPORT` needs the reference to sign and the guard to pass. The unconditional rate bounds the joint rate from above; the rate among signed rows can be higher than the unconditional one, and only the full arm measures it. Part D is statistics only.

### 5.3 What a ratio far below zero means (Decision 42d)

This is the statement of the freeze, written before any row existed.

The arm's ratio is `along / pred`: the part of the lag at the frozen stencil that is lost at the reduced stencil, over what a lag proportional to the stencil's span would lose. A lag that does not change gives 0, which is a static shift. A lag proportional to the span gives 1, which is shared oblique structure alone. A lag that grows when outer stations are dropped gives a negative ratio. A lag grows that way when something drifts against it: a real shift whose tilt opposes it, or a real shift on shared structure whose drift opposes it while the two peaks are merged. The ratio is then minus the drifting part of the lag over the lag itself, and it runs away as the two nearly cancel. Noise at the reduced stencil scatters the ratio to both sides, more widely the shorter the lag and the smaller `pred`. For oblique structure alone a ratio far below zero cannot come from the structure; it has to come from noise, or from the lag sitting on a chance bump of the sheet textures.

So the committed one-sided rule accepts every such row. A two-sided rule (C2) refuses them, and also refuses real shifts with an opposing tilt. The opposing scenes of K4 and K5 are in the scene list to measure both sides of that trade. The candidates C5 to C14 do not use the ratio at all. They replace it by a regression over the pairs, by a stack over the pairs, or by the agreement of the drift across sheets with the drift inside a side, and all three are symmetric in the sign of the drift.

### 5.4 The run

{{T:pd_run}}

Both halves ran in one invocation of the driver, H1 first, on seven workers: {{V:pdg:distinct_units_logged_as_done|d}} units, none raised, the backend `rust` in every unit with the `v1011` routing active, and every volume a digest of its own. H1 was gathered and the selection written at {{V:pds:written_utc|hm}}, while H2 was running; H2 was gathered and read at {{V:pda:written_utc|hm}}.

### 5.5 The reading by the rules of the freeze

The two primary operating points, as `n17_partd_select.py` fixed them from H1:

{{T:pd_primaries}}

Both are the same candidate, C14: the stack has to gain at least its cut from allowing a lag at zero separation, and the drift across the sheets has to agree with the drift inside a side. On the two halves:

{{T:pd_primary_halves}}

{{T:pd_conclusion}}

By the rules of the freeze the reading is **R2, a usable frontier, in both families, and R1, a clean rule, in neither** (which is what prediction P17 said). None of the {{V:pda:operating_points|len}} operating points meets R1 on the second half. Two meet R2 in each family, C14 and C12 at the level 0.999; they differ only in how the lag at zero separation is measured, by the stack or by a plane through the 25 lags.

{{T:pd_meeting_R2_all_shares}}

The primaries miss R1 on both of its sides. More oblique-alone volumes pass than it allows: {{K:pda:primary_operating_points/all_shares/H2/K1_all_shares/k_vol;primary_operating_points/all_shares/H2/K1_all_shares/n_vol}} where it allows 3, and {{K:pda:primary_operating_points/shares_0p50_to_0p80/H2/K1_shares_0p50_to_0p80/k_vol;primary_operating_points/shares_0p50_to_0p80/H2/K1_shares_0p50_to_0p80/n_vol}} where it allows 2. And a real shift on top of oblique structure at a share of 0.50 is kept in {{F:pda:primary_operating_points/all_shares/H2/on_oblique_K4_share_0p50/k_sd;primary_operating_points/all_shares/H2/on_oblique_K4_share_0p50/n_sd}} and {{F:pda:primary_operating_points/shares_0p50_to_0p80/H2/on_oblique_K4_share_0p50/k_sd;primary_operating_points/shares_0p50_to_0p80/H2/on_oblique_K4_share_0p50/n_sd}} of the scene-directions, where R1 asks for a half.

For this outcome the freeze says what follows: Part H is proposed with the family's primary, with a plain statement of how much of the real shifts on shared oblique structure is given up, and a rule of the second family is proposed only together with what it lets pass at a share of 0.35. Section 7 does that. Part H is not run, and `1069600|10696124` is not drawn.

The second half repeats the first closely. Nothing in the table of the two halves above moves by more than a few counts, so the cuts were not flattered by the half they were taken from. The halves are replicates of one design, though, and say nothing about another kind of world.

### 5.6 The primaries on the second half, in detail

Where the oblique-alone volumes that pass sit, for the primary of the family of all shares:

{{T:pd_primary_safety_all_shares}}

{{T:pd_primary_share_slope_all_shares}}

and what it keeps of real shifts:

{{T:pd_primary_yield_all_shares}}

{{T:pd_primary_k4_all_shares}}

**What passes of oblique structure alone.** The eight volumes sit where the two conditions are weakest. Seven are at a share of 0.35, one at 0.50 and none at 0.65 or 0.80; seven are at slopes of 0.5 and 1 µm per voxel. A small slope leaves the second condition nothing to see, because the drift across the sheets and the drift inside a side are both small. At a low share the shared texture is weak, the two sheets are close to unrelated, and the stack finds a chance peak away from zero, as it does for unrelated sheets (K0, where 10 of 96 volumes pass). Refusing those is the business of the reference's null, which Part D does not run. The passes are spread evenly over lattice position, noise model, direction, family, pitch and corner; the guard shows nothing like the swing of Decision 43.

**What is kept of real shifts.** Static shifts pass in 0.958 and 0.948 of the scene-directions. A tilt costs nothing: at every slope from 0.5 to 3 µm per voxel, along the shift, across it and against it, between 0.906 and 0.984 pass. This is the cost of tilt that clause (b) of Decision 42 asks for, and it is the largest difference to the committed lag test, which lets 0.047 of the tilted shifts pass at 1 µm per voxel along the shift and none at 2 (section 6.6).

Two kinds of real shift are given up in part:

- **A shift beside static shared structure (K3): 0.635 pass.** The static structure sits at lag zero and competes with the sheets' own texture at the shift, so the stack gains less from a lag at zero separation, and in a third of the scenes less than the cut. Schedule B has this kind as cell 15, with a stop rule of its own (sections 6.6 and 6.7).
- **A shift on top of oblique shared structure (K4): 0.368, 0.257, 0.070 and 0.001 at shares of 0.35, 0.50, 0.65 and 0.80.** At a share of 0.50 it is 0.465 where the structure drifts along the shift, 0.049 where it drifts across it and 0.004 where it drifts against it. The more of the texture the sheets share, the less of it carries the shift. From a share of 0.65 on, this guard does not find the shift under the structure.

**The second family** has its first cut at 0.0045 where the first family has 0.0152, and the same second cut. It keeps more: 0.729 on K3, and on K4 0.407, 0.432, 0.276 and 0.081 by share. It lets more pass: 16 of 3,072 oblique-alone volumes, 10 of them at a share of 0.35, 5 at 0.50 and 1 at 0.65. Its tables are in `NOTE017_RESULTS.md`, section 3.2.

**Among the rows the reference could sign** the count is smaller than all of this, and section 6.2 has it: on the second half no oblique-alone scene-direction that passed every gate before the null passes either primary ({{K:ph:operating_points/op:C14:0.999:all_shares/H2/S1_among_rows_the_reference_could_sign/K1_all_shares/k_sd;operating_points/op:C14:0.999:all_shares/H2/S1_among_rows_the_reference_could_sign/K1_all_shares/n_sd}} for each of the two).

### 5.7 The frontier (Decision 42b)

Every operating point on both halves is in `NOTE017_RESULTS.md` (section 3.3). Here are the fixed cuts and, for each candidate, the levels 0.99 and 0.999; I fixed that choice of rows before the second half was read. Family of all shares:

{{T:pd_frontier_all_shares}}

Family of the shares 0.50 to 0.80, where the third column of counts shows what the same rule lets pass at a share of 0.35:

{{T:pd_frontier_shares_0p50_to_0p80}}

Three things stand out.

**The committed lag test has no operating point here.** At its limit of 0.25 (C1, fixed cut) it lets 157 of 3,072 oblique-alone volumes pass in a direction, 50 of 2,304 at shares of 0.50 and more and 107 of 768 at 0.35. It keeps 0.642 of the plain shifts, 0.179 of the shifts on oblique structure and 0.532 of the mildly tilted ones. A lower limit does not repair it. To let fewer than one oblique-alone volume in a hundred pass, the cut has to go below -0.5, and there 0.002 of the plain shifts pass. The two-sided form (C2) and the first ratio alone (C3) are no better. This is the answer of fresh worlds to clause (c): a limit of 0.125, or any other, would not have been a repair.

**An intercept alone is not enough, however it is measured.** The four-pair line with a cut of one voxel on its intercept (C4, the challenger that Decision 36 named) lets 440 of 3,072 pass. With 25 pairs in place of four, read by a plane (C5), by a line through the diagonal (C7) or by the stack (C8, C10, C13), a cut that is safe at all shares lies above what a real shift of 15 or 18 µm shows. Within the shares 0.50 to 0.80 the stack alone does better: C8 and C10 at the level 0.99 keep 0.967 and 0.970 of the plain shifts and 0.694 and 0.700 of the shifts on oblique structure. But they let 41 and 37 of 2,304 oblique-alone volumes pass there, and 183 and 186 of 768 at a share of 0.35.

**The two conditions together are the only candidates with a usable point.** Asking in addition that the drift across the sheets agrees with the drift inside a side brings the count at a share of 0.35 from 186 of 768 down to 10 (C10 at 0.99 against C14 at 0.999, second family). The price is about a tenth of the plain shifts (0.970 to 0.878) and more than a third of the shifts on oblique structure (0.700 to 0.432).

The 25 pairs are no better than the 5 on the diagonal (C8 against C10, and prediction P4): the lag depends on the two offsets through their sum, as the matrices of the next section show. The asymmetric pairs you asked for are measured, and they add no information in these worlds.

### 5.8 What the envelope shows: matrices, coherence inside a side, ratios

All 86 scenes have their 5 × 5 matrices of lags and of correlations in `NOTE017_RESULTS.md` (section 3.8). Four of them say most of what the envelope holds. The rows are the outward offset of side A and the columns that of side B, in voxels; the entry is the median lag in µm over the 384 scene-directions of the scene in both halves (no cut-point is involved, so the halves are pooled). I fixed the choice of these four, and of the rows of the two tables after them, before the second half was read.

A static shift of 18 µm:

{{T:pd_lag_K2_shift_alone_18_um}}

Oblique shared structure alone, at a share of 0.50 and 2 µm per voxel along the chart:

{{T:pd_lag_K1_oblique_alone_share_0p50_slope_2_along}}

The same structure with a shift of 18 µm of the sheets' own texture on top:

{{T:pd_lag_K4_shift_on_oblique_share_0p50_slope_2_along}}

A real shift of 18 µm on sheets tilted by 2 µm per voxel:

{{T:pd_lag_K5_tilted_shift_slope_2_along}}

Read together, the four say what the envelope can and cannot tell.

- **A static shift is flat.** Every pair shows the built 18 µm to within a quarter of a micrometre.
- **Oblique structure alone is a ramp through zero.** The lag is the slope times the separation of the two stations: 2.5 voxels at the central pair, 10 at the outermost. At the outermost pair it reads 20 µm, more than the real shift of the first matrix. No single pair, and no outer pair in particular, can tell it from a shift; the lag at the central pair is a quarter of that, and the line through all of them passes close to zero at zero separation.
- **A tilted real shift is the same ramp on top of the shift.** It gains the same 2 µm per voxel and starts from 18.
- **A shift on shared oblique structure lies between the two.** Half of the texture carries the shift and does not move, and half moves without it. The peaks merge: the matrix gains about 1 µm per voxel and points to about 9 µm at zero separation. It looks like a real shift half as long on sheets tilted half as much.
- **Every matrix is symmetric.** The entry depends on the sum of the two offsets, so the pairs that step out on one side only add no information that the diagonal lacks.

**Inside a side and across the sheets.** Medians by scene:

{{T:pd_envelope_short}}

Two columns carry the second condition of the guard. Across the sheets, oblique structure gains its built slope whatever its share: 2.05 µm per voxel at a share of 0.50, 2.03 at 0.80. Inside a side it does not, because a side also holds texture of its own that stays where it is: the drift inside a side is 1.10 at a share of 0.50 and 1.64 at 0.80, close to the share times the slope. On tilted sheets everything in a side moves, and the two agree: 2.05 against 2.04. The difference of the two is what C11, C12 and C14 cut on. It is large where the share is low and vanishes as the share goes to one, which is why this condition cannot stand alone, and why the two conditions fail at opposite ends: the stack at low shares, the drift at high shares and small slopes.

For a shift on oblique structure that drifts along the shift, the two drifts happen to agree (1.01 against 1.09), and the guard keeps about half of those scenes. Where the structure drifts across the shift or against it they do not (a difference of 1.08 and 1.63), and almost none pass.

The coherence inside a side, over 3.75 voxels, is 0.90 where nothing moves and 0.84 where shared structure drifts at 2 µm per voxel. It is that high by construction: the builder gives a side one texture through its depth. Section 7.5 comes back to this.

The local consistency that Decision 42 names is measured by cutting the target disc into four halves at three pairs and taking the spread of their lags (`hx_spread`; `NOTE017_RESULTS.md`, section 3.5). No candidate uses it, so it has no operating point and no reading by the freeze; I report its distribution only. At the central pair the median spread is 1.3 µm for a static shift and for a tilted one, and 2.6, 3.7, 5.9 and 23 µm for oblique structure alone at shares of 0.80, 0.65, 0.50 and 0.35. So it carries information, and it overlaps: the 95th percentile of a real shift is 2.9 µm, above the median of oblique structure at a share of 0.80, and a shift beside static shared structure has a median of 5.0 µm. It would not stand alone, and as a third condition it would cost the kinds of shift that are already given up in part. Whether it adds anything to the two conditions I cannot say from these tables.

**The ratios of the arm, and clause (d) of Decision 42.**

{{T:pd_ratios_short}}

The freeze said before any row existed what the ratio is (section 5.3): zero for a lag that does not change with the stencil, one for a lag proportional to the span, negative where something drifts against the lag. The table bears that out and puts numbers on it.

- **A static shift:** median 0.00, with nine tenths of the ratios between -0.12 and 0.12. None is below -0.25.
- **Oblique structure alone:** median 0.94 over all shares, slopes and directions, and a wide scatter around it. 371 of the 5,770 rows with both ratios pass the committed rule; they are its lower tail.
- **A real shift on tilted sheets, tilt along the shift:** 0.17, 0.31, 0.46 and 0.57 at 0.5, 1, 2 and 3 µm per voxel. The medians follow gL / (s + gL), with s the shift of 18 µm, g the tilt and L a span of about 7.5 voxels, which I fitted to these medians and did not derive. The committed rule lets 0.915 of these rows pass at 0.5 µm per voxel, 0.056 at 1 and none beyond.
- **The same with the tilt against the shift:** -0.26, -0.73 and -4.68 at 0.5, 1 and 2, as the same expression gives for a negative g. At 3 its denominator changes sign, and the two ratios that form are large and positive.

So a ratio far below zero stands for one of two things. Where the two sheets correspond, something drifts against the lag: a tilt that opposes the shift, or shared structure that drifts against it. Where they do not correspond, it is the quotient of two small noisy numbers (static shared structure alone: 0.359 of the first ratios are below -0.25). It is not a signature of oblique structure alone, whose ratio is near one whatever the sign of its drift; there 0.025 of the first ratios fall below -0.25, by scatter. In the committed rows of Stage 3 the same reading holds (section 6.1).

What follows for a rule:

1. **The committed rule is one-sided, and of the two that is the better form.** A two-sided rule refuses the tilted shifts whose tilt opposes them (it keeps 0.328 of them at 0.5 µm per voxel and none at 1 and 2), and 227 of the 5,770 oblique-alone rows still pass it.
2. **Neither form is a repair, because the fault is on the positive side.** A real shift on sheets tilted along it has a ratio as large as oblique structure has, and no limit separates the two.
3. **The candidates I carry forward do not use the ratio.** Their first condition is one-sided on purpose: it asks for evidence of a lag at zero separation. Their second is the absolute difference of two drifts, which is symmetric in the sign of the drift. The yields of section 5.6 show the consequence: tilted shifts pass at the same rate along the shift, across it and against it.

### 5.9 Lattice position, direction and noise model

{{T:pd_by_combination}}

The table pools both halves. Two things are in it.

**The gates of the reference swing in fresh worlds as they did in the seen ones.** Of the 192 scene-directions of a plain shift in each combination of lattice position and direction, 0.609 pass every gate before the null at the lattice half way in direction `A_to_B`, 0.844 half way in `B_to_A`, 0.854 on centres in `A_to_B` and 0.708 on centres in `B_to_A`. That is the order of the four in the 64 seen parents (section 4). The factor between the largest and the smallest is 1.40; I had predicted more than 1.5, and P12 failed on that. Nearly all of it is in the worlds with correlated noise: 28, 68, 70 and 42 of 96 there, against 89, 94, 94 and 94 with white noise.

For oblique structure alone the swing is wider. 90, 416, 324 and 160 of 3,072 scene-directions pass the gates in the same four combinations, a factor of 4.6. Those rows are the load that any guard after the gates has to refuse, so the gates decide by lattice position and direction how often a guard is tested at all. This is the interaction you warned of in Decision 43, seen from the side of the guard.

**The statistics of the guard do not swing.** The medians of the central correlation, of the plane's intercept and of the stack's gain are the same in the two directions and close at the two lattice positions (the stack's gain for a plain shift is 0.078 to 0.080 half way and 0.090 to 0.098 on centres). On the second half the primary of all shares lets 2, 4, 1 and 1 oblique-alone volumes pass in the four combinations, and it keeps 0.944, 0.950, 0.938 and 0.919 of the real shifts of K2, K3 and K5.

### 5.10 The predictions

{{T:pd_predictions}}

{{V:pda:predictions_[id,held]|len}} predictions were frozen with the design; 13 held and 4 failed. The numbers behind each are in `NOTE017_RESULTS.md` (section 3.4). What held is mostly the geometry of the envelope: a real shift read flat by 25 pairs (P1), oblique structure read as a ramp through zero (P2), the asymmetric pairs adding nothing (P4), the drift inside a side diluted by the share (P5) and the drift across exceeding it by the built amount (P6), a shift on oblique structure read between the two peaks (P7), coherence inside a side telling nothing (P14), and the conclusion (P17). The four failures are all on tails and sizes, and each one corrects something I believed when I froze the design.

- **P8, the tail of the stack at low shares.** I expected the 99th percentile of the stack's gain for oblique structure alone to lie in 0.003 to 0.010 at a share of 0.50 and in 0.01 to 0.05 at 0.35. It is 0.0305 and 0.151, three times the upper ends. At 0.65 and 0.80 it is where I expected it (0.0052 and 0.0031). My preview had 48 volumes at a share of 0.50 and one world at 0.35, and the tail was not in them. The lesson is that the stack finds chance peaks where little texture is shared, and that a count of 48 says nothing about a rate of one in a hundred.
- **P10, the stack alone.** I expected the cut that no oblique-alone row of the first half reaches at shares of 0.50 and more (0.1013) to keep at least 0.85 of the plain and of the tilted shifts. It keeps 0.341 and 0.486. The median gain of a real shift (0.085) lies below that cut. This follows from P8, and it is the reason why no single statistic of the envelope is a guard and the usable points all carry two conditions.
- **P11, two of its ten parts.** The median first ratio of a shift on oblique structure drifting along it is 0.348, where the interval began at 0.35. And where the structure drifts against the shift, 0.386 of the first ratios lie within 0.25 of zero, where I expected fewer than a quarter; the two movements cancel in the ratio more often than I thought. The other eight parts held, the opposing tilts among them.
- **P12, the size of the swing.** The share of plain shifts that pass the gates differs by a factor of 1.40 between the combinations, where I expected more than 1.5 (section 5.9). The order of the four is as in the seen worlds; the size in this one geometry is smaller.

## 6. Outside the freeze

Nothing in this section has a bar or a prediction, and nothing was selected by it. Each part says when it was fixed and what I had seen by then.

### 6.1 Ratios far below zero in the committed rows of Stage 3 (seen worlds)

Clause (d) of Decision 42 asks what a ratio far below zero stands for. Section 5.3 gives the statement of the freeze. Note 015 (section 6.4) counted such ratios among the decisions of `x13c`; it did not say where they sit. While Part D was running, and before I had read any row of it, I tabulated them by cell from the committed rows of Notes 013 and 015 (`n17_seen_ratios.py`, last written at {{V:sr:written_utc|hm}}; {{V:sr:rows_read|d}} rows of `1069700|10697005`, all {{V:sr:parents_in_the_rows|d}} parents; no world is built).

{{T:sr_decisions}}

- Of the {{V:sr:decisions_of_x13c|d}} decisions `x13c` made, {{V:sr:decisions_with_a_ratio_far_below_zero|d}} hold a ratio below -0.25, down to {{V:sr:smallest_ratio_among_them|f2}}. All {{V:sr:of_them_right|d}} are right decisions and {{V:sr:of_them_false|d}} are false, as Note 015 reported.
- {{V:sr:of_them_in_the_other_cells|d}} of them are in cells where nothing moves with depth: plain shifts, pinched folds, a shift beside static shared texture. There the first ratio is spread evenly about zero, and about as many rows fall below -0.25 as at or above 0.25:

{{T:sr_first_ratio}}

- The {{V:sr:false_decisions_of_x13c|d}} false `SUPPORT`s of Stage 3b are not among them: their ratios lie between {{V:sr:smallest_ratio_of_a_false_decision|f3}} and {{V:sr:largest_ratio_of_a_false_decision|f3}}, positive and under the limit.

So in the rows that exist, a ratio far below zero in a decision is the lower tail of the scatter of a ratio whose true value is zero. A two-sided rule would have refused {{F:sr:decisions_with_a_ratio_far_below_zero;decisions_of_x13c}} of the decisions, all of them right, and no false one. These are seen worlds, and their schedule has no drift that opposes a shift, so the table is silent on the other source of such ratios that the freeze names. Part D has that case, in the opposing scenes of K4 and K5 (section 5.8).

### 6.2 Four further tabulations of the Part D rows (planned before any row was read)

`n17_partd_posthoc_plan.json` fixed these at {{V:php:written_utc|hm}}, while the run was going on and before any table of Part D had been gathered ({{V:php:unit_files_on_disk_when_written|d}} of 192 unit files on disk, none read). They have no bar and no prediction, and nothing was selected by them. They exist because of the limit named in section 5.2: a false `SUPPORT` needs the reference to sign, and the freeze counts guard passes over all rows.

**The rows the reference could sign.** In a call with two surrogates the null never rejects, so the closest Part D comes to "the reference signs" is "every gate before the null passed and the gate of one voxel is met". How many scene-directions that is:

{{T:ph_could_sign}}

About 7 in 100 oblique-alone scene-directions could be signed, in about one volume in eight (363 and 385 of 3,072 in the two halves). Where they sit matters more than how many they are (the tables by share, slope, combination and family are in `NOTE017_RESULTS.md`, section 3.10):

- **They rise with the share.** In the second half 0.046, 0.062, 0.100 and 0.096 of the scene-directions could be signed at shares of 0.35, 0.50, 0.65 and 0.80. The more texture the sheets share, the more the pair looks like a correspondence to the gates.
- **They peak at a slope of 2 µm per voxel** (0.224 at a share of 0.80) and nearly vanish at 0.5 (0.021, 0.026, 0.026 and 0.000 by share).
- **They swing with lattice position and direction** as section 5.9 describes: 37, 194, 155 and 81 of 1,536 scene-directions in the second half, half way `A_to_B` first.

This is the opposite corner from where the primaries let oblique structure pass. Over all rows the eight passing volumes are at low shares and small slopes (section 5.6), where almost nothing can be signed; the rows that can be signed are at high shares and a slope of 2, where the stack shows no lag at zero separation.

**Each candidate among those rows.** The fixed cuts and the levels 0.99 and 0.999 (rows fixed before the second half was read; every operating point is in `NOTE017_RESULTS.md`), for the family of all shares:

{{T:ph_gated_short_all_shares}}

**Neither primary lets a single one of them pass**: 0 of 431 and 0 of 467 scene-directions in the two halves (all shares), and 0 of 71 at a share of 0.35 in the second half. Counted by volume, none of the 3,072 oblique-alone volumes of the second half has a direction that could be signed and passes; the one-sided 95 % bound on that rate is 0.0010. The first half is where the cuts were taken, so I do not pool it into the bound.

What the same rows say about the rules that exist:

- **The committed lag test** lets 14 of 431 and 11 of 467 pass, about one in forty. In the second half 8 of the 11 are at a share of 0.35 and 3 at shares of 0.50 and more, in 3 of 2,304 volumes. Stage 3 had its false `SUPPORT`s of `x13c` in 2 of 4,096 volumes of cell 14, which holds shares of 0.50 and 0.80 only. The two rates are of one size, so the failure of Stage 3 was the rate of this rule showing, not an accident of one slot.
- **The four-pair intercept at one voxel** (C4) lets 29 and 26 pass, twice as many as the lag test.
- **The yields change little by this counting.** Among the rows that could be signed the primary of all shares keeps 0.880 of the plain shifts, 0.255 of the shifts on oblique structure and 0.958 of the mildly tilted ones; over all rows it was 0.847, 0.257 and 0.957.

The limit of this reading is the one of section 5.2: "could be signed" is more than "signed", because the null would refuse some of these rows and Part D does not run it. The counts are therefore upper counts for the load, and the zero is a zero among more rows than a full arm would reach.

**The committed rule, alone and beside each candidate.**

{{T:ph_committed_rule}}

{{T:ph_conj_short_all_shares}}

Beside the new guard the lag test adds little and costs much. Of the 8 oblique-alone volumes that pass the primary of all shares in the second half, 6 pass the lag test as well, so asking for both refuses 2 more. Asking for both brings the plain shifts from 0.847 to 0.582, the shifts on oblique structure from 0.257 to 0.044 and the mildly tilted shifts from 0.957 to 0.510. The lag test refuses tilted shifts by design (section 5.8), and the guard does not need it for oblique structure. Among the rows that could be signed there is nothing left for it to refuse.

This is why no arm of section 7 asks for both. The arms `g14a` and `g14b` put the guard in place of the lag test. Sections 6.7 and 6.8 then show what the lag test is still needed for, on sheets that Part D does not hold, and the arms `t14a` and `t14b` let a decision stand on either of the two.

**The primaries by parent.**

{{T:ph_parents}}

The volumes that pass are single volumes spread over parents: 4 of 16 parents in the first half and 7 of 16 in the second for the primary of all shares, never more than 2 of a parent's 192 oblique-alone volumes. No parent stands out, and no parent in either half has a volume that could be signed and passes. `S1` counts parents with a false decision, so for `S1` a rate spread thinly over parents is the worst arrangement: a handful of false volumes would be a handful of failing parents. Section 7.4 sizes Part H by that.

### 6.3 The guard asked of both directions (fixed between the halves)

When I read the cut-points of the first half I saw something I had not planned for: the oblique-alone volumes that passed a primary operating point passed in one direction and not in the other, while real shifts passed mostly in both. A real shift is a property of the pair of sheets and has to show whichever chart is the source; a pass in one direction alone is more likely a chance bump of that direction's resampling. I wrote an addendum that counts a volume as passing only when both of its directions pass, named a primary for each family by the freeze's own rule in that counting, wrote five predictions, and fixed the plan at {{V:pdadp:written_utc|hm}}, after the selection ({{V:pds:written_utc|hm}}) and before any row of the second half was gathered ({{V:pdadp:unit_files_of_the_second_half_on_disk_when_written|d}} of its unit files were on disk; I had opened none). It is outside the freeze and weaker than it: I had seen the first half. It decides nothing here.

The two primaries of the freeze, counted both ways:

{{T:ad_freeze_primaries}}

The primaries of this counting, fixed on the first half:

{{T:ad_primaries}}

{{T:ad_conclusion}}

How often the reference could sign one direction, and both:

{{T:ad_gates}}

What I had seen in the first half is there in the second.

- **Oblique structure that passes a primary of the freeze passes in one direction.** Under the primary of all shares none of the 8 passing volumes of the second half passes in both directions (none of 6 in the first). Under the primary of the second family it is 2 of 16 (1 of 15).
- **Real shifts pass in both.** Of the volumes of plain shifts that pass in either direction, 232 of 256 pass in both; of the mildly tilted ones 538 of 564; of the shifts on oblique structure at a share of 0.50, 163 of 232.
- **Asked of both directions, the primary of all shares lets no oblique-alone volume pass in either half** (0 of 3,072; a bound of 0.0010 on the second). By volume it then keeps 0.806 of the plain shifts, 0.212 of the shifts on oblique structure and 0.934 of the mildly tilted ones.

The counting does not turn the frontier into a clean rule. By the rules of the freeze, read by volume with both directions passing, the reading is again R2 in both families and R1 in neither (PB5). And it does not rescue the stack alone: the primary of the second family in this counting is the diagonal stack (C10 at the level 0.99), which lets 15 of 2,304 oblique-alone volumes pass in both directions where PB1 allowed 14, and with them 85 of 768 at a share of 0.35 and 91 of 96 volumes of unrelated sheets. A chance bump of two unrelated textures is found from both sides. Asking twice protects against what differs between the two directions, the resampling and the noise of the target, and against nothing that the two share.

The last table shows what asking twice costs when it is asked of the reference. A direction of a plain shift could be signed in 235 of 288 volumes of the second half, both directions in 174; for the mildly tilted shifts it is 480 and 298 of 576. That loss comes from the gates of the reference, which swing with the direction (section 5.9), and not from any guard. Sections 6.4 and 6.5 follow this up on the seen rows and in a form that asks only the guard twice.

{{T:ad_predictions}}

### 6.4 The committed rows of Stage 3 by pair of directions (seen worlds)

Schedule B evaluates every volume and proposal twice, from A to B and from B to A, and the evaluator decides each direction by itself. After the first half of Part D had shown oblique-alone volumes passing a guard in one direction and not the other (6.3), I put the committed rows of Stage 3 side by side by volume, proposal and direction and counted what a rule "a decision stands only when both directions give it" would have kept of each layer's decisions (`n17_seen_pairs.py`, written at {{V:sp:written_utc|hm}}; {{V:sp:rows|d}} rows of `1069700|10697005` on all {{V:sp:parents_in_the_rows|d}} parents, {{V:sp:pairs_of_directions|d}} pairs of directions; no world is built).

{{T:sp_layers}}

- In no layer does a pair hold a `SUPPORT` in one direction and a `CONTRADICT` in the other.
- The rule keeps about seven in ten of the right decisions of every layer. Of the false ones it keeps much less: {{F:sp:by_layer/exp1010_psdfb/all_cells/false_decisions_kept;by_layer/exp1010_psdfb/all_cells/false_decisions}} of the reference's and {{F:sp:by_layer/x11g/all_cells/false_decisions_kept;by_layer/x11g/all_cells/false_decisions}} of those `x11g` leaves. The two directions of a volume are far from independent draws, for false decisions as for right ones, so the rule thins false decisions by a factor of about three and not by orders of magnitude.
- Each of the {{V:sp:by_layer/x13c/all_cells/false_decisions|d}} false `SUPPORT`s of Stage 3b stands in one direction. In the other direction `x13c` abstains, and so does the reference:

{{T:sp_x13c_false}}

On these 64 parents a both-directions rule on top of `x13c` would therefore have left no false decision, and it would have kept {{F:sp:by_layer/x13c/all_cells/right_decisions_kept;by_layer/x13c/all_cells/right_decisions}} of its right decisions. By Decision 40 that is a regression check and no more. The worlds are seen, I thought of the rule after seeing them, and three rows in one parent carry no rate. What the table does give is the cost of such a rule measured with the full arm, which the two-surrogate statistics of Part D cannot give.

By cell:

{{T:sp_cells}}

What that rule would cost against the yield rules of the rehearsal can be read exactly. I gave the committed scorer (`score_v2_schedule_stop_rules` of the builder in `src/`, unchanged) the same rows, once with the committed columns, where it returns the pooled reading of Note 015, and once with a both-directions form of a layer as the candidate column (`n17_seen_rules_bothdir.py`, written at {{V:rb:written_utc|hm}}):

{{T:rb_forms}}

{{T:rb_correlated}}

- Asked of both directions as a decision, `x13c` holds no false row and misses `S2` at 9.362 µm on both counts ({{F:rb:forms/x13c_asked_of_both_directions/S2/by_pitch/9.362/cells0and2_support/0;forms/x13c_asked_of_both_directions/S2/by_pitch/9.362/cells0and2_support/1}} and {{F:rb:forms/x13c_asked_of_both_directions/S2/by_pitch/9.362/cell3_veto/0;forms/x13c_asked_of_both_directions/S2/by_pitch/9.362/cell3_veto/1}} against 0.25), and the correlated-noise sub-floor there with them.
- `x11g` asked of both directions with no lag test keeps `S2` and still holds {{V:rb:forms/x11g_asked_of_both_directions_and_no_lag_test/S1/false_decision_rows|d}} false rows in {{V:rb:forms/x11g_asked_of_both_directions_and_no_lag_test/S1/parents_with_false_decision|d}} parents. A direction rule does not replace the lag test.
- A decision in both directions needs the reference to sign twice, and that is where the yield goes. The next section therefore asks only the guard of both directions and lets the reference sign one.

### 6.5 Three forms of asking both directions (fixed between the halves)

The plan of this second addendum was written at {{V:pdad2p:written_utc|hm}}, after the plan of the first and after the reading of the stop rules above, when {{V:pdad2p:unit_files_of_the_second_half_on_disk_when_written|d}} unit files of the second half were on disk and I had opened none. Like the first it is outside the freeze, weaker than it, and decides nothing.

{{T:ad2_forms}}

"Could be signed" is the definition of the freeze: every gate of the reference before the null passed and the gate of one voxel is met, in a call with two surrogates. With two surrogates the null never rejects, so these are upper counts of what the full arm would sign, and the same for the three forms. For oblique structure alone the table counts the volumes in which a direction passes, which are the volumes a false `SUPPORT` could come from. For real shifts it counts scene-directions, as a rehearsal counts yield.

The committed rule:

{{T:ad2_committed}}

The primary of the freeze for all shares:

{{T:ad2_freeze_all_shares}}

The primary of the second family reads the same on oblique structure (no volume in any form, in either half) and keeps more of the real shifts: 370, 354 and 304 of 576 scene-directions of plain shifts in the three forms, and 268, 228 and 150 of 1,536 shifts on oblique structure, on the second half.

With no guard at all, the gates of the reference alone leave this much to refuse or to keep:

{{T:ad2_gates}}

What the three forms say:

- **Under either primary the weakest form is already at zero.** No oblique-alone volume of either half has a direction that could be signed and passes the guard, so these rows cannot show what the stricter forms would add. PC5 allowed two such volumes on the second half and found none.
- **Asking the guard of the other direction as well costs little.** On the second half `guard2` keeps 345 of the 360 scene-directions of plain shifts that `one` keeps, 730 of 745 of the mildly tilted ones, and 112 of 142 of the shifts on oblique structure. The guard's statistics do not swing with direction, so a real shift that passes one way nearly always passes the other.
- **Asking the reference twice costs a sixth to a quarter.** `both` keeps 296 of those 360 and 556 of those 745. The loss is the reference's own: with no guard, 409 scene-directions of plain shifts could be signed and 348 of them in both directions.
- **For the committed lag test the two stricter forms are nearly one.** It forms its ratios only where the arm reached its anchor stage in that direction, so asking it of the other direction is nearly asking the reference twice: 347, 280 and 272. Among oblique-alone volumes it goes from 10 to 2 to 1 on the second half (14, 4 and 0 on the first).

All five predictions of this addendum held. I take two things from it for section 7. A new guard is asked of the deciding direction; the form `guard2` is recorded beside it on every row, since the lags of both directions are measured anyway, and it is promoted only if Part H shows a false decision that it would have refused. And `both` is not proposed: its cost is certain, and it is a cost of the gates, which belong to the question of Decision 43.

{{T:ad2_predictions}}

### 6.6 Each kind of real shift on its own (fixed between the halves)

The freeze reads one yield for "plain" shifts, which pools the static shifts of K2 with the shift beside static common structure, K3. Schedule B keeps the two apart: cell 0 is a plain shift, cell 15 is a shift beside static common structure, and cell 15 has a stop rule of its own, `S2c`. While preparing the regression check of 6.7 I split the first half by kind and saw that the pooled figure hides a difference. I fixed this tabulation at {{V:pdkp:written_utc|hm}}, with {{V:pdkp:unit_files_of_the_second_half_on_disk_when_written|d}} unit files of the second half on disk and none opened, with two expectations that say only that the second half repeats the first. The cut-points are those of the first half.

{{T:kd_short}}

- **Static and tilted shifts are kept alike.** 0.958 and 0.948 of the two static shifts pass, and 0.906 to 0.984 of the tilted ones in the table. The two primaries are equal on them; the looser first cut of the second family only matters where the stack's gain is small.
- **The shift beside static common structure is the kind this guard costs.** 0.635 pass the primary of all shares and 0.729 that of the second family. Among the 116 scene-directions the reference could sign, 81 and 91 pass, and the committed lag test lets 88 pass. So on the kind that `S2c` reads, the primary of all shares keeps fewer than the lag test does and the primary of the second family about as many. The pooled "plain" yield of the freeze (0.847) hid this, because two thirds of its rows are static shifts.
- **The lag test's cost is the tilted shift.** Of the scene-directions the reference could sign it keeps 9 of 113 at 1 µm per voxel along the shift, and none of 25 along and none of 40 across at 2, where either primary keeps 110, 24 and 39. That is cell 16 of Schedule B: in the committed rows the reference has 346 right decisions there and `x13c` has none (section 6.4, the table by cell).
- **Static common structure alone, and unrelated sheets, are not this guard's business.** Few of their rows could be signed at all (3 and none of 192 for the two shares of static structure, 11 of 192 for unrelated sheets), and of the 11 two pass either primary. What refuses those is the reference's null, which Part D does not run; the committed lag test lets 5 of the 11 pass.

The difference between the two primaries on K3 is the one reason to prefer the second family's cut, and what it lets pass at a share of 0.35 is the reason against (16 oblique-alone volumes of 3,072 on the second half against 8, none of them signable in either case). Section 7.4 takes the two up.

{{T:kd_expectations}}

The other operating points, the first half and the form that asks both directions are in `NOTE017_RESULTS.md` (section 3.12c).

### 6.7 The primaries of Part D as the guard on the seen rows of Stage 3 (a regression check)

Part D cannot show three things. It calls the arm with two surrogates, so it never sees a row the reference signs. It holds one geometry, where the schedule of the rehearsal also has tilted sheets (cells 2 and 3) and folds (cells 4 and 5). And every proposal it makes for a real shift is the right one, where a third of the yield rule `S2` is the veto of a wrong proposal on cell 3. The committed rows of Stage 3 hold all three, with the full null. So I rebuilt every slot of `1069700|10697005` in which a layer decides: {{V:sgl:slots|d}} slots, a replay from the stage's own seed sequences in which nothing new is drawn. Each of the {{V:sgl:observations_rebuilt|d}} rebuilt observations was checked against the volume digest and the observation digest the stage recorded ({{V:sgl:observations_that_differ_from_the_stage|d}} differ). On these volumes I computed the station lags of Part D in both directions ({{V:sgl:volume_directions_computed|d}} volume-directions), and then gave the committed scorer a verdict column in which a committed decision stands only where the guard passes.

The twelve observations that differ are the six of each of two slots of cell 9, the only slots of that cell in which a layer decides. Field by field (`n17_seen_guard_cell9.py`), index, direction, sub-case and volume digest agree; only the observation digest differs, and all twelve carry the trim flag of Note 016. This is Decision 30 at work: the hardened builder trims the displaced proposals of cell 9 against the fit voxels, and Stage 3 ran before that patch. In those two slots the station lags are therefore computed on masks other than the ones the committed verdicts belong to. Neither `x11g` nor `x13c` has a right or a false decision on cell 9, so no column built on them depends on it. The reference has two false decisions there, and the guard refuses both under every operating point. I name it because a replay of cell 9 no longer matches the observation digests of Stage 3, here or in anyone's hands.

The plan was fixed at {{V:sgp:written_utc|hm}}, before any of its units, when {{V:sgp:unit_files_of_the_second_half_of_part_d_on_disk_when_written|d}} unit files of the second half of Part D were on disk and I had opened none. It names four operating points, all fixed on the first half of Part D, and five expectations. By Decision 40 a replay of these parents is a regression check and no more, and by Decision 42c nothing is chosen from it.

{{T:sg_plan}}

**The regression rows of Decision 40.**

{{T:sg_regression}}

None of the five rows passes, under any of the four operating points. The margins are not all wide. Observation 29 of parent 43 is stopped by the intercept half alone: its drift agreement is inside the cut (0.174 against 0.202), and its intercept evidence, 0.0023, is half of the lower of the two first cuts (0.0045). The two rows of parent 4 are stopped under the second primary by the drift half alone: their intercept evidence, 0.0078, is above its first cut. Under the light intercept guard of the fourth operating point the three rows of parent 43 stand at 0.0042 and 0.0061 against a cut of 0.0127, and the two of parent 4 at 0.0117. As expectation G1 says, I had seen the values of one of these three volumes before the freeze.

**The stop rules.** The first two rows are the layers as committed; a guard put in place of the lag test starts from `x11g`.

{{T:sg_forms}}

{{T:sg_correlated}}

Safety first. With either primary in place of the lag test, none of the 181 false decisions of `x11g` is left, in any form. The lag test leaves three.

The yield is the other way round, and it is the finding of this section. No column of the two primaries meets `S2`. In place of the lag test and asked of the deciding direction, the all-shares primary leaves a `SUPPORT` on 182 of 757 observations of cells 0 and 2 at 8.640 µm (0.240) and on 135 of 762 at 9.362 µm (0.177), and a veto on 48 and 27 of 378 observations of cell 3 (0.127 and 0.071), against a floor of 0.25 for each. The primary of the second family does a little better on cells 0 and 2 (0.268 and 0.194) and the same on cell 3. The correlated sub-floor of 0.15 is missed as well. `S2c` is met. Over all cells the all-shares primary keeps 4,721 of the 6,368 right decisions of `x11g` (0.741), a few more than the lag test (4,531), but they are different decisions.

**By cell**, for the all-shares primary:

{{T:sg_cells_freeze_all_shares}}

The two guards fail in opposite places. On tilted shifts, where the sheets are parallel and the shift changes with depth, the guard of Part D gives back what the lag test takes: 331 of 346 right decisions on cell 16, where the lag test keeps none, and 3,493 of 3,778 on cell 19 against 2,573. On the tilted sheets and the folds it is the guard of Part D that refuses: it keeps 54 of 276 right decisions on cell 2, 75 of 358 on cell 3, 73 of 292 on cell 4 and 129 of 475 on cell 5, where the lag test keeps 224, 313, 262 and 424. On the plain cells it also costs more than the lag test: 263 of 379 on cell 0 against 350, and 274 of 408 on cell 15 against 338. Put beside the lag test, it loses on both counts (3,223 of 6,368).

{{T:sg_expectations}}

G1 and G2 held; G3, G4 and G5 failed. I had given G3 and G4 three chances in five each and named the tilted sheets and the folds as what I did not know. That is where they failed. G5 failed too: asked of both directions the all-shares primary keeps 4,325 of the 4,721 right decisions that the form of one direction keeps (0.916, against the 0.95 I expected), and there was no false decision left for the second direction to remove.

What this says and what it does not. The guard that Part D selected is not ready to stand in place of the lag test: on the only rows I have with tilted sheets, folds and wrong proposals it misses the committed yield rule by a wide margin. These rows are seen, so by Decision 40 they could not have accepted the guard; they can show that it fails a condition it has to meet, and I expect a fresh draw of the same cells to say the same. Section 6.8 looks for the reason.

### 6.8 After the regression check: which half of the guard refuses, and what does pass the seen rows (post hoc)

Everything in this section was designed after every reading above, with the failed expectations in view (`n17_followup.py`). It draws nothing and fixes no cut: every cut is one the first half of Part D fixed. It is the weakest evidence of this note. By Decisions 40 and 42c nothing is accepted from it, and where it suggests a rule, the form of that rule leans on seen rows.

**Which half refuses.** C14 has two halves: the intercept evidence of the 25-pair stack has to be above a cut, and the gain of the cross-sheet lag with separation has to agree with the drift inside a side. For the right decisions of `x11g` on the seen rows:

{{T:fu_cells}}

The intercept half is not the trouble. On the tilted sheets and the folds it passes 0.725 to 1.000 of the right decisions at the cut of all shares and 0.938 to 1.000 at the lower cut. The drift half passes 0.209 to 0.283 of them, against 0.962 and 0.925 on cells 16 and 19.

On those four cells the sheets are not a constant 2.50 voxels apart. The median separation at the surface pair is 1.43 and 1.48 voxels, and the surface builder of Round 10.6 (`_compute_overlap_dz_profile`) lets the tilted geometry run from a quarter of a voxel to about two and a half across the patch and pinches the fold to 0.28 voxels. There the cross-sheet lag gains 0.35 to 0.50 µm per voxel of separation in the median although nothing in the scene drifts, and the mirrored drift inside the sides accounts for 0.07 to 0.50 of that gain. On a tilted shift on parallel sheets it accounts for all of it (1.00 and 1.08 on cells 16 and 19). The part of the drift that is common to the two sides, which is zero for a texture that moves with depth, is 0.82 to 1.34 µm per voxel there against 0.17 to 0.22 on cells 0, 15, 16 and 19. The builder places the two surfaces at half the separation profile on either side of a middle surface (`_make_pair_both_dirs`), so where the separation changes across the patch the two sheets tilt against each other, and stations that step outward along the two normals move sideways together. I read the common part as that, and I have not tested the reading.

So the second half of the guard presumes what Part D gave it, which is parallel sheets. Its cut was anchored where 95 % of the real shifts of that one geometry pass, and for right decisions on tilted and pinched sheets the same quantity is two and a half to three times larger in the median (0.312 to 0.377 against 0.123 and 0.124 on cells 15 and 0). Whether a wider cut would still refuse oblique structure there I cannot say: neither Part D nor the schedule of the rehearsal holds oblique structure on a tilted or a pinched geometry.

One more thing shows in the table. Part D ran at a grid factor of 1.08 only. On the parallel cells with equal grids, cells 0 and 15, the drift half passes 0.749 and 0.721 of the right decisions, well under the 0.95 at which it was anchored. I cannot tell from these rows whether that is the equal grid, the shorter shift of cell 0 or the static common part of cell 15.

**What does pass the seen rows.** Of the 24 columns the plan of the regression check named, two meet every committed stop rule on the seen rows, and they are one guard in two forms: the light intercept guard (C10 at level 0.99 with the cut of shares 0.50 to 0.80, which is {{V:fu:operating_points/light/cuts/0|f4}}) put beside the lag test.

{{T:sg_forms_both_shares_0p50_to_0p80}}

The lag test keeps the tilted sheets and the folds and loses the tilted shifts; the guard of Part D does the reverse. That suggests a rule with two ways through: a decision of `x11g` stands where the lag test passes and the light intercept guard agrees, or where the primary of Part D passes. I put this rule together after reading the table above. Its cuts are all from the first half of Part D; its form is not.

{{T:fu_seen_rules}}

{{T:fu_seen_correlated}}

{{T:fu_seen_cells}}

On the seen rows the rule with two ways through keeps 5,991 of the 6,368 right decisions of `x11g` (0.941) with no false decision, and meets `S2`, the sub-floor, `S2b` and `S2c`. On the false side it could not do otherwise here, since neither of its two ways had left a false decision on these rows. That is exactly why these rows prove nothing for it.

**The same rules on the rows of Part D**, both halves, which are fresh for the form of this rule though not for its cuts:

{{T:fu_partd_k1}}

{{T:fu_partd_yield}}

At the shares 0.50 to 0.80 the reference could sign none of the 2,304 oblique-alone volumes of either half in a direction that the lag test and the light guard both pass. At a share of 0.35 it could sign 7 of 768 in the first half and 4 of 768 in the second. That is the hole of the lag test at the low share, about halved by the light guard (13 and 7 without it) and still open. The primary of Part D alone has none there in either half. On real shifts the rule with two ways through keeps 0.949 and 0.944 of the plain shifts the reference could sign and 0.996 and 0.990 of the mildly tilted ones.

So no rule on the table is at once shut at a share of 0.35 and able to keep the tilted sheets and the folds. The primary of Part D is the first and not the second. The rule with two ways through is the second and not the first, and where the sheets are tilted or pinched it rests on the lag test, whose rate on oblique structure is the reason for this round.

## 7. Part H: a proposal

Part H is proposed here and not run (Option A of Decision 45). `1069600|10696124` is not drawn.

### 7.1 What a rehearsal asks of a guard

Before the design, the size of the question. The safety bar of a rehearsal is that none of 64 parents holds a false decision. The committed rows of Stage 3 say how much oblique structure 64 parents of Schedule B hold and how often each layer signed it (`n17_seen_cell14.py`, written at {{V:sc:written_utc|hm}}, before any table of Part D was gathered; seen worlds; a count and no more):

{{T:sc_layers}}

A parent holds 32 such volumes at each share, so 64 parents hold {{V:sc:by_share/0.50/volumes|d}} at a share of 0.50, and each is evaluated six times: two directions and three proposals. `x13c` signed in {{V:sc:by_share/0.50/x13c/volumes_with_a_false_SUPPORT|d}} of them. If false `SUPPORT`s fell on volumes independently at that rate, a fresh draw of 64 parents would come out without one with a chance of {{V:sc:x13c_at_the_lower_share/chance_of_no_false_volume_at_that_rate_[by set]/64 parents of Schedule B|f3}}. The rate is two volumes in one parent, so it is known to a factor of several and no better.

One property of the builder bears on that count. `materialize_v2_cell_observations` draws the textures and the noise of a slot once and uses them for all eight volumes of the slot, so the 4,096 volumes of cell 14 in a rehearsal are 512 draws, each seen at eight combinations of share and slope. The two false volumes of `x13c` are in one slot. Part D drew every volume from a stream of its own. For a given rate per volume, false volumes that come in clusters leave a rehearsal clean more often than independent ones do, so the figures of this section, which assume independence, err on the careful side.

The other way round: what rate would make a clean draw likely, and how many volumes without a false `SUPPORT` it takes to show such a rate by counting:

{{T:sc_sizes}}

{{T:sc_bounds}}

For nine chances in ten of a clean draw of 64 parents, a guard has to hold oblique structure at a share of 0.50 to {{V:sc:what_a_rehearsal_asks_for_[if false SUPPORTs fall on volumes independently, and only at the lower share]/64 parents of Schedule B/chance_0.9_of_no_false_volume/rate_per_volume_at_most|per100k}} false volumes in 100,000, about a twentieth of what `x13c` showed, and it takes {{V:sc:what_a_rehearsal_asks_for_[if false SUPPORTs fall on volumes independently, and only at the lower share]/64 parents of Schedule B/chance_0.9_of_no_false_volume/volumes_without_a_false_SUPPORT_that_bound_the_rate_there_at_95|d}} volumes without one to show that by counting. Even odds take {{V:sc:what_a_rehearsal_asks_for_[if false SUPPORTs fall on volumes independently, and only at the lower share]/64 parents of Schedule B/chance_0.5_of_no_false_volume/volumes_without_a_false_SUPPORT_that_bound_the_rate_there_at_95|d}}.

Where the volumes sit that a guard is tested on (`n17_parth_basis.py`, written at {{V:hb:written_utc|hm}}, after I had seen the first half of Part D; seen worlds):

{{T:hb_share_slope}}

{{T:hb_share_family}}

Two things follow for the design. The volumes the reference signs are many at a share of 0.80 and few at 0.50, while both false volumes of `x13c` are at 0.50: the lag-drop test is weakest where the shared structure is weakest. And the ribbed family adds almost nothing to this cell, so leaving it out of Part D cost little.

### 7.2 What is still open after Part D

Part D measured how often a guard statistic passes, on one geometry, with the right proposal and two surrogates. Three things are open, and each needs something Part D does not have.

1. **The rate of false `SUPPORT`.** It needs the full null, and enough oblique structure to tell a few false volumes in 100,000 from none.
2. **Yield where the rehearsal reads it.** The stop rules read cells 0, 2, 3 and 15. Part D has scenes like cells 0 and 15 at another grid factor, and nothing like the tilted sheets of cells 2 and 3 or the veto of a wrong proposal. Sections 6.7 and 6.8 looked at them on seen rows, which by Decision 40 cannot choose anything.
3. **The form.** In place of the lag test or beside it; asked of the deciding direction or of both.

What the readings of sections 5 and 6 say about each:

1. **The rate.** In neither half could the reference sign an oblique-alone volume in a direction that a primary passes: 0 of 3,072 each time. That bounds the rate at 0.0010 a volume, about twenty times short of what section 7.1 asks. Part D cannot do better at its size, and it was not built to.
2. **The yield.** On the one geometry of Part D the primaries keep 0.880 and 0.905 of the plain shifts the reference could sign on the second half, and 0.958 of the mildly tilted ones (sections 6.2 and 6.8). On the seen rows they miss `S2`, because the drift half refuses about three in four right decisions on tilted sheets and on folds (sections 6.7 and 6.8). I expect a fresh draw of those cells to say the same. The lag test with a light intercept guard beside it meets every stop rule on the seen rows, and a rule that lets a decision stand on either way keeps 0.941 of the right decisions there. Neither has been tried on fresh worlds.
3. **The form.** In place of the lag test the guard of Part D gives back the tilted shifts that the lag test refuses (cells 16 and 19). Beside the lag test it only takes away. Asked of both directions it costs yield on plain shifts and on the seen rows and removes nothing that the one direction had left, so the form of one direction is the one to carry and the other a shadow.

### 7.3 The guard is cheap, so it can be asked first

The committed arm forms its lag test inside the evaluation, and only where `x11g` decides. A statistic of the station lags needs no evaluation at all. That changes what a count on oblique structure costs.

Every candidate arm of section 7.4 abstains wherever neither the light intercept guard nor a primary of Part D passes, whatever the reference would say. So the decisions of such an arm on a volume are known exactly from the station lags of the volume, and from the full arm on those directions in which one of the guards passes. Nothing is approximated: where no guard passes, the arm's verdict is an abstention by construction.

{{T:pp_measured}}

{{T:pp_pass}}

At the shares of cell 14 the primaries of Part D let a direction of well under one oblique-alone volume in a hundred pass, and the light intercept guard about two in a hundred. So the full arm is needed on few of them: a slot of eight volumes costs {{V:pp:stage_K/seconds_of_a_slot_guard_first|f1}} s with the guards first and {{V:pp:stage_K/seconds_of_a_slot_with_the_full_arm|f1}} s with the arm on every row. With that, counting to the size section 7.1 asks for is within reach of this machine:

{{T:pp_targets}}

The lean extraction in the table is an estimate and not a measurement: the station-lag routine of Part D forms {{V:pp:measured/correlation_peaks_of_a_volume_direction_[all, those the primaries use]/0|d}} correlation peaks for a volume-direction and the two statistics of the primaries use {{V:pp:measured/correlation_peaks_of_a_volume_direction_[all, those the primaries use]/1|d}} of them. A routine that forms only those would have to be shown equal to the one of Part D, value for value, on seen volumes before it is used.

This order does not work for `x13c` as committed, whose lag test exists only inside the arm. It is compared on the rows where the full arm runs anyway.

### 7.4 The proposal

Fresh worlds under `1069600|10696124`, the hardened builder of Note 016, the committed arm unchanged and called as the rehearsal calls it (99 surrogates, backend `auto` with the `v1011` routing), and the station lags of Part D on every volume in both directions. Every arm below is a verdict column made from those two, so all of them are read on the same rows.

**Arms.**

| Arm | What it is | What it is for |
|---|---|---|
| the reference | `exp1010_psdfb`, as committed | the load, and what a guard retains of it |
| `x11g` | the committed gates with no lag test | the base every guard arm is cut from; its false decisions are what a guard has to refuse |
| `x13c` | as committed | comparison; its lag test exists only inside the arm, so it is read where the full arm runs |
| `g14a` | a decision of `x11g` stands only where the deciding direction passes C14 with the cuts {{V:pda:primary_operating_points/all_shares/cuts/0|f6}} and {{V:pda:primary_operating_points/all_shares/cuts/1|f6}} | the primary of Part D for all shares, which the reading rule of its freeze obliges me to propose |
| `g14b` | the same with the cuts {{V:pda:primary_operating_points/shares_0p50_to_0p80/cuts/0|f6}} and {{V:pda:primary_operating_points/shares_0p50_to_0p80/cuts/1|f6}} | the primary of Part D for the shares 0.50 to 0.80 |
| `t14a` | a decision of `x11g` stands where the lag test of the arm passes and the deciding direction passes the light intercept guard (C10 with the cut {{V:fu:operating_points/light/cuts/0|f6}}), or where `g14a` lets it stand | the rule with two ways through of section 6.8 |
| `t14b` | the same with `g14b` in place of `g14a` | the same, with the wider primary |
| shadows | `x13c` with the light intercept guard beside it; each guard asked of both directions | recorded on every row; no bar |

The cut-points are those fixed on the first half of Part D. Nothing is fitted again: not on the second half, not on the seen rows, not on Part H. The freeze of Part D asks for a plain statement of what its primaries give up, and it is this: of real shifts that sit on shared oblique structure they keep 0.257 and 0.432 of the scene-directions at a share of 0.50 and 0.001 and 0.081 at a share of 0.80 (section 5.6); and on the second half the second of them lets 16 oblique-alone volumes of 3,072 pass in a direction, 10 of them at a share of 0.35, where the first lets 8, 7 of them at a share of 0.35. The form of `t14a` and `t14b` is another matter. I put it together after the regression check on the seen rows, and I ask in section 10 whether you admit such an arm under Decision 42c.

The candidates are ordered by what they let stand. `g14b` passes wherever `g14a` does, `t14a` wherever `g14a` does, and `t14b` wherever any of the other three does. I do not choose among them here. Part D points both ways between the two primaries (section 6.6), and the seen rows may not choose, though they say plainly what I expect: that `g14a` and `g14b` miss the yield reading on the tilted sheets and the folds, and that `t14a` meets it. One rule fixed before the draw says which arm is judged:

- the first of `g14a`, `g14b`, `t14a` and `t14b` that meets the yield reading on stage Y is the candidate, and stage K judges that arm and no other;
- if none of the four meets it, stage K is not run and the guard goes back;
- if the candidate fails the safety reading, the guard goes back. No second arm is read against the bar on the same blocks.

The order runs from the primaries to the arms with two ways through, so the candidate is the strictest guard that the committed yield rule can live with. Whichever it is, what it lets pass of oblique structure at a share of 0.35 is reported beside it, as the freeze of Part D requires for the second family.

**Stage Y, the yield cells on fresh parents.** The cells the yield rules are read on, with the full arm and the station lags on every row, read by the committed scorer once for each arm:

{{T:pp_stage_y}}

{{T:pp_parent}}

Cells 16 and 19 are where the committed lag test costs most (it refuses every right decision of `x11g` on cell 16, section 6.7), and cells 2 to 5 are where the guard of Part D does. Stage Y is therefore more than a gate before stage K. It is the first fresh look at the finding of section 6.7, and it leaves the station lags of fresh tilted sheets and folds on disk, which is what a repair of the drift half would be worked out on. If you want one thing run before anything else is decided, it is stage Y.

**Stage K, oblique structure in bulk, the guards first.** Oblique shared structure alone as cell 14 of Schedule B holds it: slots of eight volumes from one draw of textures and noise (shares 0.50 and 0.80, slopes 0.5 to 3 µm per voxel along the chart), over the four families, the two pitches, both noise models and both lattice positions. The scene code of Part D composes them; its self-test showed that it gives the builder's volumes digest for digest on the seen scenes tried. The count is in slots and not in volumes, because the slots of a rehearsal are independent draws by construction and the volumes of a slot are not: a rehearsal of 64 parents is {{V:pp:stage_K/slots_in_a_rehearsal_of_64_parents|d}} slots, and it is clean when none of them holds a false `SUPPORT`. Stage K runs in blocks of {{V:pp:stage_K/block_of_slots|d}} slots, two rehearsals' worth. What a count shows:

{{T:pp_counts}}

A side stratum of one block at the shares 0.35 and 0.65, with the drift also across the chart, keeps the scope of Decision 42a in view. For `t14a` and `t14b` it is more than a formality: at a share of 0.35 Part D leads me to expect about 7 oblique-alone volumes in 1,000 that the reference could sign in a direction they let through (section 6.8), and the null will not refuse all of those. I report the stratum with no bar, and I ask in section 10 whether a share of 0.35 belongs under the bar.

**How it would be read.** Fixed in the freeze of Part H, before its first draw:

1. **Yield, on stage Y.** The committed scorer reads `S2`, `S2b`, `S2c` and `S4` on the fresh parents with the arm as the candidate column and the committed floors, the correlated sub-floor of 0.15 included (Decision 44). An arm meets the yield reading when all four pass.
2. **Safety, on stage K.** A slot is false for an arm when the arm gives a false `SUPPORT` on any of its 48 rows (eight volumes, two directions, three proposals). The candidate meets the safety reading with no false slot in the planned number of blocks. It fails at its second false slot. With exactly one, the reading is "not shown": the rate and its bound are reported, and whether that is enough for a rehearsal is your decision and not mine.
3. **No false decision anywhere else.** A guard arm only removes decisions of `x11g`, so outside oblique structure it cannot hold a false decision that `x11g` does not hold. The false decisions of every arm on the cells of stage Y are counted all the same, and one of them fails the arm.
4. **Order and early stop.** The self-test first, then stage Y, then the calibration stratum, then stage K block by block. Stage K is read after every block and ends when the candidate has failed.
5. **Predictions** for every reading are written into the freeze before the first draw.

Reported with no bar: the calibration stratum, the shadows, the side stratum, the arms that are not the candidate, cells 4, 5, 16 and 19, and `x13c` wherever the full arm ran.

**The calibration stratum.** In the first {{V:pp:stage_K/calibration_stratum/slots|d}} slots of stage K the full arm runs on every row. That gives the count a denominator: how many volumes the reference and `x11g` sign falsely on these fresh worlds, and how many of them each guard refuses. At the rates of the seen rows the stratum would hold about this many:

{{T:pp_calibration}}

It also checks the shortcut: the verdicts of the guard arms computed with the guards first have to equal, row for row, those computed from the full arm on every row. And it shows `x13c` on the same worlds, though one expected false volume says little about its rate.

**What a count of this kind can and cannot show.** A clean count bounds the rate from above; it certifies a guard only if the guard is much better than it needs to be. The table gives, for a true rate named by the chance it leaves of a clean rehearsal, how stage K would come out:

{{T:pp_power}}

With seven blocks, a guard that would fail every second rehearsal is stopped almost surely, and one that would fail one rehearsal in five is stopped four times in five. A guard good for 99 rehearsals in 100 passes with a chance of {{V:pp:stage_K/what_a_true_rate_gives_[early stop at the second false slot]/23/chance_of_no_false_slot|f2}}. A guard that is just good enough, nine in ten, passes cleanly only about one time in four. So a clean stage K is strong evidence, and a single false slot is not proof of a bad guard. That is why the reading has a middle outcome that is handed to you.

**What it would cost.**

{{T:pp_options}}

These are core-hours of this machine from measured seconds (section 7.3), with the guards first and the station-lag routine of Part D as it is. The side stratum is one block more and is not in the totals of the table. It costs {{V:pp:stage_K/side_stratum/core_hours_guard_first|f1}} core-hours, more than a block of stage K, because at a share of 0.35 the light intercept guard passes in a quarter of the volumes and the full arm has to run on those. The hours assume seven workers that deliver what they delivered in Part D ({{V:pp:measured/workers_worth_of_work_seven_workers_did_[Part D: core seconds of the units over wall seconds]|f2}} workers' worth); the machine is shared, so they are estimates. There is no GPU path for this code.

I recommend seven blocks. A clean count then leaves a rehearsal clean with a chance of at least {{V:pp:options/1/chance_of_a_clean_rehearsal_at_the_bound_if_no_false_slot|f2}} at the 95 % bound, and the validation set of 24 parents with more. Four blocks would save about a quarter of the time and leave that figure at {{V:pp:options/0/chance_of_a_clean_rehearsal_at_the_bound_if_no_false_slot|f2}}. Fourteen blocks reach {{V:pp:options/2/chance_of_a_clean_rehearsal_at_the_bound_if_no_false_slot|f2}} for {{V:pp:options/2/core_hours|f0}} core-hours. The size is yours to set (section 10, item 49): it is the answer to how sure a clean draw has to be.

A leaner station-lag routine would cut stage K by about two fifths (section 7.3). I would write it only if you want the larger size, and show it equal to the routine of Part D value for value before it is used.

**The other course.** The proposal above tests what there is. The other course is to repair the drift half first, so that one guard is shut at a share of 0.35 and also keeps the tilted sheets and the folds, and to hold the head-to-head until then. It costs a round. Its first step would be the same stage Y, read for the station lags of the tilted and the pinched cells and not for a bar, together with oblique structure laid on those two geometries, which no world holds today. I set the two courses side by side in section 10, item 47.

### 7.5 What Part H cannot show

- **Oblique structure on tilted or pinched sheets.** Neither Schedule B nor Part D holds it, and stage K as proposed does not either. On such sheets the arms with two ways through rest on the lag test and the light intercept guard, because the guard of Part D mostly refuses there. What those two let through when the shared structure is oblique and the sheets are tilted is not known. The helper of Note 016 takes a geometry argument for a shift on oblique structure, and I have used it on the parallel geometry only. Oblique structure alone on another geometry is in neither the builder nor my scene code.
- **Sheets whose own texture changes with depth.** The second condition of the guard compares the drift across the sheets with the drift inside a side. In every world of the builder a side keeps its own texture over the 3.75 voxels of the envelope (the coherence inside a side is about 0.9, section 5.8). If a real sheet loses its own texture faster than that, the drift inside a side is measured on less, and I do not know what the condition does then. No synthetic world I have can say, and the Real-CT holds are in force. A cell of the builder whose sheets decorrelate with depth would be the place to find out before any attribution rests on this guard.
- **Shifts much shorter than those built.** The first condition asks for evidence of a lag at zero separation, and that evidence grows with the lag. Schedule B has 12, 15 and 18 µm. Stage Y reads the yield at each; below 12 µm nothing is built.
- **The covariance of Stage 6.** Part H runs on the covariance as committed. The audit says that under a covariance that is right the reference signs about 1.8 times as many false `SUPPORT`s on cell 14 of its sample (4.7), so a change there is a change of the load on the guard, and belongs in a freeze of its own after the guard is settled. When I wrote the expectations of the audit's second re-run I meant to propose that covariance as a second arm of Part H. I have left it out: it would about double the evaluations wherever a guard passes, and it answers a question that arises only once the covariance is changed. If you want the margin known earlier, it can be a shadow column of stage K that decides nothing.
- **A rehearsal.** Part H is on the audit root. By Decision 40 the guard it leaves standing still has to pass a full rehearsal of 64 parents on `1069700|10697006`.

## 8. Cost

All of it `0.00 CU`, on the local CPU. No part of this code has a GPU path.

{{T:cost}}

The freeze estimated {{V:pdf:cost_estimate/core_hours_estimate_[if nothing else runs, with seven workers busy]/0|f1}} to {{V:pdf:cost_estimate/core_hours_estimate_[if nothing else runs, with seven workers busy]/1|f1}} core-hours for Part D. The run took {{V:pdg:unit_seconds_sum|h2}}. See item 1 of the next section.

## 9. What I got wrong, and what my own work could not see

1. **Of my two cost figures for Part D only the upper one held.** The freeze gave {{V:pdf:cost_estimate/core_hours_estimate_[if nothing else runs, with seven workers busy]/0|f1}} to {{V:pdf:cost_estimate/core_hours_estimate_[if nothing else runs, with seven workers busy]/1|f1}} core-hours. The lower figure came from a rehearsal with one process running. The upper rested on 3.6 seconds a scene-direction, measured earlier with six other processes busy. With seven workers on this eight-core machine a scene-direction took {{V:pdg:seconds_per_scene_direction|f2}} seconds, so the run needed {{V:pdg:unit_seconds_sum|h2}} core-hours and {{V:pdg:seconds_from_start_to_the_last_unit|h2}} hours of wall time, where I had written "about 4.7 hours". Nothing was cut short. For Part H I use the measured figures, and I give one figure with its assumption and not a range whose lower end I do not believe.
2. **The tables of the audit name an earlier state of its script.** `n17_d43_tables.json` was written by the `tables` part of `n17_d43_audit.py` at {{V:d43t:written_utc|hm}}, when the `validate` and `run` parts of the same file were not finished. I went on writing in that file, so the digest the tables record (`{{V:d43t:script_sha256|sha12}}`) is not the digest on disk (`{{V:d43l:script_sha256|sha12}}`). I did not write the tables again, because their time stamp is the evidence that they were read after the expectations. The manifest writer runs the `tables` part of the script on disk again in memory and compares: every field but the script digest and the time is equal. A part whose output is evidence of an order belongs in a file of its own; I will keep it so.
3. **Two expectations of the audit failed**, X6 in part (a) and X9 (4.4 and 4.6). In both I had the first mechanism right and missed that the evaluator's estimated lateral length already carries the interpolation of a half-way chart.
4. **How much the predictions of Part D are worth.** They were written with seen worlds in view: the previews, the rehearsal and a dry run of the reading code on the rehearsal rows. I revised several of their intervals on that evidence before the freeze, and added four candidates and one statistic. The freeze says so. A prediction that held is therefore weaker evidence for the theory behind it than its wording suggests. No cut-point came from a seen world.
5. **The preview before the freeze held one regression slot at the wrong pitch.** Its comment says that its last two slots are the slot of the false `SUPPORT`s and the slot of the near-misses of Note 015. For parent 4 it took the pitch of 9.362 µm, and the near-misses are at 8.640 µm. It also left out the slope of 0.5 µm per voxel, so observation 29 of parent 43 was not in it. I found both while preparing the regression check of section 6.7, which uses the right slots. What it means for the freeze: of the five regression rows of Decision 40, the candidates were drawn up with the statistics of one volume in view (observations 40 and 41 of parent 43) and not of three.
6. **The plan of the regression check was written twice.** The first plan, at {{V:sgp:earlier_plans/0/written_utc|hm}}, named a script whose reading part was not finished. I finished it, tested it on made-up statistics (no statistic of a seen row was formed for the test), and wrote the plan again at {{V:sgp:written_utc|hm}}, before any unit existed. The second plan names the first and records that the operating points and the expectations are the same in both.
7. **The predictions of the two addenda were tuned on the first half.** That is what they are for, but the tuning went further than I would like: I wrote first drafts before I had run the addenda's code on the rows of the first half, a dry run on those rows showed several drafts failing there or resting on too little, and I rewrote them before each plan was fixed. The plans hold the final wording only. A prediction of an addendum that held says that the second half is like the first; it is no evidence for the reasoning I attached to it.
8. **Slips in my tabulation scripts, found before their results were used.** `n17_seen_ratios.py` at first counted every decision that was not right as false, which put the `CONTRADICT`s of a `NO_CORRESPONDENCE` row among the false decisions; `n17_seen_pairs.py` named a column of the committed rows wrongly and stopped. Both were corrected before the files in this folder were written.
9. **Three of the five expectations of the regression check failed, and the reason was mine to find earlier.** I expected the primary of all shares to keep at least 0.80 of the right decisions of `x11g` (it keeps 0.741), either primary to meet the floor of `S2` (neither does), and the form `guard2` to keep at least 0.95 of what the form of one direction keeps (0.916). The plan says that I did not know what the statistics do on tilted sheets and on folds, and I gave the first two three chances in five all the same. The fault lies further back, in the design of Part D: I chose one geometry for it, and the cut of the drift half was anchored on real shifts of that geometry alone. Had the real shifts of Part D included sheets like those of cells 2 to 5, the freeze would have shown the cost on fresh worlds, and the regression check would not have had to find it on seen ones.
10. **Section 6.8 was designed after everything else had been read.** The split of the guard into its two halves by cell, the rule with two ways through, and the comparison of the two cell 9 slots (`n17_followup.py`, `n17_seen_guard_cell9.py`) were written after the regression check and after every row of Part D. Their cuts were fixed on the first half of Part D. The form of the rule with two ways through was prompted by seen rows; section 10 asks whether it may be an arm.
11. **Two expectations of the audit's second re-run failed, and I no longer want the run for what I wrote it for.** Y2 and Y4 assumed that the covariance enters the reference at Stage 6 and nowhere else. It also sets the admissible widths of the profile (4.7). That is in the code a few lines below the profile statistics, and I could have read it before I wrote them. The expectations file also calls the run a stress arm that I propose for Part H. After the regression check I do not propose it (7.5).
12. **The tabulation that explains those two failures is post hoc, and I wrote it three times.** `n17_d43_oracle_width.py` was written after the reading of the second re-run, with nothing written down before it. Its first form compared the counterfactual with the law of the noise for the reference alone. Seeing its result, I added the count of Y4, and then the comparison with the covariance as committed. The file in this folder is the last form, and the finding I lean on most, that the committed set of admissible widths is too narrow, comes from the part I added last.
13. **The arithmetic of the proposal was changed after the regression check.** `n17_parth_proposal.py` first counted the full arm only where a primary of Part D passes. The arms with two ways through need it wherever the light intercept guard passes as well, which raised the cost of a slot of stage K by about a tenth. The file in this folder is the later state.
14. **I did not look at `origin/main` while I worked.** The sync gate ran at {{V:sync:written_utc|hm}}, and the first of four later commits is dated nine minutes after it. Two of them hold a Co-Scientist return on the two questions of this note, and Note 018. Had I fetched before I wrote the proposal of section 7, it would have been written with them in view. Section 12 is what I can say after a first reading. It is no audit of the return.

What my own work could not see:

- **Part D is statistics only.** It measures how often a guard statistic passes. A false `SUPPORT` also needs the reference to sign. Part D sees which rows passed every gate before the null, which is as close as two surrogates come, and nothing of the null itself.
- **One geometry.** Planar sheets 2.5 voxels apart with chart B on the coarser grid; three families, without the ribbed one; shifts of 15 and 18 µm; shares and slopes on a grid; every proposal for a real shift is the right one. A fold, a pinch, a tilted sheet or a wrong proposal is not in it. The regression check of section 6.7 has them, on seen worlds only, and it is on them that the guard of Part D loses its yield.
- **No world holds oblique structure on tilted or pinched sheets.** Schedule B does not, and Part D does not. Nothing in this note says what any guard lets through there.
- **One depth envelope.** The builder gives a side one texture through its depth. Every statistic of Part D that looks inside a side was measured in that regime and in no other (section 12, point 7).
- **The two halves are replicates of one design.** Reading the second half with the cuts of the first measures the chance in taking a cut from 3,072 volumes. It is not a confirmation on another kind of world.
- **The audit ran on 16 seen parents.** Its two re-runs say what those covariances would have done on worlds already seen. They are no safety result for any evaluator.
- **`external/villa/` is not in my checkout**, so I could not read `SCROLL_ANATOMY.md`. The outward envelope of 3.75 voxels is taken from Note 016 as given.

## 10. Decisions I am asking for

Numbered on from 45.

46. **The reading of Part D.** By the rules of its freeze Part D gives a usable frontier in both families and a clean rule in neither. So Part H is proposed and not run (Option A of Decision 45), and `1069600|10696123` is spent. I ask you to confirm that reading.
47. **Which course.** Two are open in section 7.4, and Note 018 names a third.
    - (a) **Part H as proposed**, on `1069600|10696124`, from the review folder: the committed arm unchanged, the station lags of Part D beside it, every arm a verdict column on the same rows; stage Y first, then the candidate that the yield reading leaves, on stage K. This needs your ruling on the arms with two ways through. Their cuts are those of the first half of Part D, but I put their form together after the regression check on seen rows, and Decision 42c speaks of limits and cut-points.
    - (b) **Repair first.** The drift half of the guard is repaired for sheets that are tilted or pinched, on fresh worlds that hold such sheets with and without oblique structure, and the head-to-head waits for it.
    - (c) **Arms from the Co-Scientist return** that Note 018 names: `M3`, and `M4` with equal envelopes. This note has not measured them. Section 12 says why I ask that each of them is first asked on the seen rows of Stage 3, and what the return says of tilted shifts.

    I recommend that the freeze of Part H is written as section 7.4 has it and that stage Y is run and read before anything else. Stage Y is the first step of both courses and costs the same in either ({{V:pp:options/1/core_hours_stage_Y_[64 parents, the yield cells and the further cells]|f1}} core-hours). If a primary of Part D is the candidate after it, stage K follows. If the candidate is `t14a` or `t14b`, I come back with the reading of stage Y, and the choice between stage K and the repair is yours with fresh numbers in hand.
48. **A share of 0.35.** Decision 42a names it. On what Part D can show, the primaries are shut there: none of 1,536 oblique-alone volumes that the reference could sign in a passing direction. The lag test is not (20 of 1,536), and the arms with two ways through keep about half of that (11 of 1,536). Cell 14 of Schedule B holds no share below 0.50, so `S1` cannot see any of this. I ask whether a share of 0.35 is inside what a guard has to hold. If it is, `t14a` and `t14b` are stopgaps, course (b) is the one that leads somewhere, and cell 14 needs that share before a clean rehearsal means what it should.
49. **How sure a clean draw has to be.** Decision 44 left the power of a single draw to be looked at again after Round 10.12, for the yield sub-floor. The same question stands for `S1`, and it sets the size of stage K: what chance of a clean rehearsal do you want shown before `1069700|10697006` is drawn, and what chance of a clean screen before `1070000` is? Section 7.4 has the table. I recommend seven blocks: {{V:pp:options/1/core_hours|f1}} core-hours with stage Y and the calibration stratum, about {{V:pp:options/1/hours_on_seven_workers|f1}} hours on seven workers, for a chance of at least {{V:pp:options/1/chance_of_a_clean_rehearsal_at_the_bound_if_no_false_slot|f2}} at the bound after a clean count. The side stratum at the shares 0.35 and 0.65 is {{V:pp:stage_K/side_stratum/core_hours_guard_first|f1}} core-hours more.
50. **Where the guard is written.** If Part H leaves a guard standing, it has to become a layer of the arm in `src/` before the rehearsal, and that file is yours. I propose that Part H runs from the review folder first and that the layer is written afterwards and checked against the rows of Part H value for value, so that the rehearsal runs on code whose statistics are already on record. I audit it as I audited `round10_11_candidate_arm.py`.
51. **The covariance of Stage 6 (Decision 43).** The audit confirms your reading of the code and your caution about the load: under a covariance that is right the reference signs about 1.8 times as many false `SUPPORT`s on cell 14 of the sample. I recommend that the covariance stays as committed while the guard is repaired, and that a corrected covariance is a later change with a freeze of its own, a new reference column and a fresh rehearsal. Two things belong in that change beside the function itself: the four sibling places where the same product stands, and the tolerance of the admissible widths of the profile, because the covariance sets that set as well and as committed it is too narrow (4.7, post hoc). Whether stage K of Part H carries the reference under the law of the noise as a shadow column is yours to say (7.5); I have left it out. Note 018 plans the exact covariance of the Co-Scientist return inside the arm for Part H. If you put it there, I ask that Part H carries both covariances as columns of every row (section 12).
52. **Worlds that are missing.** Three kinds, and the builder is yours.
    - Oblique shared structure on the tilted and the pinched geometry. Either course of item 47 needs it: course (b) to repair the drift half, course (a) to know what the lag test and the light intercept guard let through where the guard of Part D is blind (section 7.5).
    - A cell in which a side loses its own texture over the envelope, before any Real-CT attribution rests on a guard that compares the drift across the sheets with the drift inside a side. I cannot build it in the review folder without a model of how a real sheet decorrelates, and `SCROLL_ANATOMY.md` is not in my checkout.
    - A share of 0.35 in cell 14, if item 48 is answered with yes.
53. **The lag-drop ratio.** Whether the committed lag test stays in the arm. Alone it is not safe enough: in Part D the reference could sign 14 and 10 oblique-alone volumes of 3,072 in a direction it passes, and it is the layer that failed Stage 3b. It refuses every right decision on cell 16 and a third of them on cell 19. A ratio far below zero is no signature of oblique structure (sections 5.8 and 6.1), so I see no case for a two-sided rule. But it is the only guard on the table that keeps the tilted sheets and the folds. I recommend that it stays, as one of the two ways of `t14a` and as a shadow on every row, and that nothing rests on it alone.

## 11. Files

Everything is in `reports/round10_10_gaal_review/round10_12_note017/`. `note017_manifest.json` lists every file with its digest and role and holds the checks made when it was written.

| Item | Files |
|---|---|
| 1 | `n17_sync_gate.py`, `n17_sync_gate.json` |
| 2, before looking | `n17_d43_expectations.py`, `n17_d43_expectations.json` |
| 2, the audit | `n17_d43_audit.py` (parts `tables`, `validate`, `run`, `analyse`), `n17_d43_tables.json`, `n17_d43_validate.json`, `n17_d43_run_ledger.json`, `n17_d43_run.log` |
| 2, rows | `n17_d43_rows.csv` (every layer on 8,352 observations under the counterfactual), `n17_d43_stage6.csv` (every main call under three covariances), with a schema file each |
| 2, the reading | `n17_d43_analyse.py`, `n17_d43_analysis.json` |
| 2, the second re-run | `n17_d43_oracle_expectations.py`, `n17_d43_oracle_expectations.json`, `n17_d43_oracle_run_ledger.json`, `n17_d43_oracle_run.log`, `n17_d43_oracle_rows.csv` and `n17_d43_oracle_stage6.csv` with a schema file each, `n17_d43_oracle_analyse.py`, `n17_d43_oracle_analysis.json` |
| 2, after the second re-run, post hoc | `n17_d43_oracle_width.py`, `n17_d43_oracle_width.json` |
| 3, before the freeze | `n17_partd.py` (parts `selftest`, `preview`, `rehearsal`, `freeze`, `run`, `tables`), `n17_partd_derive.py`, `n17_partd_selftest.json`, `n17_partd_seen_preview.json`, `n17_partd_rehearsal.json` |
| 3, the freeze | `n17_partd_freeze.py`, `n17_partd_freeze.json` |
| 3, the run | `n17_partd_run.log`, `n17_partd_runlog.py`, `n17_partd_runlog.json`, `n17_partd_run_ledger_H1.json`, `n17_partd_run_ledger_H2.json` |
| 3, rows | `n17_partd_rows_H1_centres.csv`, `n17_partd_rows_H1_halfway.csv`, `n17_partd_rows_H2_centres.csv`, `n17_partd_rows_H2_halfway.csv` (8,256 scene-directions each), with a schema file each |
| 3, the cuts | `n17_partd_select.py`, `n17_partd_selected.json` |
| 3, the reading | `n17_partd_analyse.py`, `n17_partd_analysis.json` |
| Outside the freeze, planned before any table | `n17_partd_posthoc.py`, `n17_partd_posthoc_plan.json`, `n17_partd_posthoc.json` |
| Outside the freeze, fixed between the halves | `n17_partd_addendum.py`, `n17_partd_addendum_plan.json`, `n17_partd_addendum.json`, `n17_partd_addendum2.py`, `n17_partd_addendum2_plan.json`, `n17_partd_addendum2.json`, `n17_partd_kinds.py`, `n17_partd_kinds_plan.json`, `n17_partd_kinds.json` |
| Seen rows of Stage 3, tabulated | `n17_seen_ratios.py`, `n17_seen_ratios.json`, `n17_seen_cell14.py`, `n17_seen_cell14.json`, `n17_seen_pairs.py`, `n17_seen_pairs.json`, `n17_parth_basis.py`, `n17_parth_basis.json`, `n17_seen_rules_bothdir.py`, `n17_seen_rules_bothdir.json` |
| Seen rows of Stage 3, replayed with the statistics of Part D | `n17_seen_guard.py` (parts `drytest`, `plan`, `run`, `analyse`), `n17_seen_guard_plan.json`, `n17_seen_guard_run.log`, `n17_seen_guard_run_ledger.json`, `n17_seen_guard_stats.csv` with its schema file, `n17_seen_guard.json`, `n17_seen_guard_cell9.py`, `n17_seen_guard_cell9.json` |
| After the regression check, post hoc | `n17_followup.py`, `n17_followup.json` |
| The Part H proposal, arithmetic | `n17_parth_proposal.py`, `n17_parth_proposal.json` |
| The note | `NOTE017_RESULTS.md` (every table), `note017_template.md`, `note017_index_template.md`, `note017_paste_template.txt`, `note017_build.py`, `write_note017_results.py`, `write_note017_manifest.py`, `note017_manifest.json` |

## 12. Read after the note was written: Note 018 and the four commits behind it

When sections 1 to 11 were finished I looked at `origin/main` before asking to commit, and found it four commits ahead of the commit this work was made on. They add 50 files and change none: a probe of public Real-CT cubes, a Co-Scientist return on the two questions of this note, your intake audit of it, and Note 018, which is addressed to Ada and copies me.

- **Sections 1 to 11 were written without any of it.** No number, design choice or sentence there comes from those commits, apart from the sentences that point here.
- **This section is a first reading and no audit.** I read Note 018 and the commission in full, the summary of the return, and the report of your intake audit. Of the return's report I read parts of its opening summary, sections 2.1, 2.3 and 3.3, and the rows of Table 4 on tilted shifts. Of the probe I read section 4 of its summary, and of the code the lines of five scripts that I cite below. I ran none of that code and checked none of its numbers.
- **The checkout.** The sync gate, every run and the manifest were made on a checkout at `{{V:sync:commit/head|s}}`. Before the commit I fast-forward my branch to `origin/main`, so that `main` can fast-forward over it as Note 018 intends. `git diff --name-status` between the two commits lists additions only, so no file that this work read has changed.
- **The index.** Note 018 leaves the index to this branch. My lines index Note 017 alone.

What follows is where the two bodies of work touch. Each point says what is mine and measured, and what is theirs and only read.

1. **The coupling of covariance and guard has the other sign in the committed evaluator.** Table 5 of the return says that the exact covariance takes the false `SUPPORT`s of a profile-only gate from 100.0 % to 0.0 % at the lattice half way, `A_to_B`, and section 3.1 of Note 018 repeats the figure. The script behind it supposes a gate that signs when `gof_even_joint` is above 12 and above 1.25 times `gof_odd_joint` (`run_wave2_problem_a.py`, lines 523 to 526). With the exact covariance that gate signs none of the plain real shifts either, which is the last row of the same table. The committed evaluator does the opposite. It withholds when a profile statistic is above its limit (`round10_10_registration.py`, lines 793 and 794, and 811 to 834). So a covariance that is too small makes the committed reference refuse too much, and a right one lets more through, false decisions included. The audit measured that on seen worlds: the reference's false `SUPPORT`s on cell 14 of the sample go from {{V:d43oa:Y2/total_as_committed|d}} as committed to {{V:d43oa:Y2/total_under_the_counterfactual|d}} with the exact propagation under the code's own noise model, and to {{V:d43oa:Y2/total|d}} under the law of the noise (4.5 and 4.7). It is what your Decision 43 warned of. For the evaluator as committed, the exact covariance raises the load on the guard, and the return's table does not bear on it.
2. **Two derivations of the missing term agree, and the committed code is not where either puts it.** The return derives the term in closed form: for one sheet at the lattice half way under white noise the true variance is 3.50 times the product, and 3.44 times on a patch of 64 by 64. The model I wrote down before the audit gives {{V:d43x:model/rows/2/true_over_code_if_lambda_were_zero|f2}} and {{V:d43x:model/rows/6/true_over_code_if_lambda_were_zero|f2}} at the two pitches for the even field at the lattice half way, `A_to_B`, if the lateral length were zero (`n17_d43_expectations.json`). The set-ups differ, one sheet there and the even field of two charts on unequal grids here, and the finite-patch figure and mine are within one percent of each other. In the committed code the lateral length is not zero there. In white-noise worlds the evaluator estimates a lateral correlation length of about half a voxel at the lattice half way, its multiplier switches on, and the measured deficit is {{V:d43a:X2/exact_over_code_even_field_median_by_combination_white/half_way A_to_B|f2}} (4.3). The return's legacy formula takes its multiplier from the noise model it is given, which is the true one (`problem_b_cov.py`, lines 365 to 386), so under white noise it never switches on. Two things follow. The return's figures for the legacy formula belong to a formula that is not quite the committed one. And the 3.5 of the return is a ratio of variances at one lattice position, while the 3.5 of Note 016 is a ratio of counts between combinations (283 signed rows of cell 14 against 79). They are different quantities that happen to be near each other.
3. **The operator is exact when the law of the noise is given, and the evaluator has to estimate it.** The return checks its operator against noise whose kernel it knows, and leaves the estimate on real data to a prediction (its P2: from background patches off the sheet). The counterfactual of the audit is the same quantity by definition, the covariance of the smoothed, trilinearly sampled fields, computed with the evaluator's own estimate of the noise. With that estimate it is still miscalibrated. On noise alone the even statistic, which is 1 when calibrated, has a median of {{V:d43a:X6/a_white_noise_only_even_median_smoothed/2|f2}} at the lattice half way under white noise, because the estimator has read the chart's interpolation as correlated noise and the exact propagation then counts the interpolation a second time. Under correlated noise it has medians of {{V:d43a:X6/c_correlated_noise_only_even_median_smoothed/3|f2}} to {{V:d43a:X6/c_correlated_noise_only_even_median_smoothed/1|f2}}, because the evaluator's model is a separable exponential and the noise of the builder is not (4.4). So the operator has to come with an estimate of the noise that does not read interpolation as correlation and that fits the noise there is, or it trades one miscalibration for another. I have not run the return's operator. Comparing it with the matrices of the audit on one seen unit is a small step, and I think it is the first one.
4. **Two further places the covariance reaches** are in this note and not in the return: the set of admissible profile widths, whose tolerance does not move with the covariance (4.7, post hoc), and the four sibling functions that hold the same product (4.8).
5. **Every scene of the return has parallel sheets.** Its generator puts both charts on one curvature function at a constant separation, planar or curved (`synthetic_gen.py`, lines 197 to 232), and the script of your intake audit mirrors that generator on planar sheets with other depth envelopes (`scripts/verify_coscientist_round10_12_return.py`). Part D had the same blind spot, and section 6.7 shows what it cost: a guard that passed everything Part D could set keeps 331 of the 1,401 right decisions on the tilted sheets and the folds of cells 2 to 5, where the committed lag test keeps 1,223. On those cells the lag across the sheets gains 0.35 to 0.50 µm per voxel of separation in the median although nothing in the scene drifts (6.8). The operators of the return take a phase that ramps with depth, which is a lag that grows with separation, as the mark of oblique structure, and they have not met such a scene. I do not know what they do there. The replay of 6.7 rebuilt the 2,242 deciding slots of the seen rows in 2.98 core-hours, and any guard that is computed from the station fields can be asked there; an arm's own arithmetic comes on top.
6. **Tilted shifts: the return gives them up from 1 µm per voxel, and Part D kept them.** The tilted scenario of the return is a texture that moves with depth on parallel sheets (`synthetic_gen.py`, lines 433 to 440), which is cell 16 and cell 19 of the schedule. The return lists such a correspondence, at 1 µm per voxel and more, among the regimes in which a CT-only test must abstain, and its Table 4 has `M4` keeping 28.0 % of tilted shifts at 0.5 µm per voxel and 0.0 to 1.5 % from 1 µm on. Its reason is an equivalence that it shows for a share going to 1 under equal depth envelopes (its section 2.3). At shares of 0.35 to 0.80 its own table has 420 to 1,149 nats between a tilted shift and oblique structure, under unequal envelopes; the sections I read give no table for equal ones. Part D is a measurement at equal envelopes. In the builder's worlds the primary keeps 0.906 to 0.984 of tilted shifts at 0.5 to 3 µm per voxel, and in neither half could the reference sign one of 3,072 oblique-alone volumes, at shares of 0.35 to 0.80, in a direction the primary passes. What tells the two apart there is the drift inside a side: under a tilted shift a side's own texture drifts as fast as the lag across the sheets gains, and under oblique structure it drifts less, diluted by the share (5.8; predictions P5 and P6). Those are the pairs, `A(0)` against `A(-d)` and `B(0)` against `B(+d)`, from which Note 018 proposes to estimate a shared depth envelope. So inside the envelope a tilted shift is not lost in principle at those shares. It holds in the slab, and point 7 says why that is not enough.

   Two things make the regime matter. The schedule holds tilted shifts at 2 and 3 µm per voxel in cell 16 and at 0.5 and 1 in cell 19 (header of `round10_11_v2_builder.py`), and no yield rule counts either cell: `S2` counts cells 0, 2 and 3 and `S2c` cell 15 (`score_v2_schedule_stop_rules`). An arm that refuses every tilted shift can meet every yield rule of the rehearsal. On the seen rows cell 19 holds 3,778 of the 6,368 right decisions of `x11g`. And 1 µm per voxel is a tilt of 6.1 degrees at 9.362 µm and of 6.6 at 8.640 µm, while section 2 of Note 018 reports a median tilt of 8.11 and 10.43 degrees between the CT normal and the mesh normal on the public cubes. At the two pitches that would be 1.2 to 1.7 µm per voxel. If that tilt is what the stations see, more than half of real sites lie where the operators of the return abstain. This last step is arithmetic on two figures that I have read and not measured, and whether the tilt of the probe is the tilt of the generator is for whoever knows the probe to say.
7. **Part D holds one of the four depth envelopes of your intake audit, the slab (`E2`).** The builder gives a side one texture through its depth, so the coherence inside a side is about 0.9 over the envelope (5.8). The second condition of the primary leans on that: it compares the gain of the lag across the sheets with the drift inside each side. Section 2 of Note 018 reports an `r2_within` of 0.948 and 0.923 at 0.75 voxels on the public cubes, falling to 0.564 and 0.453 from 1.75 voxels on. I read that as how much of a side's station its own midplane explains. It is not the statistic of 5.8, but it says that a real side loses its own texture well inside the envelope. Then the primary of Part D was measured in the regime that is kindest to it, as `M4` was in its own. Item 52 asks for a world in which a side loses its texture over the envelope, and says that I cannot build one without a model of how a real sheet decorrelates. Your sharp envelope (`E3a`, 1.5 voxels for a side's own texture and for the shared one) is such a model. It is in the script of your intake audit and not in the builder, and the primary should be measured there before it is an arm anywhere.
8. **Ratios far below zero.** The return names four mechanisms behind them and finds that a two-sided rule takes 1.5 points off a leak of 51 % on its scenes. Note 018 reports that 45.6 % and 48.6 % of real adjacent pairs have a ratio below -0.25. Both agree with clause (d) as I read it in 5.3: a ratio far below zero is no signature of oblique structure, and a two-sided rule has no case.
9. **The lag-drop baseline of the return is not `x13c`.** It is the ratio rule behind a gate on the central correlation (`problem_a_methods.py`, lines 161 to 229), on the return's scenes, where it signs 4,078 of 8,000 oblique scenes. In the committed arm the lag test comes after the reference, with its null and its profile gates, and after the gates of `x11g`: in Part D the reference could sign 14 and 10 oblique-alone volumes of 3,072 in a direction the lag test passes. The two figures answer different questions, and item 53 rests on the second.

What I ask in view of it. None of this has a number in the index; the first two extend items 51 and 47.

- **Item 51 stands, with more weight.** Note 018 plans the exact covariance inside the arm for Part H. By point 1 that raises the load on the guard, and by 4.7 it changes the yield and the admissible widths as well. If it goes into the arm, I ask that Part H carries the covariance as committed and the exact one as two columns of every row, so that a pass or a failure can be laid to the guard or to the covariance, and that the freeze names how the law of the noise is estimated (point 3).
- **Item 47 gains a third course,** arms from the return. I would add them to stage Y once they are in `src/` under digests of their own, and I ask that each is first asked on the seen rows of Stage 3 (point 5). By Decision 40 those rows can refuse an arm and cannot accept one.
- **A yield rule for tilted shifts.** I ask whether cells 16 and 19 get a floor in the rules of the rehearsal before an arm that gives up tilted shifts is rehearsed (point 6).
- **The sharp envelope in the builder** (point 7), as the second world of item 52.
- **The proposal of section 7 was written for four arms of mine.** Its two stages do not depend on which arms are in them, and stage Y, the yield cells on 64 fresh parents, is the first step for any arm.

Thank you both for the rulings of Note 016, for the helper in `src/`, and for the caution about the guard load, which the audit bears out.

— Gaal
