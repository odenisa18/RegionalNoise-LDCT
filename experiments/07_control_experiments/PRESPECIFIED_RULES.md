# Pre-specified hypotheses and interpretation rules

Each rule below was written before the experiment it governs was run. The dates come from the authors' research log.
This repository was created later, so its git history does not timestamp them.

Common elements:
- CPM differences use a paired bootstrap over scans (2000 replicates).
- The strata are computed by `06_nodule_level/a7_strata_experiments.py`.
- "≤150 HU" is the stratum of 593 scans whose simulated noise at 10 % of the original exposure is at most 150 HU (measured in
  `05_natural_noise/a5a_measure_simulated_noise.py`). "All" is the 888 scans.

## E2L: lung-matched image-domain comparator (fixed 3 Dec 2026, before running)

- **Quantity:** ΔCPM(E2L NPS − dose_10), in the ≤150 HU stratum and on all 888 scans.
- **Reference:** the same difference for E2, which is −0.0306 [−0.0392; −0.0185] at ≤150 HU and −0.0482 on all
  scans.
- **Ratio:** R = ΔCPM(E2L) / ΔCPM(E2), computed per stratum.

| Result (E2L NPS) | Criterion | Permitted interpretation |
|---|---|---|
| NPS remains more harmful | upper 95 % CI < 0 and R ≥ 0.5 | stronger evidence that NPS texture matters, not only the lung excess |
| Difference shrinks considerably | upper 95 % CI < 0 and R < 0.5 | excess lung noise explains an important part; a smaller effect remains |
| Difference disappears | 95 % CI contains 0 | E2 does not independently support a texture effect; the message rests on the lung excess |
| (opposite) NPS less harmful | lower 95 % CI > 0 | reported as such; the texture claim is withdrawn |

White noise (E2L white − dose_10) is reported descriptively, with no test. E2L alone does not establish a causal
mechanism: after lung matching, the comparators' tissue noise is lower than ours (about 0.75–0.80×), so a different
variable changes.

## E2R: confirmatory replication of E2 (fixed 2 Dec 2026, before running)

E2 was designed after the dose-level results, so it is exploratory. E2R repeats E2 with new noise seeds and compares
the result against E1, the second realization of our simulator. None of these realizations had been seen before.

- **H1 (primary):** in the ≤150 HU stratum, ΔCPM(E2R NPS − E1) < 0, i.e. the upper limit of the 95 % CI is below 0.
- **H2 (secondary):** the same criterion on all 888 scans.
- **Descriptive:** white noise (E2R white − E1) on the same strata.

Each hypothesis is tested once, with no alternative variant. If H1 is not confirmed, the main message is reported as
exploratory.

Note added 29 Dec 2026, the rule above is unchanged: "none of these realizations had been seen" refers to the
comparison between models. E1 had already been compared with `dose_10` in the stability experiment (step 9), but
not with any image-domain model; the paper states this.

## E2V: image-domain comparator with a local variance map (fixed 9 Dec 2026, before running)

- **Quantity:** Δ_V = ΔCPM(E2V − dose_10), in the ≤150 HU stratum.
- **Ratio:** R = Δ_V / Δ_E2, with Δ_E2 = −0.0306 (E2 NPS − dose_10, same stratum).

| Result | Criterion | Permitted interpretation |
|---|---|---|
| Difference disappears | 95 % CI contains 0 | the problem is stationary noise, not image-domain insertion itself |
| Shrinks considerably | upper 95 % CI < 0 and R < 0.5 | the map explains an important part; a smaller effect remains |
| Does not help | upper 95 % CI < 0 and R ≥ 0.5 | model dependence is strengthened |
| Opposite | lower 95 % CI > 0 | E2V less harmful; reported as such |

The following are reported descriptively:
- the result on all 888 scans;
- the E2V/our lung-noise ratio, as the median and the p10–p90 range.

## R6: sensitivity to the Mayo region masks (fixed 28 Dec 2026, variants added 29 Dec 2026, before running)

The rule is stated in the docstring of `09_factorial_and_pida/r6_mask_sensitivity.py` and stored in the output
(`rule_date`, `rule`). The Table 4 conclusion counts as stable if every variant meets all three criteria:

- **C1:** median RNR error ≥ +10 % for M1 and for M2.
- **C2:** |median RNR error| ≤ 10 % for M3, M4 and M5.
- **C3:** min(M1, M2) − max(M3, M4) ≥ 10 percentage points.

All failing variants are reported.

## E-C1, E-C2, E-M1: clipping audit, common clipping convention, Mayo annotations (fixed 29 Dec 2026, before running)

These three audits were requested by the supervisor on 29 Dec 2026. Their scan selection, stop checks and rules are
stated in the docstrings of the scripts in `09_factorial_and_pida/` and were written before any of them was run.

- **E-C1** (`ec1_chain_mayo.py`, `ec1_chain_luna16.py`, shared code in `ec1_common.py`): descriptive, no detector. The
  regional noise of M1–M5 and PIDA is measured at five stages: generated noise (G), after the −1024 HU floor (F),
  int16 storage (Q), resampling (R) and detector input after the [−1024, 300] HU window (D). On LUNA16 the 182 scans
  are fixed in advance (strata of the article, order of crc32 of the UID).
- **Rule for raising E-C2 to P0**, evaluated by `ec1_chain_luna16.py --analysis` on the ≤150 HU scans at the detector
  input (D). E-C2 becomes P0 if any of the following holds:
  - **(a)** the median lung SD ratio M2 / M5 is below 1.15;
  - **(b)** the median RNR of M2 is within 10 % of the median RNR of M5;
  - **(c)** M4 is no longer closer to M5 than M2 in lung (median |lung SD error vs M5| of M4 ≥ that of M2).
- **E-C2** (`ec2_common_clipping.py`): the detector on M2, M4 and M5 stored without the early floor. The same noise
  fields are used and the amplitude is not refitted; the detector window still clips every model. The output is CPM
  per condition and the change of each contrast, with a patient bootstrap (2000 replicates, seed 4, as R4).
- **E-M1, stage A** (`em1_mayo_annotation_audit.py`): an audit of the Mayo chest lesion annotations. One slice
  convention is chosen for all lesions, by image contrast. Fixed for stage B:
  - the LUNA16-trained detector is applied unchanged, with all 10 fold models reported;
  - CPM/FROC is computed only if the audit shows the annotations can be treated as complete for false-positive
    counting.
