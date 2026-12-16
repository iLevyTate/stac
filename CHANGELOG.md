# Changelog

All notable changes to STAC are recorded here. Versioning is milestone-based and tracked with
git tags; the corresponding Zenodo deposit shares the same version.

## [Unreleased]

Found by running `notebooks/stac_v2_colab.ipynb` top to bottom on CPU (2026-09-07), which the
corrigendum offers the chapter's editor as a verification path.

### Fixed

- `docs/corrigendum-2026-07.md` understated the defect it documents. Its *What is and isn't
  invalidated* section said the GPT-2 backbone, the projection layers, the HEMM and the `lm_head`
  "still trained" and that V1's loss figures were "a real measurement of that pipeline". They were
  not. `DLPFCLayer` returns only spike tensors, with no residual path, so a uniformly zero spike
  train left the head reading one constant vector: two deliberately unlike inputs give bit-identical
  logits, one token is predicted for a whole sequence, and the backbone's gradient is exactly zero
  even though it sits in the optimizer. As released, STAC V1 was a constant predictor. The section
  is rewritten and the new `scripts/verify_v1_downstream.py` reproduces every figure in it.

- `tests/test_multi_turn_coherence` asserted an absolute bar (80% of turns recalled) that
  measured the base model, not the conversion: unconverted DistilGPT-2 recalls 3 of 10 turns
  under the same procedure, so the notebook's §3 cell, which runs the suite against the real
  model, showed one failure for a claim 4.0.0 had already withdrawn. The test now scores the
  converted model against the unconverted one on the same prompts and requires parity within
  one turn (ANN 30.0% vs SNN 30.0% on DistilGPT-2). CI, which runs the suite on the offline
  fixture, still skips it there, as before.
- `smollm2_converter` logged a warning on every Llama-family conversion that RoPE was not
  applied and fidelity would suffer. That described the pre-4.0.0 bug; `SpikeAttention` has
  applied RoPE since the fix (`tests/test_rope_fidelity.py`), and the notebook's §7 cell prints
  a 1.4e-05 logit difference on SmolLM2-135M directly beneath the warning. It is now an info
  line saying what actually happens.

### Changed

- Documentation now points to IGI Global's published correction notice for the chapter
  [Aligned Minds, Efficient Machines](https://www.igi-global.com/chapter/aligned-minds-efficient-machines/395140), dated December 3, 2026: `README.md`,
  `stac_v1/README.md`, `CITATION.cff` (chapter URL, pages 113–154), `docs/findings-summary.md`
  and `docs/corrigendum-runbook.md`. No code change.

- Springer corrigendum (runbook step 14). On October 19 the published chapter still showed the
  old references and no Correction notice. On October 27 the revision corrected reference 4’s
  publication details and the SCANAQ wording in Section 2.2. Reference 9 still ended in “(2021).”
  The October 31 proof removed that year. Ben requested the missing fourth author for reference 4
  and an opening note covering all three changes. Approval was conditional. The final PDF and
  publicly linked erratum still need verification.

- Corrigendum record, publisher outcomes through 2026-10-08. IGI's Editorial Management Team
  accepted the appeal on 2026-10-01 and confirmed on 2026-10-06 that both chapters will be revised
  under their existing DOIs with a correction notice on the website and in the chapters, about
  eight weeks out. Springer's production vendor refused on 2026-09-28; the request went through the
  SEET 2025 volume editor on 2026-10-01 and Springer is to send an updated PDF for proofread the
  week of 2026-10-12. Runbook steps 13 and 14, the technical account's submission section, and the
  two draft files carry the detail; the send date of both letters is corrected to 2026-09-26.
- Colab notebook: §3 explains what the coherence parity check measures, and §9 says the rebuild
  must match the `--timesteps` and `--components` used in §8 (the CPU probe settings the §8
  comment suggests otherwise load with missing keys and generate a repeated token).
- transformers is no longer capped below 4.48. `SpikeAttention`, `LoihiCausalContextMixer` and
  `TemporalSpikeProcessor` detect the attention protocol of the installed transformers
  (`_attention_uses_legacy_protocol`): from 4.48 (Llama) and 4.53 (GPT-2) a decoder block unpacks
  exactly `(output, weights)` and passes the KV cache as a `Cache` object updated in place, where
  older releases unpacked three values (Llama) or indexed `(output, present)` tuples (GPT-2). The
  processor keeps its legacy `(k, v)` tuples internally and converts at the model boundary, so
  trimming and per-conversation batching are unchanged. `requirements.txt` now asks for
  transformers 5.10+, the first release with no published advisory (the 4.47 pin carried 27,
  among them deserialization and remote-code-execution fixes), with peft 0.21+ (older peft imports
  the removed `HybridCache`), accelerate 1.x, bitsandbytes 0.45+ and an explicit `requests`
  (spikingjelly imports it undeclared and transformers 5 stopped pulling it in). transformers 5
  needs Python 3.10, so CI no longer runs 3.9.

### Added

- `docs/reference-audit-2026-09-17.md`: every DOI and arXiv identifier in the reference lists of
  the three published chapters and the exegesis resolved, and every claimed title searched. Sixteen
  defective entries across the three chapters, nine of them with no such work in existence; seven in
  the chapter the correction request already covers, eight in the *Beyond Intelligence* chapter, one
  in the Springer chapter. The corrigendum had only ever checked the Zenodo entries.
- `scripts/verify_v1_downstream.py`: second reproduction, tracing the dead spiking layer's effect
  on everything behind it. Imports the neuron from `verify_v1_corrigendum.py` so the two cannot
  drift apart.
- `docs/corrigendum-marked-copy-2026-09-14.md`: the proofing desk replied on 2026-09-14 asking for
  the corrections as comments inside the digital copy and supplied the published chapter PDF. This
  file records the 25 comments returned (the last, added 2026-09-16, replaces the Appendix A
  Section A items with instrument 2.0.0 wording after the source scales' reuse terms were verified), in four groups, and the three things reading
  the typeset text changed: the Ostrau et al. (2022) item is withdrawn (production added the entry), three of the
  five Part I quotations were reworded in copy-editing, and two locations need correction that no
  manuscript-based draft covered. A second sweep of the whole chapter for claim language, rather
  than for the passages the letter already knew about, added six more V1 mechanism locations and a
  class the corrigendum had never raised: four sentences calling the SCANAQ, or the mapping built
  on it, *validated*. The source scales are validated instruments; the ad-hoc composite is not,
  and `PROVENANCE.md` says so. Appendix B Sections D and F were read item by item and are correct
  as printed.
- `docs/corrigendum-sent-2026-09-13.md`: the combined corrigendum as it went to the
  publisher on 2026-09-13, with the recipients, the attachment, and the presentational differences
  from the working letter recorded. The proofing desk returned only an automatic reply, which warns
  that mail to that inbox without a matching note in IGI's proofing system may not reach the
  typesetter; `docs/corrigendum-runbook.md` step 8 carries the escalation routes.
- `docs/exegesis-corrections.md`: the PhD exegesis restates the STAC V1 feasibility claim,
  reproduces the chapter's Appendix B, and cites SCAN 1.0.0-alpha under the stac 2.0.0.3 DOI.
  The file lists each passage with proposed wording for an addendum through the university.
  The runbook and verification log record the 2026-09-09 check of the Springer SEET chapter
  (no correction needed) alongside it.

## [4.0.0] — 2026-08-04

A correctness-and-honesty release. An audit established that STAC's spiking pathway had never
actually functioned as published; this version fixes the underlying bugs, makes conversion
faithful, and replaces overstated claims with measured results. The headline outcome: **STAC's
conversion is now trustworthy, and the record now matches what the code does.**

### Fixed — the spiking pathway now functions

- **STAC V1 dead spiking pathway.** The AdEx neurons emitted zero spikes for every input
  (membrane pinned ~14.7 mV below threshold; required drive 75 vs. observed 2.4), and the
  Gaussian surrogate gradient underflowed float32 to exactly zero, so no gradient reached the
  spiking layer and the L1 sparsity term was identically zero. Fixed by a `CurrentDrive` layer
  and sizing the surrogate to the membrane scale. Reproduction: `scripts/verify_v1_corrigendum.py`.
- **STAC V2 rotary position embeddings dropped.** `SpikeAttention` never applied RoPE; converting
  a Llama-family model (every SmolLM2 variant) discarded all positional information — 19–28× worse
  perplexity with spiking off. Now applied. Conversion-only perplexity on SmolLM2-135M/360M went
  from 19–28× worse to **1.00×** (`tests/test_rope_fidelity.py`).
- **STAC V2 attention spike encoding.** Replaced the fixed-threshold hard-reset LIF (a 1-bit
  quantiser: corr 0.805 with magnitude) with a calibrated signed soft-reset IF (0.989) — 5.7× less
  damaging.
- **RMSNorm handling.** The normalization pass matched only `nn.LayerNorm`, silently skipping
  Llama-family RMSNorm; added `SpikeRMSNorm`.
- Numerous earlier audit fixes (state-dict corruption, NaN on padded batches, scale-blind
  quantization, cache handling, silent CLI failures) — see PR #11.

### Added — measurement, tooling, and tests

- `spike_metrics.py` — spike-count telemetry and an operation-level energy projection (45nm
  Horowitz figures), the analysis the README previously referenced but did not contain.
- `scripts/energy_analysis.py` — the coverage/energy crossover analysis.
- `scripts/coverage_quality_sweep.py`, `scripts/logit_calibration_probe.py` — the conversion-
  quality studies.
- `scripts/finetune_spiking.py` — spike-aware fine-tuning harness (the recovery path).
- `spike_coverage.py` — calibrated signed soft-reset IF encoding for extending spike coverage.
- `scripts/make_test_models.py` — offline tiny GPT-2/Llama/GQA fixtures, so the suite runs with
  no network.
- New tests: `test_energy_analysis.py`, `test_spike_coverage.py`, `test_liveness.py`,
  `test_rope_fidelity.py`, `test_v1_baseline.py`, `test_device_safety.py`.

### Findings documented (see `docs/`)

- **Energy is coverage-bound, not sparsity-bound** (`energy-crossover.md`): `E_SNN/E_ANN =
  T·(ρ·f·r + 1 − f)`, validated to 0.1%. The current design (~5% coverage) projects **7.6× worse**
  than the dense ANN.
- **Post-hoc conversion of a frozen model collapses it** (`coverage-quality.md`): near-constant
  output; every frozen-weight remedy (coverage, calibration, leak, timesteps) fails; damage
  localized to the first two blocks and precision-independent.
- **Training recovers quality** (proof of concept): 10.5× perplexity recovery in 300 CPU steps.
- **A methodological warning**: standard metrics (spike sparsity, cosine-to-teacher) report their
  best value on a dead network; evaluation needs spike counts and prediction diversity.
- `findings-summary.md` ties the whole study together.

### Changed — claims brought in line with measurements

- README, `stac_v1/README.md`, `docs/snn_conversion_fixes.md`, `docs/conversion_workflow.md`, and
  `docs/api_reference.md` corrected: removed "successful spiking training", "retaining multi-turn
  conversational ability", "energy efficiency", and "mathematically equivalent" framings where
  they overstated the measured position.
- Added `CITATION.cff` and `.zenodo.json` (structured citation and deposition metadata; neither
  existed before).
- `CITATION.cff` and the README badge now carry the Zenodo *concept* DOI (`10.5281/zenodo.14545340`),
  which resolves to the latest version. They previously labelled `10.5281/zenodo.18023657` as the
  concept DOI; it is the 3.0.0-beta *version* DOI and is now listed as such under `identifiers:`.
- The Release workflow also runs on a pushed version tag, not only from the Actions tab.

### Correction to the published record

- `docs/corrigendum-2026-07.md` and `docs/paper-corrigendum-submission.md` document a correction
  to the accompanying book chapter: the V1 spiking-mechanism claims describe intended rather than
  observed behaviour, and the software citation pointed at a version (`2.0.0.3`) that contained no
  V1 implementation — now resolved by this `4.0.0` release.
- `docs/corrigendum-combined.md` merges that correction with the Appendix B scoring correction
  maintained in `iLevyTate/SCAN-Resources` into the single letter to send, since both target the
  same chapter DOI.
- Zenodo deposit of this release: version DOI `10.5281/zenodo.22554655` (published 2026-09-06),
  the DOI the corrected Tate (2025a) reference cites.

### Not included

- Physical neuromorphic-hardware measurements (energy figures remain operation-count projections).
- A conclusive spike-aware fine-tuning run at scale (T=8, longer context) — requires GPU hardware.

## [3.0.0-beta] — 2025-12-22

Repository reorganization; consolidated the V1 notebook into the `stac_v1/` package. (The spiking
pathway was still inert at this tag — see 4.0.0.)
