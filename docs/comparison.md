# Compare and evaluate saved measurements

Run these commands on a machine with access to the archives. They work with the endpoints, benchmark workers and scheduler offline. An output file must be new and outside managed storage. Treat comparison and evaluation files as private evidence. They can contain model outputs.

## Try it without any model

```sh
llm-analysis validate comparison examples/comparison.json
llm-analysis evaluate examples/comparison.json --policy examples/policies/quantization.yaml
```

The [small synthetic comparison](../examples/comparison.json) uses invented summary data. The [expected decision](../examples/evaluation.json) is a warning, exit code 1. Three of a hundred first choices changed. The warning limit was 2% and the failure limit was 5%. Retrieval improved from 94% to 95%.

## Use real archives

For [established benchmarks](benchmark-reports.md), use two benchmark archives. The same commands compare questions, official results and repeated reference observations. Keep both sides in the same subsystem.

Start with two [base runs](measurements.md). Collect separate reference repeats with `submit --apply --rerun` when you need to measure the baseline's own numerical variation. Use the same deployment, protocol and inputs. Keep the baseline frozen. Supply repeated `--calibration` options for additional repeats.

```sh
llm-analysis compare "$BASELINE" "$CANDIDATE" \
  --calibration "$BASELINE_REPEAT" --vary engine_version \
  --performance-reference "$ACCEPTED_SPEED_RUN" \
  --output analysis/pair.json

llm-analysis evaluate analysis/pair.json \
  --policy examples/policies/implementation.yaml \
  --output analysis/decision.json
```

Each input is a portable archive directory or a plan ID. Resolve IDs in the archive under the global `--root` or pass an archive parent using `--sources`. Repeat `--sources` for additional stores. A reused run may also need its original archive. Explicit directories are indexed by verified manifest ID, so a renamed copy supplied as another input can resolve the dependency. The reader verifies each available archive, receipt, source observation and frozen job. An absent dependency leaves a visible gap. A damaged archive stops the comparison. Two copies of the same observation cannot establish independent agreement.

`compare` prints the full JSON by default. With `--output` it prints the IDs and coverage, unless you also request `--json`. `evaluate` always prints the full JSON decision. It needs only the comparison file and policy. You can apply another policy to the same file. Each decision carries the resolved policy, IDs, checksum, individual verdicts and exclusions. `validate comparison` and `validate evaluation` verify the respective saved records. Checksums detect incidental changes. The author of the evidence is trusted.

A dimension such as `--vary quantization` or `--vary serving_settings.gpu_count` labels an intended change in the system declaration. Other changes remain visible as confounders, definition, capability or provenance differences. Review them before attributing a result to one change. The declaration never relaxes compatibility rules. Each measurement carries its ID and dated system description, independently of the endpoint’s hostname or port. `plan_finished_at` records plan completion. `observed_at` gives the most recent source attempt finish time. `observations` retains each original attempt, its worker clock, case times and source plan, including reuse.

## What counts as a match

The baseline supplies the required scope. Candidate-only cases appear among the exclusions. A missing required case prevents acceptance for its metric. Only the measured intersection contributes values. One observation can match once per comparison and repetition. Each point includes conditions, linked evidence, individual samples, matched and required counts and the aggregate used by policy. The summary distinguishes paired requests from actual coverage per metric.

| Evidence | Pairing and interpretation |
|---|---|
| Numerical | Match the token mapping, exact input, sampling controls, prefix, forced token, physical slot, decode step, cache and actual peer membership. Instrumented decode traces distinguish contiguous batches, gaps and changing membership. Keep the isolated stream as a separate control. |
| Fixed answers | Compare deterministic text, ordered tool names, serialized arguments and finish state. A separate task check handles number, JSON integer, requested tool arguments and image color. A change to whitespace in a serialized tool argument can preserve correctness and still fail exact agreement. An object returned instead of a string changes the format. Two objects can establish semantic agreement while the original argument serialization is unavailable. |
| Capacity and retrieval | Require matching context, prompt, output reservation and concurrency. Keep each stream and inserted record position separate. A confirmed operating point lost to an explicit capacity rejection counts as a loss. A timeout or unverified residency leaves a gap. A standalone lookup can establish retrieval accuracy while lacking proof of the full output reservation required for capacity. Rejected search bounds contribute diagnostics. |
| Timing | Use dedicated uninstrumented performance runs. Keep cold, warm, workload, length, layout and stream count separate. The optional performance reference supplies only these metrics. Missing server counters leave unrelated answer checks available. |

### Numerical comparison

For a prefill probe, matching messages and token counts alone do not establish an identical prefix. The comparator checks the declared template and version for chat requests, plus tokenizer and relay revisions. A chat comparison needs a shared `deployment.serving_settings.template` or `template_revision`, or matching `llm_analysis.prefix_sha256` evidence from both responses. This optional field is the SHA-256 digest of the actual formatted input token IDs encoded as a compact JSON array. Conflicting hashes and one-sided evidence exclude the pair. Fixed-answer checks can still compare the two outputs.

The client prefers explicit token IDs and checks the round trip of token text. In a multibyte vocabulary, different byte fragments can produce the same replacement character. Ambiguous fragments without an ID are excluded even when reading an older archive. The record preserves the old capacity decision and marks its reassessment inconclusive if the required repeat is no longer sufficient. A one-byte vocabulary can identify them directly.

The first choice is the top-ranked token. Compare the log probability assigned to the reference choice by each engine. Measure the margin between the first and second alternatives separately. For each shared prefix retain both depths, residual masses and token IDs exposed on only one side. Inputs and evidence pointers allow inspection of the original ranked alternatives.

`mean_estimated_kl` is a coarsened KL estimate in nats, reference to candidate. Use one bin per token present on both sides and one bin for all other probability mass. No missing token receives an invented log probability. Comparisons without shared tokens or with unavailable mass remain inconclusive for that metric. The approximation can hide differences within the pooled tail.

For each verified concurrent stream also measure the change from its isolated control. Compare this sensitivity against the reference's sensitivity, keeping the same anchor token for log-probability changes. Each layout, step and slot remains individually visible. The direct maximum and calibration use the same aggregation, maximum absolute change for `max_abs_*` and arithmetic mean for estimates and rates. A calibration limit uses the greatest observed difference from the frozen baseline across complete matching reference repeats. The limit is specific to the workload and metric. The baseline and each calibration repeat must agree on provider fingerprints observed for the same probe and across their entire attempts. This also covers a decoding trace with no fingerprint of its own. With no suitable repeat `reference_self_variation` stays unresolved.

### Timings

Per-stream latency, first-token delay and decode rate retain their clocks. Client streaming estimates and server decoder counters have different boundaries. Prefill uses server counters. Group throughput uses generated tokens over total client wall time. Report the per-GPU value only with a positive declared `serving_settings.gpu_count`. The client p95 uses the nearest rank across the stream latencies of a repeated operating point. Vision latency follows each image stream separately, including the image stream during mixed arrivals. Compare the actual prompt and cached lengths per stream. Differing output lengths exclude end-to-end latency and throughput. Single-stream prefill and first-token delay remain independent of the output length. Lookup latency covers the whole request group.

For concurrent performance cases the client records monotonic send and finish offsets. For older data the two shortest durations must sum to more than the total group time to prove at least one common instant. Client overlap alone gives no information about simultaneous GPU execution. Capacity and numerical tests use their own instrumented evidence.

For a [reviewed incremental build](measurements.md#reviewed-capacity-for-an-incremental-build), include the source archive alongside the candidate or use `--sources` with its parent. The comparison records whether that source could be verified. Only fresh observations enter the intersection. A server fingerprint change within an attempt excludes that attempt from qualification, including its timing and calibration samples. An explicit capacity rejection can invalidate a larger apparent success even when the rejection came from a numerical or performance probe.

## Script decisions

| Code | Decision |
|---:|---|
| 0 | All required rules passed or improved |
| 1 | At least one warning |
| 2 | At least one failure |
| 3 | Inconclusive, including an empty intersection |
| 4 | Descriptive comparison with compatible results |
| 64 | Invalid inputs or evaluation error |

Use the [policy definitions](../architecture/LLM-ANALYSIS.md#evaluation-policies) and [examples](../examples/policies) as starting points. Fix the limits before qualification. Rules use decimal comparisons. When the displayed mean cannot represent the exact average, `exact` preserves its numerator and denominator through policy evaluation. Equality is within the limit. Relative loss divides directional degradation by the absolute baseline. A zero denominator is inconclusive. Error, failure, missing evidence and warning have decreasing precedence. A successful `compare` only means the comparison was built. Use the exit code of `evaluate` for acceptance. Diagnostics go to standard error. `schema evaluation` covers both decisions and error objects. No command schedules GPQA or promotes an engine.
