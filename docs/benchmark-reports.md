# Report and compare established benchmarks

Read [completed or interrupted archives](execution.md#reading-the-evidence) without a running model, scheduler, Docker or provider installation. Use a plan ID under the global `--root`, or point directly at an archive directory. A reused observation still needs its original archive. Use `--sources` for additional archive parents.

## Read one run

```sh
llm-analysis report "$RUN" --settings examples/benchmark-analysis.yaml \
  --output analysis/report.json
llm-analysis validate benchmark-report analysis/report.json
```

An output file must be new and outside managed storage. With `--output` the command prints a summary using the [display settings](../examples/benchmark-analysis.yaml). Use `--json` to print the complete record as well. Without `--output` the command prints the complete record. Display options never remove evidence from the saved report. The report ID covers the input archive identity, method, settings and results.

Begin with `benchmarks.NAME.totals` and `repetitions`. The denominator counts graded items. Requested work also includes excluded errors, outstanding reviews, pending items and cancellations. For an older run lacking a native sample inventory, `unknown_units` lists the jobs whose size is unknown. The reported counts cover only known items in that case. `missing_tasks` also shows any restriction to part of the prepared release. A complete selection of a configured subset still has that subset's scope.

| Outcome | Treatment |
|---|---|
| Correct or incorrect | Keep the verified grade, including zero. |
| Counted failure | A verified zero due to a published limit counts as a loss. Check the actual request for an item in a batch. |
| Excluded error | No reliable verdict. A model outage never receives a benchmark grade. |
| Under review, pending or cancelled | Disclose the item and its state. Keep verified answers already obtained. |
| Partial credit or native grade | Preserve the numeric credit on its original scale. |

The `jobs` list links each requested task to its diagnostic attempts and items. An interruption can leave several verified answers in an incomplete batch. With no complete retry, keep the first verified grade per item. Conflicting partial grades require review. When only component scores disagree, retain the agreed primary grade. `metric_disagreements` lists the affected metrics. Their disputed values stay out of partial averages, with counts in `secondary.disputed_metrics`. A complete verified retry supplies the native batch result. Earlier grades remain under `other_grades` and disagreements are flagged. An interrupted attempt never supplies an extra repetition. The archive retains original requests, framework reports and predictions.

## Aggregation

- The provider's scorer takes precedence. An unavailable official aggregate stays unavailable. Individual verified grades can still support a question comparison. A selection missing required native tasks reports a separate `selected_only` value when possible.
- A single verified EvalScope report retains its reported score. Combine compatible native means from the underlying grades to preserve exact weights despite per-report rounding. SciCode-Verified counts whole problems and reports steps separately. LOCA retains episode grades and step counts. MeasureBench separates numeric and unit accuracy.
- Harbor uses the configured reward and declared aggregation. Mean, sum, minimum and maximum are supported for simple scalar rewards. A custom aggregate needs its provider's own result. State `harbor.reward_scale` in the [preparation recipe](../examples/harbor-recipe.yaml) when the scoring contract specifies `binary` or `fraction`. The default `native` retains numeric results without inferring a binary verdict.
- For an explicitly binary workload with no official aggregate the fallback divides successes by all counted outcomes, including counted failures. The [example](../examples/benchmark-results.json) pools 27 successes in 38 counted outcomes for 71.05%. The mean of its four repetition scores is 71.25%.

The descriptive statistics give each eligible independent repetition equal weight. The default two-sided 95% Student interval uses the sample standard deviation over repetitions. The interval stays on its original scale even when it extends beyond the feasible score range. A single repetition gives no estimate of dispersion. Review the warnings for changed coverage and selection bias. Different requested selections or incompatible task conditions prevent a common repetition estimate.

## Compare questions and reference variation

```sh
llm-analysis compare "$REFERENCE_1" "$CANDIDATE" \
  --calibration "$REFERENCE_2" --calibration "$REFERENCE_3" \
  --calibration "$REFERENCE_4" --vary engine_version \
  --settings examples/benchmark-analysis.yaml --output analysis/benchmarks.json

llm-analysis evaluate analysis/benchmarks.json \
  --policy examples/policies/benchmark.yaml --output analysis/decision.json
```

If the first archive already contains four repetitions, omit the extra calibration arguments. For a question with four reference verdicts and one new verdict there are six distinct reference pairs and four candidate comparisons. `summary.benchmarks` shows changes in score, changes in verdict category, gains, losses and ties. Scores can tie when an incorrect answer became a counted timeout. The question records retain the reference range, raw scores, repetition numbers and original attempts. Additional calibration archives characterize variation. The two policy inputs remain the selected baseline and candidate.

Match exact question fingerprints and metric identities under the same benchmark definition, application, locked inputs, time and tool budgets, sampling policy and context. Each run's effective generation controls come from the request journal. Changing the endpoint address does not change question identity. A changed deployment is reported separately. An unknown external dependency appears as a warning with the role and affected attempt. It prevents claiming exact environment replay. Extra candidate questions are listed separately. Missing repetitions of a required question prevent a passing comparison.

| Policy metric | Meaning |
|---|---|
| `benchmark_score` | Compare complete provider results or an eligible binary fallback. Require the same question set and proportional repetition weights. An additive score also requires the same denominator. Use the [example policy](../examples/policies/benchmark.yaml) only on a higher-is-better scale. |
| `benchmark_accuracy` | Binary accuracy on matching questions, averaging the selected repetitions per question and giving each question equal weight. It can be measured when verified answers survive a missing provider report. Require `benchmark_score` to require the complete aggregate. |
| `cost_per_solved` | Compare estimated costs on matched workloads with complete binary results, compatible prices and at least one success. |

The [shared decision contract](comparison.md#script-decisions) applies. Read the exclusions even after a pass. Whole-benchmark scores remain separate from matched questions. Base measurements and benchmark runs cannot be combined into one comparison.

## Resource use and price estimates

`operations` separates the observed attempts from the final attempts. Durations are summed execution intervals and may overlap. The original source attempt contributes the usage for a reused job. One request batch contributes its token counts once. Missing measurements stay unavailable. The attempt records show the per-call window, effective effort, timing and termination where available.

Use an optional price entry by measurement ID or model name. The ID takes precedence. Supply a currency, source label and rates per million tokens. Cached tokens receive the standard input rate unless a separate rate is supplied. Distinct cache pricing needs a measured cache count. The estimate uses the original final attempts, excluding retry overhead. It is an estimate of like-for-like work, separate from a provider invoice. Missing usage, mixed partial attempts, unresolved grades and an empty success count make a cost-per-solution estimate unavailable.

## Verifier packages

For a [frozen verifier snapshot](mirrors.md), `verifier_resolution` records the validated pip resolution for the attempt. A comparison reports `different_verifier_dependencies` in the benchmark warnings when the snapshot, pip version or package identity differs. Incompatible conditions stay outside the matched set. `unknown_runtime_dependencies` identifies unobserved roles independently. The report checksum locates the original observation. A change in that checksum alone need not change package identity.

## Earlier grades

`verify` checks the integrity of what was originally saved. `report` also checks whether the evidence still supports the grade. A response ending in an abort or an unexplained truncation can disqualify an older completion. Other independently verified answers in the same batch stay available. The original framework score remains visible as `native_score` when recorded. It enters the official total only if the final attempt supplied a verified complete grade. Filling a gap with an earlier partial answer cannot restore that official total.

Only a declared binary scale supports accuracy and cost per solved item. A fractional workload keeps its own score even when a particular selection happened to return only zeros and ones.
