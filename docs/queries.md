# Find and group archived results

The `query` command works offline. It verifies the original archives and resolves their reuse references. It reads no endpoint registry and makes no inference requests. Run it after the [synthetic example](../README.md) to see how repeated submissions share evidence.

```sh
llm-analysis query --where model=example-text --where engine=example-engine \
  --group-by model --group-by engine --output selection.json
llm-analysis validate query selection.json
```

With no input, `query` scans the archive directory of `--root`. Supply run IDs, archive directories, saved historical imports, or any combination. Each `--store` adds a directory of `plan-*` archives. Each `--sources` adds a directory for resolving prior evidence, without adding it to the selection. Explicitly selected archive directories are indexed by verified manifest ID, even after a transfer or rename. Keep the original plan directory names for discovery in a store. Repeating the same archive or importing the same file twice yields one input per ID. An unreadable archive or conflicting ID fails the query, even if a filter would hide it.

```sh
llm-analysis query --store results/archive --store older/archive \
  --where engine_version=1.3 --where engine_version=1.4 --group-by engine_version \
  --output versions.json
llm-analysis query --where family=performance --where warmup=false \
  --group-by context --group-by parallelism --group-by cache
```

## Filters

- Text values use literal, case-sensitive equality, so versions `1.30` and `1.3` remain distinct. Repeat a field to accept any of its listed values. Different fields must all match. Use lowercase `true` and `false` for booleans. Numeric fields compare by value, so `score=0` also matches `0.0`. Quoting the entire expression protects spaces from the shell.
- `--missing engine_version` selects rows with no recorded value. A missing value forms a separate null group. Explicit zero and false remain present. A field cannot be required and missing in the same query.
- Each `--group-by` adds a key. Omitting it produces one overall group. Fields used only as filters remain in the rows. Unknown column names are errors. No matches give an empty selection and a null `overall`.
- Inspect `columns` in the saved document for available names. Common fields include `model`, `model_revision`, `engine`, `engine_version`, `quantization`, `hardware`, `harness`, `harness_version`, `benchmark`, `revision`, `task`, `repetition`, `item`, `effort`, `context`, `unit`, `status` and `reused`. Nested fields include `system.deployment.serving_settings.gpu_count`, `generation.temperature`, `profile.retrieval.records` and `scope.layout.0`. Array indexes start at zero. Inside a field name, `~0` represents a tilde and `~1` a dot.
- `--output` writes a new checksummed JSON file and prints a short summary. Use `--json` to print the full document as well. Without `--output` the full document goes to standard output. The `catalog` command separately rebuilds the [item CSV](storage.md#read-results-and-attempts) with each attempt visible.

## Interpreting a selection

One A row describes a recorded case, which can include several concurrent streams. Warmups and recovered transient attempts remain visible as skipped rows. The raw verdict, uncertainty, retrieval and capacity fields stay separate. A confirmed retrieval can leave capacity unverified. For a case with no fixed context the `context` alias is null. A B row describes one requested scoring item in a repetition. Its selected attempt, native score or exclusion, actual context and available effective settings link back to the original evidence. The requested job parallelism in B is a ceiling. It does not certify concurrent execution. A job without a recoverable case journal or item inventory contributes an unresolved row.

For B, `timed` and `task_timed` reflect the scheduler’s effective classification of that job, including provider deadlines and explicit request or task timeouts. `suite_timed` is the benchmark declaration alone. `llm_activity`, `exclusive` and `isolation_reason` explain the scheduling decision.

`generation.*` and `effort` describe the job declaration. `output_budget` identifies fixed probes, forced continuations and B’s context-based policy separately. `wire.0.*` describes the first attributable archived request. `seed`, `temperature`, `effective_effort` and `effective_output_limit` summarize a control only if it is present and equal across all linked requests. A forced continuation has a fixed length without a generation cap or sampling seed. For interrupted batches, unlinked questions never inherit another question’s controls. Server fingerprints appear as a digest, and `decode_source` distinguishes a server rate from a client estimate.

`rows` counts selections. `distinct_observations` counts usable base cases and graded items once per original attempt and case or item. Reused references retain their source ID, observed time and evidence path. Missing sources stay visible as gaps. One observation can occur in several groups, so use `overall` for a deduplicated total. Historical rows and ungraded attempts never add to that total.

`mixed` shows distinct values of identity and workload fields, with up to ten examples per field. `unavailable` counts missing values. Grouping by model and engine can therefore show several engine versions and changed sampling conditions together. Neither the query nor grouping changes scheduler reuse or comparison eligibility.

`complete_sections` carries the original [benchmark report](benchmark-reports.md) totals only for complete scored sections retained in full by the selection. Each score is tied to one run and report ID. The query never recalculates scores on filtered rows or combines scores across runs. Supply the same `--settings` as `report` to include configured prices. Use [compare and evaluate](comparison.md) for a compatibility decision.

## Import predecessor CSVs

Keep the original file. These exports are partial views and can omit ungraded jobs entirely. The reader recognizes the three [documented predecessor formats](../ACKNOWLEDGMENTS.md#earlier-implementation). Here is a small synthetic example.

```sh
printf '%s\n' 'benchmark,repeat,item,score,correct,model,engine,max_tokens' \
  'demo,1,question-1,0,0,sample,demo-engine,1024' > history.csv
llm-analysis import-legacy history.csv --format benchy-tasks --output history.json
llm-analysis verify-legacy history.json history.csv
llm-analysis query history.json --missing engine_version --group-by benchmark
```

| Format | Required header fields | Unit |
| --- | --- | --- |
| `benchy-steps` | `run_id,stage,step,status` | A step |
| `benchy-requests` | `run_id,stage,step,request` | A request |
| `benchy-tasks` | `benchmark,repeat,item,score` | B exported item |

Use a regular UTF-8 CSV, optionally with a byte order mark. Records are numbered from one after the header, skipping blank lines and counting quoted multiline fields as part of one record. Numbering preserves duplicate rows. The import identifies the source by its full SHA-256 and length. `verify-legacy` reimports it and checks the complete interpretation. `validate legacy` checks the saved import alone. A checksum detects changes to the saved content and provides no independent authentication of its author.

Only recognized fields are projected. Machine, endpoint, request errors, answer text and other free text stay in the original file. The projection lists omitted known columns, counts unknown columns and identifies redacted fields. Inspect labels before sharing any report. Blank and unrecorded fields stay unavailable, including any separate engine version the format cannot establish. Engine labels are never split into a name and a guessed version.

Old step and request IDs include an endpoint label, so both files use a stable `legacy_run_sha256` for correlation. The old request seed describes prompt construction. A task collection date gives no precise execution time. Historical scores, correctness flags, sampling values and `legacy_max_tokens` preserve the original metadata without asserting that the endpoint enforced it. In particular, a fractional grade can coexist with a zero correctness flag. No import is eligible for scheduler reuse, official scoring, policy evaluation or paired comparison. Raw files stay outside the active archive and scheduler.
