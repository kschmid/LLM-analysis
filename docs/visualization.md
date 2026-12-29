# Interactive offline reports

Generate an HTML view from a saved [comparison or policy evaluation](comparison.md), [benchmark report](benchmark-reports.md) or [query](queries.md). This is a separate read-only analysis step. It creates one new file, without running a job, contacting a service or modifying the input record.

```sh
llm-analysis render examples/evaluation.json \
  --comparison examples/comparison.json --output decision.html
llm-analysis render examples/comparison.json --output comparison.html
```

Open the resulting file directly in a browser. The example policy reports a warning. A 3% mismatch rate exceeded its 2% warning threshold and remained within its 5% failure threshold. Retrieval improved from 94% to 95%, a loss of −1 percentage point.

## What to inspect

| Saved input | Useful views |
| --- | --- |
| `evaluate` | Stored decision, policy, exit code, thresholds, missing evidence, matched counts and calibration references. An optional matching `--comparison` adds workload and sample details, changed settings, run identities and pricing sources when recorded. |
| `compare` | Paired measurements, direct differences, exclusions, reference systems and declared changes. Benchmark question pairs show gains, losses and variation across reference runs separately from full scores. |
| `report` | Totals by benchmark, grade categories, coverage, repetition statistics, resource use, recovered grades, exclusions and request limits. |
| `query` | Different or missing conditions across groups, distinct observations, historical rows, throughput, individual measurements and complete scored sections retained by the query. |

After the [offline scheduler example](../README.md#run-the-offline-example), use the same `LLM_ANALYSIS_ROOT` for a browser view of the archived evidence. Substitute an actual run ID for `$PLAN_ID`.

```sh
llm-analysis report "$PLAN_ID" --output benchmark.json
llm-analysis render benchmark.json --output benchmark.html
llm-analysis query --group-by engine_version --group-by benchmark --output selection.json
llm-analysis render selection.json --output selection.html
```

For A, use `query` to view one run on its own. An applied base plan with the optional performance category supplies throughput measurements. Import predecessor CSVs first, then use `query` to retain the historical labels.

## Reading the display

- Each section has its own search field, selector and reset button. Filters affect visible rows only. Summary counts, charts and policy results retain their saved scope. Select a row or press Enter on it for details. Print uses the visible rows. Filtering and printing controls require scripting. The recorded information remains readable without scripts.
- A partially measured row reports how many readings are missing or incompatible. An item can supply a pair while lacking the complete set of repeats needed for question-level accuracy. Expand **Samples** for the prefix hash, token IDs observed on just one side, residual mass and calibration evidence. A descriptive policy displays paired readings without an acceptance threshold.
- Jobs without an attempt show planned settings separately. Cost figures estimate the price of the original final attempts from the supplied pricing assumptions. Review those sources and the currency before comparing them.
- Percentage points describe absolute changes in fractions. A negative signed loss means improvement. An unavailable value is distinct from zero. The rows display rounded values. Expand them for recorded values and exact ratios when supplied.
- In paired comparisons, each pair of bars shares a zero and its own scale. In a throughput selection, bars share the same scale across all displayed workloads before filtering. The recorded timing conditions still determine whether rates are comparable.
- Numbered evidence links jump to the source reference list in the same file. They never open arbitrary filesystem paths. Keep the corresponding archives for inspection. A copied HTML file includes the rendered data, including collapsed details and fields hidden by filters. Treat it as private.

`render` accepts verified JSON records, checks their internal checksums and rejects a mismatched companion comparison. It does not regrade or recompute a policy decision. The measurement record remains authoritative. Its checksum detects accidental changes and presumes a trusted author. The output must be a new `.html` file outside managed state, archives and caches. Case and Unicode normalization variants of reserved paths are also protected. Use `--json` for machine-readable diagnostics on stderr. A successful command prints the source record ID, report type, path and byte length as JSON. Its exit code indicates rendering success, independently of any policy verdict.

The HTML includes all styles and scripts. No server, third-party viewer, external library or internet connection is required. The optional [browser check](../tests/browser_report_check.py) uses a separate test environment with Playwright and a local Chromium executable.

```sh
python tests/browser_report_check.py --chromium "$CHROMIUM" decision.html comparison.html
```
