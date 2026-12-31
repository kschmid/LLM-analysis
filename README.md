# LLM Analysis

LLM Analysis is designed to compare language model deployments across machines, engine versions, quantizations and hosted APIs. A saved measurement should let you reassess a result even after the original endpoint goes offline.

See the [simplification review and decision inventory](architecture/SIMPLIFICATION.md) for the single-host design and proposed reductions.

**Version 0.9.0** includes the shared scheduler, filesystem archives, [base measurements](docs/measurements.md) and [offline evaluation](docs/comparison.md). The offline example exercises the scheduler without an endpoint. The base client makes HTTP requests only for applied jobs. The [preparation guide](docs/initialization.md) covers native benchmark definitions, dataset snapshots and Docker image initialization. [Manage shared storage](docs/storage.md) to initialize a set of releases or inspect which plans and archives use an artifact. [Run prepared benchmarks](docs/execution.md) with an external Harbor or EvalScope installation on a compatible Linux host. The scheduler checks native grades against the requests and records [per-item results and attempt summaries](docs/storage.md#read-results-and-attempts), including [vision and SciCode-Verified grades](docs/execution.md#evalscope-grading) and [LOCA episodes](docs/execution.md#loca-episodes).

## Install

Use Python 3.11 or newer on Linux or macOS with a local filesystem. Choose the extras needed on the benchmark machine. Use pip in a virtual environment or let uv create one.

| Work on this machine | pip | uv |
| --- | --- | --- |
| Scheduler, offline analysis, HTTP client, EvalScope without a sandbox | `python -m pip install .` | `uv sync --locked --no-dev` |
| A with a local tokenizer JSON file | `python -m pip install '.[tokenizer]'` | `uv sync --locked --no-dev --extra tokenizer` |
| B with a sandboxed EvalScope task | `python -m pip install '.[evalscope]'` | `uv sync --locked --no-dev --extra evalscope` |
| B with Harbor | `python -m pip install '.[harbor]'` | `uv sync --locked --no-dev --extra harbor` |
| Both B adapters and a local tokenizer | `python -m pip install '.[bench,tokenizer]'` | `uv sync --locked --no-dev --extra bench --extra tokenizer` |

The `bench` extra includes both sets of framework helpers. Install [external applications](docs/initialization.md) in separate environments on the local Linux benchmark host. The extras never install those applications or a container runtime. A deployment needs only the capabilities used by its selected jobs. The source and dependency inventory in each attempt identifies the installation. For development, follow the [test instructions](docs/core.md#development).

## Run the offline example

In a shell with the environment activated (`source .venv/bin/activate` for uv), run these commands to validate and preview. Preview creates no scheduler state.

```sh
export LLM_ANALYSIS_CONFIG="$PWD/examples/installation.yaml"
export LLM_ANALYSIS_ROOT="$PWD/local/demo"
llm-analysis validate installation "$LLM_ANALYSIS_CONFIG"
llm-analysis submit examples/plan.yaml --endpoint demo-basic
llm-analysis serve
```

Leave the scheduler in the foreground. In a second shell at the repository root with the same environment activated, use the same storage root.

```sh
export LLM_ANALYSIS_ROOT="$PWD/local/demo"
llm-analysis submit examples/plan.yaml --endpoint demo-basic --apply --wait
llm-analysis submit examples/plan.yaml --endpoint demo-basic --apply --wait
llm-analysis shutdown
```

The first run on a new root completes 12 jobs in 16 attempts, including four simulated interruptions. The fixed-window `demo-basic` profile lets the second run reuse all 12 results. With the parallel `demo-hosted` profile the effective context depends on overlapping jobs. A retry that ran alone can change which observations match on resubmission. Add `--rerun` to request fresh work. The sample never contacts the placeholder URLs, reads API keys or starts containers. The [core guide](docs/core.md) covers schemas, Python integration, operator controls, recovery and offline verification.

## Preview a base measurement

```sh
llm-analysis validate installation examples/base-installation.yaml
llm-analysis --config examples/base-installation.yaml submit examples/base-plan.yaml --endpoint sample --json
```

The [base guide](docs/measurements.md) explains how to select a tokenizer, configure operating limits, distinguish standard API results from verified decode traces, and replay archived requests. See the [independent review log](docs/reviews.md) for the scope of the tests.

## Two ways to evaluate a deployment

| Question | Where to start |
| --- | --- |
| How much context can the system handle at a given concurrency? Did performance, probabilities or answers change? | [A · Base capabilities and characterization](architecture/LLM-ANALYSIS.md) |
| How does the model perform on established tasks under published conditions? | [B · Established benchmarking](architecture/B-ESTABLISHED-BENCHMARKING.md) |

Both subsystems share measurement records. The [offline comparator](docs/comparison.md) uses compatible points actually measured on both sides and reports exclusions.

## Local configuration

The machine or VM is the trust boundary. Keep private profiles in the Git-ignored `local/` directory. They may contain API keys directly or use environment variables. Copy a synthetic example there before adapting it. Git ignore rules cannot protect edits to tracked examples. See [installation and configuration](architecture/LLM-ANALYSIS.md#installation-and-configuration).

### LOCA-bench on long contexts

For long-context runs, we recommend the [LOCA-bench fork](https://github.com/kschmid/LOCA-bench)
in the runner image. Its [tested revision](https://github.com/kschmid/LOCA-bench/commit/f23e357f3e63b77ee18133498b6165379177bc7a)
keeps the 60-second default and honors `loca run --timeout 600` for both model
responses and context summaries. Set any relay timeout accordingly.

Our longer local profile allows 600 seconds per request and four hours per
episode, including setup. The 500-tool budget stays unchanged. Record the
client revision and both timeouts when comparing results across profiles.

## Example configurations

These synthetic YAML files illustrate the configuration format. The domains are placeholders and the benchmarks are fictional. No live service or local installation is required to read the examples.

- **A** · The [hosted endpoint profile](examples/hosted.yaml) declares 65,536 tokens for one request and 16,384 per request at six concurrent requests. A CPU-only client can probe these boundaries.
- **B** · Start with [one task](examples/single-task.yaml) or a [mixed plan](examples/plan.yaml) that repeats a whole benchmark twice and two selected tasks four times each. The scheduler uses a separate [worker inventory](examples/workers.yaml). The example host supports the [native verifier](examples/benchmark.yaml) and [text tasks](examples/text-benchmark.yaml).
- **One host** · Run the scheduler, tests, containers and storage on the benchmark machine. Submit one plan per inference endpoint. All plans share the same local resource limits.
- **Scheduler** · The [resource policy](examples/resources.yaml) sets headroom, a configurable multiplier for measured peaks and fallback estimates. The [reservation rules](architecture/B-ESTABLISHED-BENCHMARKING.md#4-resource-management) apply across plans sharing a worker. See [resource evidence](docs/resources.md) for admission, pressure and calibration.
- **Timed tasks** · The [timed plan](examples/timed-plan.yaml) requests six concurrent jobs. Each [inference-heavy agent](examples/timed-benchmark.yaml) gets the endpoint to itself, then ordinary text jobs can overlap. See [endpoint sharing](docs/core.md#endpoint-sharing).
- **Environments** · The [environment policy](examples/environments.yaml) keeps the infrastructure offline during execution. A local protocol with a separate offline verifier can use a [frozen wheel repository](docs/mirrors.md). The [synthetic resolution examples](examples/network-resolution.yaml) show how a public agent can have an offline verifier and how explicit permissions differ from defaults. See [environment and image management](architecture/B-ESTABLISHED-BENCHMARKING.md#5-environment-and-image-management).
- **Recovery** · The [scheduler policy](examples/recovery.yaml) preserves explicit pauses across restarts. See [execution and recovery](architecture/B-ESTABLISHED-BENCHMARKING.md#6-execution-and-recovery) for cancellation, crash recovery and planned reboots.
- **Storage** · The [storage policy](examples/storage.yaml) separates [single-scheduler state](architecture/B-ESTABLISHED-BENCHMARKING.md#64-single-scheduler-and-filesystem-persistence) from result archives. Datasets use shared storage and images stay in the container runtime. The [manifest excerpt](examples/artifact-references.json) uses placeholder digests. See [result storage and provenance](architecture/B-ESTABLISHED-BENCHMARKING.md#7-result-storage-and-provenance).
- **Failures** · The [endpoint incident](examples/endpoint-incident.json) shows a verified restart with the original attempt still ungraded. See [failure classification](architecture/B-ESTABLISHED-BENCHMARKING.md#8-failure-classification) for scoring and retry rules.
- **Monitoring** · The [status snapshot](examples/status.json) illustrates progress, available resources and optional endpoint metrics. See the [monitoring guide](docs/monitoring.md) for estimates, job history and the read-only JSON adapter.
- **Extensibility** · A [minimal endpoint](examples/minimal-endpoint.yaml) needs no monitoring adapter. The [extension guidelines](architecture/B-ESTABLISHED-BENCHMARKING.md#11-extensibility) explain when an integration needs code.

The examples assume both definitions are registered under their `benchmark` names and the endpoint profile under `demo-hosted`. Preview the [execution plan](architecture/B-ESTABLISHED-BENCHMARKING.md#3-execution-planning) first. Add `--apply` to submit and `--wait` to block until completion.

```sh
llm-analysis submit examples/plan.yaml --endpoint demo-hosted
llm-analysis submit examples/plan.yaml --endpoint demo-hosted --apply --wait
```

For a planned reboot, wait for the scheduler to preserve results and finish cleanup. After restart, check status and resume the selected plan explicitly.

```sh
# Before reboot
llm-analysis pause --all --wait

# After restart
llm-analysis status
llm-analysis resume PLAN_ID
```

## Reusing results

B trusts the declared endpoint profile without running A. Moving a service to a new hostname or port preserves [measurement identity](architecture/LLM-ANALYSIS.md#measurement-identity-and-reuse). The [example cases](examples/identity.yaml) show how an engine upgrade prevents reuse while both versions remain searchable together.

## Evaluating archived measurements

Open [interactive offline reports](docs/visualization.md) for a saved evaluation, comparison, benchmark report or query. Try `llm-analysis render examples/evaluation.json --comparison examples/comparison.json --output decision.html`.

Use [offline queries](docs/queries.md) to filter by model, group across engine versions and import historical CSVs. The selection identifies reused evidence and mixed conditions. It keeps official scores attached to complete individual runs.

Use [benchmark reports](docs/benchmark-reports.md) to inspect native scores, individual grades and coverage by repetition. The [analysis requirements](architecture/B-ESTABLISHED-BENCHMARKING.md#10-benchmark-specific-analysis) define scoring precedence. The [report settings](examples/benchmark-analysis.yaml) and [sample results](examples/benchmark-results.json) show how counted failures and excluded errors affect a fallback score.

Use [compare and evaluate](docs/comparison.md) to apply a [versioned policy](architecture/LLM-ANALYSIS.md#evaluation-policies) to a saved comparison of two base runs or two benchmark runs. The [sample policies](examples/policies) cover implementation updates, quantization, performance optimization, benchmark scores and comparisons with alternative models or hosted APIs.

Try the [synthetic comparison](examples/comparison.json) offline. Expect a warning with exit code 1.

```sh
llm-analysis evaluate examples/comparison.json --policy examples/policies/quantization.yaml
```

The [exit codes and JSON contract](architecture/LLM-ANALYSIS.md#machine-readable-evaluation-results) reserve exit code zero for acceptance. The [example result](examples/evaluation.json) shows a warning for changed token choices alongside improved retrieval accuracy.

See [Acknowledgements](ACKNOWLEDGMENTS.md) for source attribution and dependencies.
