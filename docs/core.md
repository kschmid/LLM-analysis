# Shared core 0.1.1

This guide covers the working interfaces. The [architecture](../architecture/LLM-ANALYSIS.md) also describes later work. The core runs on a local POSIX filesystem with advisory locking, hard links, atomic rename, directory synchronization and Unix sockets. No model server, database, container daemon or GPU is required for the [example](../README.md#run-the-offline-example).

## Configuration

`--root DIR` selects storage. It defaults to `LLM_ANALYSIS_ROOT` or `local`. `--config FILE` selects an installation, defaulting to `LLM_ANALYSIS_CONFIG` or `ROOT/installation.yaml`. Put these global options before the subcommand. Resolve all file references relative to the file containing the reference. The serving scheduler owns its installation settings and revalidates submissions. Restart it to load changed files.

1. [Installation](../examples/installation.yaml) connects endpoint declarations, definitions, a worker inventory and initialized task lists. For real integrations use `suites` with one `suite` document per definition. `fixtures` is reserved for offline examples.
2. [Workers](../examples/workers.yaml) select resource, environment, recovery and storage policies. The sample hosts and capacity readings are simulated. The [hosted endpoint](../examples/hosted.yaml) declares two operating points. No inference probe is made.
3. [Plans](../examples/plan.yaml) select whole benchmarks, tasks, repetitions and entry concurrency. [Measurements](../examples/measurements.yaml) use strict order. A single plan cannot mix the two modes.
4. Effective reasoning effort comes from the CLI, plan entry, endpoint, benchmark or installation in that priority order. Unsupported explicit effort is rejected. Other generation settings belong to the definition. `request_window` in [generation.py](../src/llm_analysis/generation.py) requires a fully formatted token count and the actual concurrency. Its allowance respects context, server ceiling and published limits. The runner must record each window and advance the charged task and episode counts. A zero allowance means the request cannot generate more tokens.

```sh
llm-analysis schema --help
llm-analysis schema plan
llm-analysis schema suite
llm-analysis schema result
llm-analysis validate plan examples/single-task.yaml
llm-analysis validate policy examples/policies/implementation.yaml
llm-analysis validate installation examples/installation.yaml
```

The JSON Schemas describe exported structures. Use `validate` for cross-field rules and `validate installation` to check linked files. Duplicate keys, unknown fields, YAML aliases and unsupported schema versions fail validation. A private profile may use `api_key` or `credential_env`. The executor receives a private copy. Scheduling identities, status and generated records omit credentials and endpoint addresses. A runner must exclude secrets from any native evidence it supplies.

## Endpoint sharing

For B, `llm_activity` is a classification supplied by a benchmark definition, initialized task or the [bundled list](../src/llm_analysis/benchmark_defaults.json). It is independent of CPU, memory, disk and maximum server concurrency. The scheduler uses no guessed percentage or live model probes.

| Activity | Timed | Untimed |
| --- | --- | --- |
| `high` | One job alone | One job alone |
| `unknown` or omitted | One job alone | Normal admission |
| `low` | Normal admission | Normal admission |

A task or request timeout implies timed execution. Set `timed: true` when the upstream harness owns a deadline, including an episode deadline. A tool budget alone imposes no deadline. Any high declaration takes priority. An explicit exclusive protocol always takes priority too. The built-in list matches exact IDs ignoring case, including LOCA, SWE-bench, SWE-rebench, Terminal-Bench and the aliases `loca`, `swer`, `tb21` and `tb41`. Declare activity explicitly for other identifiers.

```sh
llm-analysis --config examples/installation.yaml submit examples/timed-plan.yaml --endpoint demo-hosted --json
```

For the first four jobs, `requested_parallelism` is 6, effective `parallelism` is 1 and `isolation_reason` is `high_llm_activity`. A timed task without a classification reports `timed_unknown_activity`. The scheduler drains its other jobs on this endpoint before starting an isolated attempt. Repetitions, retries and different plan entries cannot share that slot. Separate endpoint IDs remain independent. Operators must keep unrelated clients off the benchmark endpoint if outside traffic could interfere.

The restriction changes how many independent jobs start. It preserves any concurrency required inside a single workload, published deadlines, scores, token policy and tool budgets. A different endpoint sharing requirement gives the observation a different reuse identity. No rule is applied to intentional A load probes.

## Operator controls

Use the [README instructions](../README.md#run-the-offline-example) to start the scheduler. The following commands show independent actions. Replace `PLAN_ID` and `JOB_ID` with IDs returned by submission or status.

```sh
llm-analysis submit examples/plan.yaml --endpoint demo-hosted --json
llm-analysis submit examples/plan.yaml --endpoint demo-hosted --apply --rerun --wait --json
llm-analysis status --json
llm-analysis status PLAN_ID --watch
llm-analysis status JOB_ID
llm-analysis pause PLAN_ID --wait
llm-analysis resume PLAN_ID
llm-analysis cancel JOB_ID --immediate
llm-analysis cancel PLAN_ID --wait
llm-analysis pause --all --wait
llm-analysis shutdown
```

Preview validates the plan without writing state. `--apply` persists work before dispatch. `--wait` on submission waits through a pause while the service remains reachable. Service interruption ends the client connection. Use the original plan ID to inspect recovery. A second plan on an occupied endpoint is rejected with the current plan ID. Different endpoints share worker reservations. An explicit pause keeps endpoint ownership. A running job finishes during a graceful pause or cancellation. `--immediate` requests interruption. Completed grades survive either action.

`pause --all` holds new submissions until explicit resume or service restart. `resume --all` explicitly resumes every paused plan. Ordinary shutdown drains current work and leaves pending work eligible on restart. Explicitly paused plans remain paused. Terminating a watcher or waiting client leaves the plan intact.

| Exit | Meaning for submission |
| --- | --- |
| 0 | Successful preview or accepted plan. With `--wait`, completed execution, including valid zero scores. |
| 1 | Preview blocked, or waited plan cancelled or incomplete. |
| 2 | Invalid input, integrity failure or other command error. |
| 3 | Conflict, occupied endpoint or unavailable scheduler. |

## Runner integration

`Scheduler` has one owner. Call its methods serially. `SchedulerService` hosts this same scheduler over a local socket with an async runner. The CLI's `serve` command uses `LocalService`, which accepts only the offline fixture harness. Framework and model adapters can embed `SchedulerService(engine, run)`. Supply a stable executor ID, genuine resource samples and a callable returning an `Outcome`. The core has no plugin loader.

```python
from pathlib import Path
from llm_analysis.config import Plan
from llm_analysis.execution import FixtureRunner, simulated_usage
from llm_analysis.files import load_config
from llm_analysis.installation import load_workspace
from llm_analysis.scheduler import Scheduler


async def run_example(root: Path) -> str:
    workspace = load_workspace(Path("examples/installation.yaml"))
    plan = load_config(Path("examples/measurements.yaml"), Plan)
    assert workspace.fixtures is not None
    run = FixtureRunner(workspace.fixtures)
    engine = Scheduler(workspace, root, simulated_usage, executor="local-fixture",
                       confirmed_stopped=lambda _: True, recover=run.recover)
    with engine.ownership():
        plan_id = engine.submit(plan, "demo-hosted")
        while work := engine.issue():
            outcome = await run(work)
            engine.finish(work.active, outcome)
        engine.archive.verify(plan_id)
        return plan_id
```

The snippet assumes an idle, dedicated example root. A real service must wait for resource changes when `issue()` returns `None` and work remains. For concurrent dispatch use the service loop. A runner must stop owned work and close native evidence before returning. It must handle cancellation and return a classified result when the protocol supplies a verdict. Unknown exceptions stop the service for reconciliation.

- `Work` contains the resolved job, protocol, worker, private endpoint profile, durable attempt ID and its native directory. The reservation includes the sizing basis and occupancy at admission. Use `local_usage(root)` for a single local worker or supply measured `Sample` values by worker. Image availability is reported by platform and immutable reference. `engine.datasets.put(source, reference)` verifies and stores a local dataset file once.
- `Outcome` carries a `Result` and optional per-phase resource observations. A valid grade needs a numeric score. Base measurements can use `grade_validity="not_applicable"` with nonempty `measurements`. Missing grades require a failure category. Only explicitly eligible ungraded technical interruptions can spend the automatic retry budget. Attempts retain the original repetition.
- The example runner exists entirely inside the scheduler process. This makes its unconditional stop confirmation safe. For independent workers, the default is to hold the reservation and block duplicate dispatch. Supply positive stop evidence or finish the original attempt using its ID. A `recover` callback can collect a saved outcome after confirmed termination. Never assume a lost connection proves termination.

## Archive and recovery

```sh
llm-analysis verify "$LLM_ANALYSIS_ROOT/archive/PLAN_ID"
llm-analysis status PLAN_ID --json
llm-analysis catalog
```

A storage root records its layout in `.llm-analysis-storage.json`. Keep it together with the scheduler state when restarting. The scheduler owns `state/scheduler.lock`, stores immutable plans, jobs and attempt receipts and publishes a checksummed `state/current.json` snapshot. A lost or corrupted snapshot blocks startup. A new claim is durable before dispatch. A receipt and its native evidence are durable before completion. Cleanup checks the published archive before removing staging data.

Each `archive/PLAN_ID` includes the resolved plan, system and environment records, final status, individual receipts, native evidence, result and resource CSVs and a SHA-256 manifest. `verify` works on a copied directory. For offline status and catalog reconstruction keep the original run ID as its directory name under `archive/`. Archive checksums detect changes relative to the manifest. They do not authenticate the publisher.

Reuse matches the declared deployment, protocol, inputs, settings and repetition. Missing deployment identity disables reuse. Hostnames, ports, addresses and credentials do not enter the key. A reused row points to the original run, job and attempt. Transfer the source run too when access to the underlying native evidence is needed. The global CSV includes the original attempts once. Rebuild it with `catalog` from verified run directories after transfer. Containers and dataset bytes are never embedded in the archive by the core.

## Development

```sh
uv sync --locked
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked mypy
uv run --locked pytest -q
```

The tests use temporary roots, local subprocesses and Unix sockets. They require no live credentials or endpoints. The suite covers conflicting submissions, reservations, immediate and graceful controls, process death, late reports, archive publication failures, damaged artifacts and offline reuse. Real harness integration, host provisioning, endpoint telemetry, scheduling across a network and comparative scoring remain separate work.
