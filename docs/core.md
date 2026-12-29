# Shared core

This guide covers the working interfaces. The [architecture](../architecture/LLM-ANALYSIS.md) defines the requirements. Choose an [installation](../README.md#install) for each worker. The core runs on a local POSIX filesystem with advisory locking, hard links, atomic rename, directory synchronization and Unix sockets. No model server, database, container daemon or GPU is required for the [example](../README.md#run-the-offline-example).

## Configuration

`--root DIR` selects storage. It defaults to `LLM_ANALYSIS_ROOT` or `local`. `--config FILE` selects an installation, defaulting to `LLM_ANALYSIS_CONFIG` or `ROOT/installation.yaml`. Put these global options before the subcommand. Resolve all file references relative to the file containing the reference. The serving scheduler owns its installation settings and revalidates submissions. Restart it to load changed files.

1. [Installation](../examples/installation.yaml) connects endpoint declarations, definitions, a worker inventory and initialized task lists. Use [`prepared`](execution.md) for a verified external application and a pinned dataset. The `suites` field accepts one `suite` document per definition for a custom executor. Reserve `fixtures` for offline examples.
2. The [host inventory](../examples/workers.yaml) provides one local resource budget and the environment, recovery and storage policies. The offline fixture simulates this host. The [hosted endpoint](../examples/hosted.yaml) declares two operating points. No inference probe is made.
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

A task or request timeout implies timed execution. The scheduler reads native application clocks, including generation, review and episode deadlines. Set `timed: true` for a deadline the installed harness does not expose. See [request deadlines](execution.md#request-deadlines) for the distinction between local, framework and published clocks. A tool budget alone imposes no deadline. Any high declaration takes priority. An explicit exclusive protocol always takes priority too. The built-in list matches exact IDs ignoring case, including LOCA, SWE-bench, SWE-rebench, Terminal-Bench and the aliases `loca`, `swer`, `tb21` and `tb41`. Declare activity explicitly for other identifiers.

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

Preview validates the plan without writing state. `--apply` persists work before dispatch. `--wait` on submission waits through a pause while the service remains reachable. Service interruption ends the client connection. Use the original plan ID to inspect recovery. A second plan on an occupied endpoint is rejected with the current plan ID. Different endpoints share worker reservations. An explicit pause keeps endpoint ownership. A running job finishes during a graceful pause or cancellation. `--immediate` requests interruption. Completed grades survive either action. The service records an immediate request and signals local work before acknowledging it. Release the reservation only after local execution has stopped and evidence has been collected. Use `--wait` to wait for the control to finish.

`pause --all` holds new submissions until explicit resume or service restart. `resume --all` explicitly resumes every paused plan. Ordinary shutdown drains current work and leaves pending work eligible on restart. Explicitly paused plans remain paused. Terminating a watcher or waiting client leaves the plan intact.

| Exit | Meaning for submission |
| --- | --- |
| 0 | Successful preview or accepted plan. With `--wait`, completed execution, including valid zero scores. |
| 1 | Preview blocked, or waited plan cancelled or incomplete. |
| 2 | Invalid input, integrity failure or other command error. |
| 3 | Conflict, occupied endpoint or unavailable scheduler. |

## Runner integration

`Scheduler` has one owner. Call its methods serially. `SchedulerService` hosts this same scheduler over a local socket with an async runner. The CLI’s `serve` command chooses the offline fixture service or the configured [measurement](measurements.md) and [benchmark](execution.md) runners. Framework and model adapters can embed `SchedulerService(engine, run)`. Supply a stable executor ID, genuine resource samples and a callable returning an `Outcome`. The core has no plugin loader.

During `serve`, use `await service.command(Request(...))` in the process, or use the socket client. Both paths serialize changes through one writer. Avoid calling the underlying synchronous engine or inspecting mutable engine fields during service. A [resource sampler](resources.md) runs on the writer thread. Its first CPU measurement spans 100 ms. Closely spaced starts can share that measurement for up to 250 ms. Keep runner progress on the event loop. Verification and publication can delay another status or control request while a transaction commits. They leave the event loop free to service inference timers, responses and monitoring.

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

Reuse matches the declared deployment, protocol, inputs, settings and repetition. Missing deployment identity disables reuse. Hostnames, ports, addresses and credentials do not enter the key. A reused row points to the original run, job and attempt. Transfer the source run too when access to the underlying native evidence is needed. The [global CSV](storage.md#read-results-and-attempts) includes one row per item and original attempt. Rebuild it with `catalog` from verified run directories after transfer. Containers and dataset bytes are never embedded in the archive by the core.

Startup verifies all archived evidence and builds an in-memory lookup for the current executor. A preview or submission rechecks the full contents of potential reuse sources. Publishing a new run rechecks its evidence and the evidence it references. For unrelated runs the catalog writer checks the saved result table against its verified digest. The lookup is discarded on exit. Explicit `catalog` and `verify` still check full evidence. Use these commands for a fresh integrity audit. Move or import complete archive directories only while the scheduler is stopped.

If a bound archive disappears, restore the original mount before starting the scheduler again. A grade committed to the state volume remains available for recovery, even when the archive was previously empty. A failed state write blocks subsequent status and control requests until reconciliation. Do not initialize a replacement volume over the old files.

## Combined deployments

A single installation can specify both `measurements` and `prepared`. Use separate plans for A and B. Give each endpoint a distinct ID. Plans on different endpoints can share worker resources and run concurrently. Submitting a second plan to an occupied endpoint returns a conflict. The installed base runner is loaded when a measurement profile is configured. A B-only worker needs neither a tokenizer file nor a prior capacity check. The fixture runner is reserved for standalone offline examples.

For a combined Linux deployment, start with the [prepared example](execution.md#connect-a-deployment). Add a private measurement profile and an additional endpoint declaration. The following illustrates a local installation. Supply the actual endpoint details and use the same storage root as initialization.

```yaml
inventory: workers.yaml
endpoints: [profile.yaml, base-endpoint.yaml]
measurements: base-profile.yaml
prepared:
  - {lock: choice.json, venv: evalscope}
```

A local tokenizer requires the declared file, matching checksum and a loadable vocabulary. Missing dependencies block only jobs that need them. Restore the original bytes to clear a mismatch.

## Development

```sh
uv sync --locked --extra tokenizer
uv run --locked --extra tokenizer ruff check src tests
uv run --locked --extra tokenizer ruff format --check src tests
uv run --locked --extra tokenizer mypy
uv run --locked --extra tokenizer pytest -q
```

The tests use temporary roots, local subprocesses and Unix sockets. On a slow emulator, `LLM_ANALYSIS_TEST_STARTUP_GRACE=30` adds 30 seconds to the service tests' process startup and CLI waits. It has no effect on scheduler, task or model request deadlines. They require no live credentials or endpoints. The suite covers conflicting submissions, reservations, immediate and graceful controls, process death, late reports, archive publication failures, damaged artifacts and offline reuse. The [implementation reviews](reviews.md) summarize additional isolated Linux harness and resource tests.

## Operating notes from the first review

- A B job receives a window that remains safe for a feasible group of concurrent jobs. `Work.request_window(formatted_tokens, consumed)` accounts for the complete rendered request, any published budgets and the real endpoint ceiling. Serialized work, unsupported tasks and previously completed jobs do not consume slots. A reduced context has a distinct observation key. The attempt receipt records the selected context and worker.
- A mixed plan continues independent work when a job cannot fit on the local host. Inspect `items[].blocker` and incomplete coverage. A temporary resource shortage keeps eligible tasks pending. Admission checks image OS and CPU architecture alongside native worker requirements.
- An impaired measurement invalidates the affected calibration. A defined maximum remains binding. An unbounded component reports `review_required/pressure-ID/component/metric`. Inspect the incident and enter a reviewed amount in the private resource policy, for example `reviewed_estimates: {pressure-ID: {memory_mib: 2048}}`. Restart the scheduler to load the configuration. Repeated impairment creates a fresh review ID.
- An observed outage is diagnostic only. The recovery policy specifies whether a successful later attempt on that endpoint or an independently confirmed restart resolves it. To record the latter, use `llm-analysis verified-restart --endpoint demo-hosted --evidence ticket-42` with the ID of an actual confirmation. This command never restarts a service. Transfer `archive/diagnostics/` alongside the individual archives for resolutions observed after publication. A lone archive reports incidents as of publication.
- A receipt contains a SHA-256 digest covering all other fields. A pending receipt without the digest cannot establish a grade after a crash. Previously committed receipts remain readable with their enclosing checksum. Unexpected temporary receipt contents are preserved in `state/quarantine/`. Archive verification checks each receipt against the committed attempt, its native evidence and its CSV grade.
- Reuse also requires the same declared executor. Give changed adapter behavior a new executor or harness version. Use `endpoint.api_key` or `endpoint.credential_env` for credentials. Use the typed serving settings for deployment details or `serving_config_sha256` for a digest of additional nonsecret measurement settings. Keep addresses in the endpoint configuration.

## Single-host installations from 0.9.0

One benchmark host runs all tasks locally. Configure exactly one entry in the existing `workers` list. Keep the existing host ID when upgrading. An installation can still use any number of inference endpoint profiles, with one active plan per endpoint.

For an earlier distributed experiment, finish or cancel outstanding work with the original release before switching. Remove the `remotes` setting and keep just the local host profile. Old distributed receipts contain fields this release rejects. Use their original release for offline inspection. There is no automatic conversion or deletion of original evidence.
