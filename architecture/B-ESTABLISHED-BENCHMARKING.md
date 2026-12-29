# B · Established benchmarking

Part of [LLM Analysis](LLM-ANALYSIS.md). See the [acknowledgements](../ACKNOWLEDGMENTS.md) for upstream projects.

## 1. Benchmark integration

**Run the upstream benchmark application as a separate process.** Install each application and its dependencies in an isolated environment. Use documented commands, configuration and result formats. Keep the application responsible for task execution and native scoring. Avoid importing private classes, replacing methods at runtime or editing installed files.

| Component | Responsibility |
|---|---|
| Shared scheduler | Bind each accepted plan to one endpoint. Reserve worker resources and endpoint capacity before launch. Keep a multi-turn trial on one endpoint. |
| B adapter | Translate a resolved plan into native configuration, validate effective settings and item selection, invoke the application and import its evidence. |
| Upstream application | Run its agent, sandbox and verifier under the selected benchmark conditions. |
| Host infrastructure | Enforce resource policy, verify image identities and track container ownership through cleanup. |
| Evidence store | Preserve configuration, versions, raw results, logs, verdicts and failures. Support offline comparison independently of the installed application. |

Use the smallest independently schedulable unit that the application supports without changing the protocol. For example, [Harbor](https://docs.harborframework.com/jobs/configs) can run named tasks. [EvalScope](https://evalscope.readthedocs.io/en/latest/get_started/parameters.html) can run native datasets and subsets. A subset may contain multiple seeds. If an exact selection cannot be expressed, report the limitation before execution. Never silently substitute the first N items or change the denominator.

### Compatibility and reproducibility

Record exact application, adapter, environment, dataset, image and scorer identities for each run. Keep version locks for replay. Accept a new installation based on supported features and compatibility tests. Honor any exact version mandated by the benchmark itself.

Before admitting an upgrade, validate a representative job's resolved options, selected IDs, effective limits, endpoint routing and result import. Test a valid zero, a missing verdict and an interrupted attempt. Preserve the last working environment and keep active draws on their original deployment. Passing compatibility checks alone does not establish score comparability across changed protocols.

### Worker compatibility

Resolve constraints from the upstream protocol, harness, task images and verifier for each schedulable unit. Check each constraint where execution occurs. A native x86-64 verifier can run on a compatible worker while the coordinator runs on ARM64. Treat CPU architecture, vendor and instruction set extensions as separate requirements. Enforce an Intel-only restriction only when explicitly required.

Intersect the scheduler's configured workers with verified capabilities before reserving resources. Record the selected worker and evidence for the match. If no worker qualifies, report the unmet requirements and leave the unit unscored. Continue independent work. Never silently enable emulation or relax the protocol.

Test the [example plan](../examples/plan.yaml) with both workers, then with only worker-a. For the native verifier expect worker-b in the first case and an explicit architecture mismatch in the second. The text tasks remain compatible with either worker. Removing the architecture constraint in a synthetic control should make both workers eligible.

### Enforcing a no-swap policy for benchmark containers

The following example applies to Linux with systemd and Docker. Other backends may enforce the same policy through their own verified mechanisms.

Use a dedicated systemd slice for benchmark containers on a cgroup v2 host. Configure [Docker's default cgroup parent](https://docs.docker.com/reference/cli/dockerd/#default-cgroup-parent) on the benchmark daemon. This applies to every container using that default. Keep unrelated workloads on a separate daemon or scope the policy explicitly.

Example unit `benchmarks.slice` and Docker daemon configuration fragment:

```ini
[Slice]
MemoryAccounting=yes
MemorySwapMax=0
```

```json
{"cgroup-parent": "benchmarks.slice"}
```

Keep VM swap available to other processes and preserve each task's RAM limits. Setting a limit on `docker.service` alone misses sibling container scopes. An explicit container parent can override the Docker default.

Verify every agent, sidecar and verifier against its actual cgroup hierarchy. Record membership, RAM limits, the enforcing ancestor's [swap limit](https://docs.kernel.org/admin-guide/cgroup-v2.html) and observed swap usage. The child may show a positive local limit with zero allowed by the parent. Reject an unverified setup. On other hosts require equivalent verified enforcement.

Demonstrate zero swap under controlled pressure, including separate verifiers and an override rejection case. Check restart persistence and that unrelated host processes retain their swap policy.

### Exceptions and migration

- **Harbor** — use upstream tool-install defaults. Address setup contention through host preparation and admission control. Only retry documented, eligible pre-agent infrastructure failures within a bounded policy. Preserve failed attempts and published clocks.
- **LOCA** — retain the 500-tool budget, including within batches. The inspected [upstream wrapper](https://github.com/hkust-nlp/LOCA-bench/blob/8b6fac49d9edd92922593e703b74ea255357c3ec/gem/tools/tool_env_wrapper.py#L402-L423) checks the budget before a batch. Isolate any necessary workaround in the LOCA integration, identify it in the measurement and prefer a verified upstream fix. Test exact exhaustion, overflow, final answers and completion claims. Keep the one-hour episode and 60-second request protocol separate from extended runs.
- **Cutover** — rehearse against isolated workloads. Verify locked images, resource reservations, ownership, evidence collection, recovery and cleanup before withdrawing existing hooks. Preserve graded items and retain ungraded attempts without assigning a zero. Keep any remaining exceptions explicit, attributed and independently testable.

## 2. Benchmark definitions

**Reference the upstream definition and execution protocol.** Maintain only the provider, benchmark or dataset identifier, revision, protocol reference and any necessary additions or deliberate overrides. Reuse upstream task lists, prompts, resource limits and scoring rules wherever provided.

- **Harbor** — use the dataset's published configuration through `--official-config` when available. Inspect the resolved job with `--print-config` and retain task-specific settings.
- **EvalScope** — reference the registered benchmark and its native defaults. Supply only necessary dataset and generation arguments through the public configuration interface.

Distinguish published requirements, framework defaults and local choices. A framework default alone does not establish a published condition. If a published requirement is missing or differs from a default, supply the published value and cite its source. If a required setting remains unresolved, report it before launch. Never silently substitute defaults for an unavailable official configuration.

Record a reason for each intentional deviation. A change to published conditions creates a separately identified protocol variant. For example, keep LOCA's published 500-tool budget distinct from the original client's 60-second timeout and EvalScope's one-hour episode default.

**Freeze the effective configuration with each measurement.** Automatically capture resolved settings, their sources, exact provider and dataset revisions, native configuration and any overrides. Exclude credentials. On replay, detect changed defaults before execution. Use the saved configuration to assess comparability offline.

The execution plan references this definition and selects work for a run. Keep endpoint assignments, scheduling and repetition selection separate from the reusable definition. Preserve any repetition or sampling rules mandated by the protocol.

### Generation limits and reasoning effort

For established benchmarks impose token limits only when the published protocol specifies them. Preserve the source, revision, unit and scope of each limit, including whether it applies per request, task or episode. Track remaining cumulative budgets across calls. Preserve published time, task and tool budgets independently.

At each turn, account for the complete formatted request, including templates, tool definitions and history. Allow generation up to the remaining supported context at the selected concurrency, subject to a genuine endpoint output ceiling and any applicable published budget. Never derive a fixed output allowance from reasoning effort, historical metadata, library defaults or example scripts. Use the declared server and relay behavior for omitted output limits. Check the harness configuration against that declaration without probing the endpoint. Record the per-request window and policy, and preserve unknown values for historical runs. Flag missing required settings or incompatible configurations before scoring.

Send reasoning effort explicitly wherever supported. Record the requested and effective effort, formatted input length, supported context, endpoint ceiling, applicable published limits, actual request parameters and termination reason. Distinguish endpoint exhaustion from a published limit. Compare historical runs with different limits as separate protocols. Deliberately sized performance probes belong to A.

Test the [uncapped benchmark example](../examples/text-benchmark.yaml) at two prompt lengths and effort settings. Changing effort alone must never introduce a token cap. Also test a cumulative published budget spanning multiple calls.

## 3. Execution planning

### 3.1 Plan contents

B trusts the endpoint profile supplied by the user for submission, execution and recovery. Check that the declaration supplies the settings needed by the selected protocol. Never require prior characterization or automatic endpoint capability checks. Worker resource checks and sandbox validation still apply.

A B plan is an ordered list of benchmarks. The [minimal example](../examples/single-task.yaml) selects one task. The [mixed example](../examples/plan.yaml) combines whole benchmarks and selected tasks. Supply the endpoint at submission. Keep worker inventories, credentials and resource policies outside the plan.

| Field | Meaning |
|---|---|
| `name` | Registered benchmark definition. |
| `tasks` | Optional explicit task IDs. Omit for the whole benchmark. Reject unknown or unsupported selections. |
| `repetitions` | Independent repetitions of the selection. Default to one unless the protocol specifies otherwise. Preserve mandatory counts, seeds and sampling rules. |
| `parallelism` | Optional upper bound on concurrent tasks for this entry across all its repetitions. The scheduler may run fewer. |

Resolve each entry into jobs at the smallest unit supported by the upstream application. Give each job a stable identity within its plan and record the deployment, resolved protocol, selection, repetition and seed where applicable. Keep attempts distinct from repetitions. Retrying a job never adds a repetition.

### 3.2 Submission and control

```sh
llm-analysis submit examples/plan.yaml --endpoint demo-hosted
llm-analysis submit examples/plan.yaml --endpoint demo-hosted --apply
llm-analysis status
llm-analysis status PLAN_ID
llm-analysis cancel JOB_ID
llm-analysis cancel PLAN_ID
```

- **Default preview** validates the selection, protocol, prerequisites and declared profile. Show planned jobs, reusable results, resource needs and blockers without reserving resources or launching work.
- **`--apply`** revalidates and atomically accepts at most one active plan per endpoint. Persist the plan before dispatch. Reject a competing submission immediately with a nonzero exit status and the active plan ID. Never queue another plan for that endpoint. Submit separate plans for distinct endpoints, including identical replicas.
- **`--rerun`** requests fresh attempts for all selected work. It also affects preview. Otherwise reuse only completed valid results with matching [measurement identity](LLM-ANALYSIS.md#measurement-identity-and-reuse), counting each independent repetition once. Run missing or invalid work. Preserve prior evidence, including valid zero scores.
- **`--wait`** with `--apply` blocks until the submitted plan reaches a terminal state. Return zero for completed execution, including valid negative benchmark outcomes. Return nonzero on rejection, cancellation or incomplete execution. Without `--wait`, return the plan ID on acceptance.
- **Status and cancellation** use the same client. Show plan and job IDs, progress and blocking reasons. Job cancellation applies only to the selected job. Plan cancellation stops dispatch and cancels pending jobs. Running jobs finish by default. See [execution and recovery](#6-execution-and-recovery) for immediate cancellation and pause. Preserve completed results and partial evidence. Never retry cancelled jobs automatically.

Chain plans on one endpoint in a script. Here the second submission starts only after the first completes successfully.

```sh
llm-analysis submit examples/single-task.yaml --endpoint demo-hosted --apply --wait &&
  llm-analysis submit examples/plan.yaml --endpoint demo-hosted --apply --rerun --wait
```

### 3.3 Dispatch and resource management

**A uses strict order.** Finish each measurement before starting the next. Preserve concurrency required within a measurement. For protocols requiring exclusive endpoint access, such as isolated load or reproducibility tests, drain competing requests and reserve the endpoint throughout the measurement. Report a blocker if exclusivity cannot be assured.

**B prefers list order.** At each dispatch opportunity, choose the earliest eligible work that fits. Later entries and independent repetitions may use spare capacity when earlier jobs are blocked or at their parallelism limit. Reconsider earlier jobs when resources become available. Respect protocol ordering and exclusivity throughout.

For example, if worker-b is busy, worker-a can start text tasks in the mixed plan. When worker-b becomes available, give the native verifier priority. At most two text tasks may run concurrently across all four repetitions.

**Protect benchmarks from endpoint contention.** A model can miss a request or episode deadline because other jobs are consuming inference capacity. Apply an independent limit of **one job per endpoint** for high LLM activity and for timed work with unknown activity. Timed work declared low and untimed work of unknown activity follow normal admission. Recognize upstream task and request deadlines even when the harness owns their numeric values. A tool budget alone does not imply timing.

Use the [activity declarations](../src/llm_analysis/benchmark_defaults.json) for LOCA, SWE-bench, SWE-rebench and Terminal-Bench. These are local scheduling decisions, independent of published conditions. Support explicit `llm_activity` in benchmark definitions and initialized tasks. A high declaration takes precedence. Keep the requested plan ceiling, effective ceiling and reason visible. Use the effective exclusivity requirement in reuse decisions.

Drain existing work before starting an isolated job. Hold the endpoint through that attempt and cleanup. The rule applies across tasks, entries, repetitions, workers and retries, even with ample host resources. Independent endpoints can run concurrently. Preserve any mandatory streams inside a task and all published deadlines and budgets. See the [timed plan](../examples/timed-plan.yaml) and [operating guide](../docs/core.md#endpoint-sharing).

The scheduler coordinates CPU, RAM, disk, file access and other shared reservations across endpoints. Check endpoint concurrency and context limits as well as worker compatibility. Recompute available capacity as jobs start and finish. Keep each multi-turn job on its assigned endpoint.

### 3.4 Recovery and boundaries

Before dispatch on startup, reconcile persisted jobs, reservations, live processes and owned containers. Verify and preserve evidence before cleanup. Reattach to surviving work where supported. Resume from a verified checkpoint when the protocol permits, otherwise start a fresh attempt for eligible interrupted work. Prevent duplicate execution and retain endpoint ownership through recovery and cleanup.

Bound automatic retries to eligible infrastructure failures and endpoint interruptions under [section 8](#8-failure-classification). Respect published limits and preserve valid benchmark failures. Record why each retry occurred. Keep native scoring with the runner. Analysis and visualization consume saved results independently of submission, scheduling and completion. Define their interfaces later from concrete use cases.

## 4. Resource management

### 4.1 Requirements and reservations

Read task requirements from the resolved protocol, harness, sandbox and service definitions. Record the source of each value and distinguish mandatory minimums, enforced limits, provider defaults and local estimates. Preserve published conditions and runtime limits. Reservations determine how much work the scheduler admits.

Account for fixed runner costs once per running instance and incremental costs for every concurrent job. Include preprocessing, grading, agent and verifier environments, sidecars and infrastructure helpers. Sum components that can overlap. For mutually exclusive phases reserve the larger total for each resource, including any services that persist across phases. Include setup and teardown overlap where applicable.

Use vCPUs, MiB of RAM and MiB of disk. Fractional CPU reservations allow multiple waiting API requests to share a processor. Thread counts alone do not measure CPU demand. Track exclusive devices, files and endpoint access separately.

### 4.2 Sizing a reservation

Apply the following rules independently to each component and resource. Let `L` be the applicable explicit maximum (the tightest binding limit), `P` a reliable measured peak and `f` the configurable `measurement_factor`, defaulting to **1.3**.

| Evidence | Reservation |
|---|---|
| Limit with no calibrated target yet | Full limit `L` |
| Limit and reliable peak | `min(L, f × P)` |
| Reliable peak only | `f × P` |
| Neither | Configured fallback for the component, or block admission if missing |

Round up to the scheduler's accounting precision. Always honor mandatory minimums and guaranteed capacity. Reject conflicting requirements. Where a protocol requires dedicated capacity, reserve it in full. Reducing a reservation below a limit permits overcommitment and cannot guarantee peak capacity for simultaneous bursts.

For example, a sandbox with a 4 vCPU limit and a reliable 2 vCPU peak reserves 2.6 vCPUs at the default factor. A 3.5 vCPU peak raises the reservation to 4. The sandbox retains its 4 vCPU limit in both cases.

### 4.3 Headroom and admission

The [worker inventory](../examples/workers.yaml) references a separate [scheduler policy](../examples/resources.yaml). Assume one local filesystem on the benchmark host for now. Configure CPU and RAM headroom per host and disk headroom as a percentage of that filesystem’s total capacity. Defer separate accounting for multiple filesystems. Apply each reserve once across all plans sharing that resource. Validate nonnegative headroom below capacity and a finite multiplier of at least 1.

Before dispatch, atomically check existing reservations plus new demand against usable capacity after headroom. Postpone the job if projected free CPU, RAM or disk would fall below its configured reserve. Recheck before every start, including retries. A per-task cap never waives the admission check. Temporary writes while collecting and archiving results may use disk headroom. Defer new starts until the admission check passes again. Also check live availability, external load and pressure. Avoid counting the same consumption twice. Deduct existing image and evidence storage from disk availability and reserve incremental writes and temporary build space. Hold starts when required telemetry is stale or pressure threatens headroom. Report permanent capacity mismatches separately from temporary contention.

For example, worker-b has 12 vCPUs. After 1.5 vCPUs of headroom and 0.5 for one runner, 10 remain. Three jobs needing 2.6 vCPUs each fit the CPU budget. Adding a 0.75 vCPU sidecar to each raises demand to 10.05, so only two fit. RAM, disk, endpoint capacity and plan parallelism can further reduce admission.

### 4.4 Measurement and recovery

Collect per-phase CPU usage over recorded sampling intervals, CPU throttling, peak resident memory and total memory charged to the sandbox, swap, OOM events, peak disk occupancy and I/O pressure. Include child processes and auxiliary services. Retain the effective limits, reservations, observed peaks and reason for each sizing decision.

Pool observations for the same task and revision across all inference endpoints. Endpoint, model and engine changes alone do not reset task resource calibration. Track each component, phase and resource separately. Use the highest valid peak once at least three executions have completed with reliable measurements by default. Configure this threshold with `minimum_completed_runs`. Completion here means a valid execution, including a valid zero score. Until then reserve the explicit maximum if present, otherwise the conservative fallback. Reset affected calibration when the task revision or a resource-relevant execution setting changes. Measure short CPU bursts and concurrent demand across components. A whole-run average or a single idle sample cannot justify a reduction. Treat sparse or incomplete evidence as uncalibrated.

After OOM, swap use or resource throttling, flag the affected resource, reset its calibration and suspend reductions until revalidated. Reserve the full limit where known. Otherwise require a reviewed conservative estimate. Never increase a published limit automatically. Reconcile reservations on restart and release them only when their resources are free.

Test cold starts, capped estimates, unbounded sidecars, a larger verifier, simultaneous submissions on a shared worker, exhausted headroom and recovery after a pressure event.

## 5. Environment and image management

### 5.1 Initialization and updates

Initialize selected benchmark revisions before execution. Resolve upstream definitions and prepare the complete task set for each target platform. Include registry metadata, datasets and media, grading data, harnesses, agent tools, interpreters, sandbox images, verifiers and supplementary services. Preload or disable optional network lookups such as model metadata updates.

Use the runtime's native image store and layer reuse. Build or fetch each required artifact once per distinct identity and platform. Save a versioned manifest of exact revisions, checksums, resolved image digests, local build identities, base images, build inputs and package locks. Check artifact availability before replay according to [section 7](#7-result-storage-and-provenance). A digest identifies an artifact but cannot restore a deleted copy.

Repeated initialization verifies existing content and fills gaps. An explicit update creates a new manifest. Preserve previous manifests and keep active runs bound to their original manifest. Preview missing dependencies and disk requirements before applying changes.

### 5.2 Network access by role

The infrastructure must support offline execution after initialization. Allow configured inference endpoints and necessary internal coordination. Resolve the benchmark's network permissions separately for each task role, including agent, verifier and helper services. Keep required communication between task services available. Validate the [environment policy](../examples/environments.yaml) against the resolved protocol before admission.

| Mode | Permitted access during execution |
|---|---|
| `offline` | Use local artifacts. Block external dependency lookups, downloads and implicit refreshes. |
| `dependency_mirror` | Allow the designated internal, immutable repository snapshot. Disable upstream fallback and record the snapshot identity. |
| `benchmark_required` | Preserve the role's upstream network policy, including any public access, restrictions or allowlists. This mode grants no additional permissions. |

Keep infrastructure traffic separate from traffic initiated by a task. A network-enabled agent cannot authorize the scheduler to pull images. Apply a mirror only where the protocol permits it. Restricting a public agent to a frozen package set may change the problem it can solve. Report any such intentional change as a separate protocol variant. Block incompatible configurations before launch.

#### Published network conditions

Resolve [Harbor network policies](https://docs.harborframework.com/tasks/network-policies) for each phase. Record the effective permission and its source, including the framework version when a default applies. Keep benchmark intent, explicit task settings and inherited defaults distinguishable. Public access permits downloads without requiring any particular download.

| Reviewed release | Agent access | Verifier access |
|---|---|---|
| Terminal-Bench 4.1.0 CPU-only | All 63 tasks inherit public access under Harbor 0.31.0. In 39 task histories the authors documented removing redundant `allow_internet=true` declarations. | `batched-eval-parity` and `lake-temp-glm` explicitly disable internet in the verifier environment. The other 61 inherit public access. |
| SWE-rebench November 2026, Harbor release `2026-11` | All 100 tasks explicitly set `environment.network_mode = "public"`. | The verifier inherits the public environment policy in these tasks. |

[Terminal-Bench 3.0](https://www.tbench.ai/news/terminal-bench-3-0) explicitly describes the open-internet design. The 4.1 findings above come from the CPU-only task definitions and their history. The [4.1 release notes](https://www.tbench.ai/news/terminal-bench-4-1) document verifier changes. The [SWE-rebench author's evaluation description](https://www.linkedin.com/pulse/swe-rebench-leaderboard-major-multilingual-update-ibragim-badertdinov-knc2e) explains why agents may fetch documentation and dependencies.

Use `benchmark_required` for both roles in these releases. Preserve each verifier exception even when the agent has public access. Keep the infrastructure offline and prefer offline execution for other benchmarks where their protocols permit it. An offline-only agent run for either reviewed release is a separate protocol variant. Recheck permissions on every task or framework upgrade. Never hard-code these counts as scheduling rules.

The [synthetic resolution examples](../examples/network-resolution.yaml) illustrate the evidence expected after validation. If the worker cannot enforce the resolved permissions, block the affected job and report the mismatch.

### 5.3 Execution and evidence

Verify the manifest and local image identities on the assigned worker before starting a trial. Disable automatic pulls, builds and updates. Block missing or changed infrastructure dependencies and identify the initialization step needed. Start fresh isolated environments from verified images. Never pass a previous trial's writable layer or mutable package cache to another trial.

A fixed benchmark revision and image can still produce different environments if an agent installs packages or a verifier resolves unpinned dependencies. Record the baseline manifest, effective network policies and mirror identities. Where observable, record the initiating role, requested package, resolved version, source and artifact hash, including transitive dependencies. Exclude credentials. Mark unobserved resolution as unknown.

Distinguish agent choices from harness or verifier changes. Preserve agent actions as trial evidence. Flag changed or unknown grading dependencies in comparisons and explain any exclusions. Do not claim exact environment replay when external content cannot be reconstructed.

### 5.4 Cleanup and acceptance

After scoring and evidence verification, remove owned trial containers, writable layers, temporary networks and disposable volumes. Preserve results and shared images. Reconcile interrupted cleanup on startup. Image removal is a separate explicit operation that checks active use and identifies affected replay manifests before deletion.

Test with infrastructure egress blocked and empty transient caches. Exercise setup, inference, verification and evidence export. Check a missing image, a changed tag, an unavailable mirror package and an agent allowed public access. Verify that infrastructure never fetches a replacement, that one trial's installation cannot affect the next, and that replay detects a changed verifier dependency.

## 6. Execution and recovery

### 6.1 Durable state and operator controls

Persist the requested action before acknowledging it. Track plan, job, repetition and attempt IDs, endpoint identity, worker ownership, reservations, timestamps, retry counts and evidence locations. Store operator intent separately from observed execution state. A crash while a plan is draining must preserve the pause or cancellation request.

| Command | Running jobs | Pending jobs | Later action |
|---|---|---|---|
| `pause PLAN_ID` | Finish and save grades | Retain | Explicit resume |
| `pause PLAN_ID --immediate` | Stop and preserve partial evidence | Retain | Explicit resume, including interrupted jobs |
| `cancel PLAN_ID` | Finish and save grades | Cancel | Terminal |
| `cancel PLAN_ID --immediate` | Stop and preserve partial evidence | Cancel | Terminal |

Pause and cancellation are graceful by default. Stop new dispatch and retries for the affected work as soon as the request is accepted. Apply the same cancellation modes to `cancel JOB_ID` without disturbing sibling jobs. A cancelled job stays cancelled when its plan resumes. Preserve every completed grade, including zero. An interrupted attempt without a verdict remains ungraded.

A paused plan retains its endpoint assignment under the one-plan rule. Release worker resources once attempts and cleanup finish. On `resume PLAN_ID`, compare the declared measurement identity with the saved one and recheck the protocol, environment manifest and resource availability before dispatching remaining work. Report mismatches and block affected jobs. Repeated control requests must never duplicate work.

### 6.2 Planned reboot and shutdown

```sh
llm-analysis pause --all --wait
```

Stop admission and dispatch across the scheduler before taking the set of plans to pause. Keep admission closed through the drain. Return success only when running jobs have finished, evidence is durable, cleanup is complete and no affected work remains active. Report blockers and return nonzero if safe completion cannot be confirmed. A waiting client disconnect must never discard the requested action.

After restart, use `llm-analysis status` and `llm-analysis resume PLAN_ID` for each plan to continue. An explicit pause survives any number of restarts. A graceful scheduler shutdown without an explicit pause drains running jobs and preserves active intent for automatic continuation. An interrupted drain follows the recovery rules below. A pause is nonterminal for `submit --wait`.

### 6.3 Startup reconciliation and retries

Before accepting new work, reconcile the durable state with live workers, owned containers and stored evidence. Run cleanup even after a hard reset. Preserve completed results before deleting disposable resources. Reattach to surviving attempts where supported. If ownership or liveness is uncertain, block duplicate dispatch until resolved.

- **Explicitly paused or pausing** — complete any outstanding drain or immediate stop, then stay paused. Never start a replacement attempt until explicitly resumed.
- **Active when interrupted** — automatically resume outstanding jobs after reconciliation and validation. Preserve the original ordering and concurrency rules.
- **Cancelling, cancelled or completed** — finish outstanding cancellation and cleanup, then keep the terminal outcome. Never resubmit cancelled or completed work automatically.

Resume at the smallest independently recoverable unit. Use a checkpoint only if the harness supports it and its identity and protocol match. Otherwise automatically restart interrupted, ungraded work under the same job and repetition once the old attempt is confirmed stopped, provided the protocol, execution phase, operator intent and retry budget permit it. For example, a saved agent transcript alone cannot restore a sandbox. Never count two attempts as independent repetitions.

Apply the [configured retry budget](../examples/recovery.yaml) to eligible infrastructure failures and endpoint interruptions across restarts. Default to two automatic retries per job in addition to the initial attempt. A stricter benchmark rule takes precedence. Record every retry reason. Respect protocol limits, including published timeouts. Never retry a valid model failure automatically. When retries are exhausted, preserve the incomplete outcome and expose it in status.

Test crashes during a graceful pause, after grading but before cleanup, and during retry. Verify that explicit pauses survive restart, active work resumes once, immediate cancellation stays terminal and a planned reboot preserves pending jobs.

### 6.4 Single scheduler and filesystem persistence

One scheduler coordinates all workers, endpoints and resource reservations for A and B. It is the sole writer of scheduling state. Clients submit commands to it and workers report progress using stable attempt IDs. Workers may run on other machines without mounting the scheduler's state directory.

Use a durable local [state directory](../examples/storage.yaml) on the scheduler host, separate from the result archive. Hold an exclusive operating-system lock on a dedicated lock file for the scheduler's lifetime. Refuse a second instance before recovery or dispatch. A leftover lock file alone does not establish ownership. Require a filesystem with reliable locking, atomic replacement and durable writes.

```text
state/
  scheduler.lock
  current.json
  plans/PLAN_ID/
    plan.json
    jobs/JOB_ID/
      job.json
      attempts/ATTEMPT_ID.json
```

Keep the resolved plan and job definitions immutable. Give each attempt its own durable record. Serialize state changes through the scheduler. Use a single authoritative snapshot in `current.json` for current plan and job states, operator intent, endpoint ownership, active attempt IDs, retry counts and resource reservations. CSV catalogs are rebuildable views. No database or high-availability service is required.

1. Write referenced records first. For each durable update write a temporary file in the destination directory, flush and sync it, atomically rename it, then sync the directory. Commit related scheduling changes together by replacing the snapshot last. Ignore uncommitted records during recovery until reconciled.
2. Persist acceptance before acknowledging a submission. Commit each attempt ID and its reservations before sending work. Workers must recognize repeated delivery of the same attempt. If delivery is uncertain, reconcile with the worker before retrying.
3. Persist evidence before recording completion. Release reservations only after the resources are free. If a durable write fails, stop new dispatch and report the blocker. Never infer that an unreadable snapshot means an empty scheduler.
4. On restart acquire the lock, load the last committed snapshot and follow section 6.3 before dispatch. Preserve explicit pauses, cancellations and retry budgets. Keep state needed for recovery until archive integrity and cleanup have been verified.

Test simultaneous submissions for one endpoint, a second scheduler, interrupted snapshot replacement, lost dispatch acknowledgements, duplicate worker reports and a full disk. Verify no duplicate execution, double reservation or lost completed grade.

## 7. Result storage and provenance

### 7.1 Filesystem archive

Store each run under a stable ID. A run must remain readable after transfer to another machine without the original endpoint, scheduler, container runtime or database. Keep comparisons, policy evaluations and visualizations outside the measurement archive.

```text
archive/RUN_ID/
  manifest.json
  system.json
  plan.yaml
  environment.json
  resources.csv
  results.csv
  attempts.csv
  native/
results.csv
analysis/
```

Preserve the framework's original output tree under `native/`, with distinct paths for attempts. Retain Harbor job and trial configurations, locks, trajectories, logs, artifacts and verifier results. Retain EvalScope configurations, predictions, reviews, traces, logs and reports where produced. Reference native evidence from normalized rows instead of copying large payloads into CSV. Exclude secrets at collection, restrict access to raw evidence and mark any necessary redactions in exported copies.

### 7.2 Additional records

| File | Required contents |
|---|---|
| `manifest.json` | Format version, run ID, timestamps, completion state, artifact references and relative paths with SHA-256 checksums for every archived file except the manifest itself. |
| `system.json` | Endpoint and deployment identity, model revision, quantization, engine build, hardware, runtime and provider details where available. |
| `plan.yaml` | Resolved plan, original selection, protocol, effective settings, budgets and repetitions. |
| `environment.json` | Framework and adapter versions, task and scorer revisions, image identities by role, network policies and observed dependency changes. |
| `resources.csv` | Timestamped samples by job, attempt and phase, including actual concurrency, reservations, usage and pressure. |
| `attempts.csv` | One row per attempt with the job verdict, aggregate usage and measurement references. Keep these totals separate from sample rows. |
| `results.csv` | One row per item and attempt with run, plan, job, repetition and attempt IDs, timing, outcome, grade validity, score, retry or interruption reason and native evidence path. |

Persist evidence incrementally for recovery. Verify checksums before publishing an immutable archive, including partial and cancelled runs. Keep missing grades distinct from valid zeros. Record any later correction separately. Rebuild the global `results.csv` from verified run records and replace it atomically. Rebuilding the catalog must preserve attempt identities and avoid counting retries as extra repetitions.

### 7.3 Shared datasets and image retention

Use the [storage policy](../examples/storage.yaml) and [example artifact references](../examples/artifact-references.json). The example digests are synthetic placeholders.

- **Datasets** — keep one immutable copy per content checksum in shared storage, subject to redistribution and access restrictions. Reference a file checksum or a checksummed manifest for a multi-file snapshot. Keep the revision and retrieval source.
- **Container images** — use the runtime's existing layer store. Record platform and immutable registry digest or local image ID, plus build provenance for local images. Never copy images into run directories. Disable automatic image exports. An operator may explicitly preserve selected hard-to-recover images once in shared storage after checking additional disk requirements.
- **Availability** — verify references before replay. If an image is missing, report its identity and block the affected replay until initialization restores and verifies it. Never silently substitute a newer tag. A local image ID alone cannot retrieve an image from a registry. Missing execution artifacts do not invalidate existing grades or prevent analysis supported by the archived evidence.

Retain measurements and evidence indefinitely by default. Automatically clean up only disposable execution artifacts. Report disk usage and preview the space recoverable and references affected before explicit removal of datasets, images or archived results. Never remove dependencies of active or paused plans. Recheck references at deletion time. If space is insufficient, postpone new work and report the blocker.

Test transfer to a machine without Docker, catalog reconstruction, corrupted evidence, an unavailable image and two runs sharing a dataset and image without additional artifact copies.

## 8. Failure classification

### 8.1 Classify each attempt

Record three independent fields for each unsuccessful attempt. Capture the observed category and any confirmed cause, the validity of the grade and the permitted recovery action. Preserve native verdicts, timestamps, execution phase and supporting evidence. Use stable codes in the archive and status output.

| Category | Example | Grade and recovery |
|---|---|---|
| `model_failure` | Incorrect answer, refusal, invalid tool call | Preserve a valid native grade. No automatic retry. |
| `published_limit` | Published time, token or tool budget exhausted | Apply the protocol's scoring rule. Never extend the limit or retry to improve a result. |
| `infrastructure_failure` | Host reset, disk exhaustion, sandbox startup failure | If ungraded, retry eligible work within the recovery budget after the blocker clears. |
| `endpoint_unavailable` | Connection loss, unreachable API, confirmed engine crash | Diagnostic incident only. Follow section 8.2. |
| `benchmark_defect` | Broken verifier or incorrect reference | Flag the affected grade for review. Regrade or rerun after a verified correction and record the revised protocol identity. |
| `configuration_error` | Missing dependency or incompatible environment | Block affected work until corrected and revalidated. |
| `operator_interruption` | Pause or cancellation | Preserve completed grades and apply the requested action under section 6. |
| `unknown` | Insufficient or conflicting evidence | Preserve evidence and request review before retrying or changing grade validity. |

Distinguish a published timeout from a transport timeout. Never infer the cause from a zero score or an exception alone. Use `valid`, `ungraded` or `under_review` for grade validity. Report incomplete coverage and preserve published denominators. A missing verdict never becomes a zero by default.

### 8.2 Endpoint incidents

Record `endpoint_unavailable` when a request cannot reach the endpoint or loses its connection. Leave the cause unknown unless supported by independent evidence. For example, an engine process exit log can confirm a crash. A connection reset alone cannot. Keep diagnostic records free of credentials.

Exclude both open and resolved endpoint incidents from all scoring and operational reliability assessments, even when a crash is confirmed. An interrupted attempt without a valid result leaves the item incomplete. Preserve any valid grade already obtained. Score only the valid attempt for each requested repetition.

Mark the incident resolved after a successful run on the affected endpoint or a verified restart that restores service. Resolution does not complete an ungraded item. Record the resolution time and evidence separately from the original failure. On a reported API or deployment change, compare the updated declaration with the saved identity. A hostname, IP or port change alone permits resumption. A changed measurement identity requires a separate run.

Use the [shared recovery budget](../examples/recovery.yaml) only where the protocol and execution phase allow another attempt. Respect the Harbor restrictions in section 1. Never create an extra repetition or override a cancellation. Once the budget is exhausted, expose remaining work as incomplete.

The [synthetic incident](../examples/endpoint-incident.json) shows a resolved connection reset with no confirmed cause. Test that resolving it leaves the score empty, a later valid zero counts exactly once, and neither event attributes a reliability penalty to the endpoint.

## 9. Monitoring and progress reporting

### 9.1 Status interface

Use one read-only interface for A and B. Default to a human-readable snapshot. Support filtering by plan or job, live refresh and versioned JSON for scripts.

```sh
llm-analysis status
llm-analysis status PLAN_ID
llm-analysis status JOB_ID
llm-analysis status --watch
llm-analysis status PLAN_ID --json
```

Return one JSON object per snapshot, one per line when combining `--watch` and `--json`. Keep diagnostics on standard error. Closing a watcher must leave execution unchanged. The [example snapshot](../examples/status.json) shows a retry of the [single-task plan](../examples/single-task.yaml) after a resolved endpoint incident.

### 9.2 Progress and blockers

- **Overview** — show endpoints, plan IDs, states, completed and remaining work. Count each scheduled job once across retries. A valid zero counts as completed. Show blocked, incomplete and cancelled work separately. Break down progress by benchmark and repetition.
- **Job detail** — identify task, repetition, attempt, worker, phase, elapsed time, applicable timeout and last observed activity. Distinguish stale telemetry from a confirmed stall. Link to available logs and evidence.
- **Resources** — show measured usage, reservations and capacity available for new work after headroom. Identify the limiting resource, incompatible worker or exclusive reservation for blocked jobs.
- **Estimates** — use comparable historical task durations and current throughput at the observed concurrency. Show a range, its basis and observation time. Return unknown with a reason if evidence is insufficient or progress is blocked indefinitely.
- **Incidents** — show interruptions, retries, resolution and required intervention. Keep endpoint incidents diagnostic only as specified in section 8.

### 9.3 Optional endpoint telemetry

Configure read-only adapters per [endpoint profile](../examples/hosted.yaml). Where available, report active requests, output tokens per second and context utilization. Identify the source, scope, sampling time, units and rate window. Keep client observations distinct from endpoint-wide measurements. Report a utilization fraction only when the corresponding capacity is known.

Use configurable polling and stale-data intervals. Represent unavailable values as `null` with a reason. Preserve measured zeros. Never infer endpoint failure from a missing metric. Monitoring must work without an adapter and must never issue synthetic inference requests, expose credentials or affect scheduling or scoring merely because telemetry is unavailable.

Test a retry without double counting, a paused plan, a blocked job, sparse history, a stale adapter, measured zero throughput and an endpoint without monitoring support.

## 10. Benchmark-specific analysis

### 10.1 Scoring precedence and coverage

**Always use the benchmark's official aggregation method when defined.** Preserve its scoring units, weights, partial credit, denominators, treatment of failures and rules across repetitions. Cite the protocol revision and identify the scorer. If required evidence is missing, report the official score as unavailable unless the protocol permits partial reporting. Never substitute a fallback because an official calculation failed.

For each benchmark, repetition and overall total, account for each requested item and repetition once. Use the accepted verdict after applying section 8. Keep retry attempts in the evidence. Report four mutually exclusive counts for binary outcomes.

| Outcome | Meaning | Binary fallback |
|---|---|---|
| `correct` | Completed with a correct answer | Success |
| `incorrect` | Completed with an incorrect answer | Counted, zero credit |
| `counted_failure` | Other failure that counts as a loss, such as a timeout scored as failed | Counted, zero credit |
| `excluded_error` | No valid grade because of an error, such as a failed worker | Excluded |

Break down both failure and error counts by reason. Report pending, cancelled and under-review items separately so all counts reconcile with requested work. A recovered incident adds no item. For nonbinary scoring, retain native outcome categories and show partial credit separately where applicable. Never invent a pass threshold.

Only when no official aggregation exists for a binary benchmark, compute the fallback success rate as `correct / (correct + incorrect + counted_failure)`. Show numerator, denominator, requested count and coverage. Pool counts across repetitions for this total. Mark incomplete coverage explicitly. An empty denominator yields an unavailable score. Keep different benchmarks and incompatible protocols separate.

### 10.2 Repetitions and comparisons

Show each repetition's score and denominator. By default also report the arithmetic mean, sample standard deviation and confidence interval across comparable independent repetition scores. Label these as descriptive statistics alongside the primary score. State the method, confidence level, sample size and exclusions. Use official uncertainty methods where prescribed. With insufficient evidence, report unavailable statistics and explain why. Flag differing coverage and possible selection bias.

The [example settings](../examples/benchmark-analysis.yaml) and [synthetic report](../examples/benchmark-results.json) illustrate a binary benchmark without an official aggregate. The four repetitions have 27 correct answers, 7 incorrect answers, 4 counted timeouts and 2 excluded errors. The pooled score is 27/38 (71.05%). The equally weighted repetition mean is 71.25% because the last repetition has fewer graded items.

Filtering and grouping may span engine versions while preserving the original identities. Use the [shared comparison rules](LLM-ANALYSIS.md#6-offline-comparison-and-evaluation) for archived runs. Pair compatible items, show gains and losses, and compare changes with observed variation across repetitions. Report timeouts, token and tool limits, elapsed time, token use and cost per solved item where available. Keep matched-subset comparisons separate from official full-benchmark results. Link findings to the underlying attempts.

Test an official weighted score that differs from the fallback, a valid zero after a retry, an empty denominator, unequal coverage and a single repetition with no measurable between-run variation.

## 11. Extensibility

Keep framework execution, benchmark-specific behavior, worker selection and monitoring separate. Document the inputs, outputs, dependencies and limitations of each integration in use. Introduce an adapter or extend its interface only when the project's own implementation uses that capability. Defer plugin discovery, general-purpose extension APIs and standalone script contracts until a concrete use case requires them.

| Change | Preferred approach | When the existing approach falls short |
|---|---|---|
| Another benchmark in a supported framework | Reference its upstream definition and supply missing settings in configuration. | Add focused code for requirements such as task selection, grading or evidence import. Test it against the upstream protocol. |
| Another framework | Use an adapter if its execution, resource, recovery and scoring assumptions fit the existing design. | Document the incompatibility and review the specific requirement before changing shared interfaces. |
| Another worker | Add a suitably provisioned x86-64 or ARM64 machine to the inventory. | Report incompatible tasks and missing resources. Preserve architecture and vendor restrictions without requiring ports or emulation. |
| Another monitoring source | Reuse an existing read-only integration, or add an adapter for metrics the project actually collects. | Leave unsupported metrics unavailable. Core status and execution must work without the adapter. |

The [text task](../examples/text-benchmark.yaml) and [native verifier](../examples/benchmark.yaml) share one fictional provider. The [worker inventory](../examples/workers.yaml) supports both architectures. Test that the native verifier runs only on worker-b and that both workers remain eligible for text tasks. The [minimal endpoint](../examples/minimal-endpoint.yaml) omits monitoring entirely. Compare its status with the [monitored endpoint](../examples/hosted.yaml) without requiring a placeholder integration.

For each new integration, verify the specific behavior it introduces and preserve the common plan, archive, attribution and failure rules. Where the application cannot reproduce required conditions, explain the limitation during validation.
