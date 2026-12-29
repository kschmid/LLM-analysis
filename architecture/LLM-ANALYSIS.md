# LLM Analysis — architecture, requirements and implementation handover

**Status** · Agreed design for implementation. Examples and proposed implementation order are guidance. This document defines a target system.

## 1. Scope and responsibilities

Keep one LLM Analysis project with multiple runners, shared evidence storage, offline comparison and reporting. Engine implementation, optimization, deployment, switching and rollback belong outside it. An engine team can invoke the same measurement protocols as a benchmark operator. A result never switches an endpoint or schedules another benchmark implicitly.

**Measure once, compare later.** A measurement must support comparison across dates, machines, engine versions, quantizations and local or hosted APIs without the original endpoint. Replaying a measurement against a new endpoint is a separate operation. Reproducible inputs and procedures do not guarantee identical model outputs.

### A. Base capabilities and characterization

Use configurable probes to establish what an installation supports and how it behaves.

| Runner category | Responsibilities |
|---|---|
| System characterization | Check loading, errors, supported features and capacity. Optionally characterize performance. |
| Numerical measurements | Capture next-token distributions at fixed prefixes during both isolated and concurrent decoding. |
| Functional measurements | Capture deterministic text, tools, structured output, vision and long-context retrieval. |

### B. Established benchmarking

The fourth category measures task performance under an identified benchmark protocol. Each adapter preserves the dataset revision, harness, agent, execution environment, published conditions, scoring rules and per-item evidence. Label deviations as separate variants. Any requested GPQA evaluation belongs to B and requires a separate assignment.

The [B architecture and implementation handover](B-ESTABLISHED-BENCHMARKING.md) defines how the scheduler invokes upstream applications, verifies compatibility and delegates resource enforcement to the host.

### Shared core and deployment boundary

Keep A and B in one repository. Each must install and run independently with the shared core and its own dependencies, runners and execution environments. The core owns endpoint identities, profiles, protocol and plan formats, scheduling and resource coordination, evidence storage, comparison and reporting. Keep harness-specific execution and scoring inside B. Neither subsystem imports the other's runners.

B trusts the user-declared endpoint profile. It requires no prior measurements from A and performs no automatic capability probes. A must work without installing benchmark harnesses or sandbox services. One [scheduler with durable filesystem state](B-ESTABLISHED-BENCHMARKING.md#64-single-scheduler-and-filesystem-persistence) coordinates both subsystems and all their workers, including shared resource reservations. Test both independent installations and a combined deployment.

Sections 3 and 4 specify A. B uses its benchmark's own input selection, limits and scoring. Sections 2, 5 and 6 apply across both. The execution safeguards in section 7 remain requirements while B's detailed design is developed.

Behavioural consistency is a comparison of observed answers and actions. Operational metrics accompany all four categories. A dedicated performance workload controls input length, generation length and concurrency for repeatable timing.

### Platform portability

The shared core, planner, API client and offline analysis must run on CPU-only x86-64 and ARM64 systems. Keep them independent of CPU vendor, GPU hardware, inference engine, operating-system-specific services, hypervisor and container runtime. Isolate platform-specific functions in optional adapters. Use one local benchmark host. The scheduler, benchmark clients, containers, evidence collection and archive all run there. Only inference endpoints may be remote. Configure several endpoints independently and share the local host budget across them.

Configure endpoints, paths, credentials, resource budgets and worker capabilities outside the code. Ship only synthetic examples. Allow hardware details to be unknown for hosted APIs. Require a capability only on the component that uses it. See [host compatibility](B-ESTABLISHED-BENCHMARKING.md#worker-compatibility).

Run project checks on the designated benchmark host. Use synthetic fixtures to check architecture eligibility, API behavior and offline replay. Portability does not require provisioning additional machines or emulators.

### Installation and configuration

Support installation through `pip` or `uv` with optional dependencies for A, B and each supported framework. Allow incremental initialization for selected benchmarks or all configured benchmarks. Check installed dependencies, filesystem permissions, space, worker compatibility and required local artifacts. Report missing prerequisites before execution. Keep upgrades explicit. Readiness checks in B rely on declared endpoint capabilities.

Resolve supported settings in increasing precedence from built-in defaults through installation settings, benchmark and endpoint profiles, plan settings and explicit command-line options. Each layer may override only settings it supports. Reject conflicts with published conditions and administrative resource restrictions. Record resolved non-secret settings and their sources.

The installation machine or VM is the trust boundary. Local profiles may contain an inline `api_key` or refer to an environment variable. No separate secret service is required. Keep private profiles under `local/` outside tracked examples. Exclude credentials from Git, archived configuration, status and logs. Review any new example before explicitly adding it to the repository's [ignore exceptions](../.gitignore).

### Mandatory attribution for reused code

Every reuse of third-party repository code in the core, A or B requires an explicit source reference. Maintain a version-controlled inventory linking each local use to the upstream project and repository URL, exact release or commit, applicable license, notices and local modifications. Distinguish imported dependencies from copied, adapted, vendored or patched code, including snippets, scripts and code copied into images.

For copied or modified code also cite the upstream file and revision with a permanent link at the local reuse site or in an adjacent provenance file. Identify the affected local files and preserve upstream copyright and license notices. For dependencies link the inventory entry to the version lock. Record the inventory revision and relevant package and image identities with each measurement. Flag missing provenance explicitly and resolve it before distributing reused code.

See the [acknowledgements](../ACKNOWLEDGMENTS.md) for the upstream projects that informed this design. Add exact source and license records as integrations are implemented.

## 2. Data flow and interfaces

| Object | Contract |
|---|---|
| System profile | Identifies a deployment, its capabilities, restrictions and operating points. |
| Corpus | Versioned inputs with stable identities, checksums and generation provenance. |
| Measurement protocol | Selects categories, workloads, sampling rules, repetitions and settings. |
| Resolved plan | Freezes requested work, fixed inputs, settings and selection rules. Records adaptive choices as execution proceeds. |
| Measurement record | Immutable plan, provenance, observations, exceptions and coverage. |
| Comparison | Offline join of compatible observations with differences, exclusions and coverage. |
| Evaluation policy | Versioned warning and error thresholds for a purpose. |
| Report | Presents measurements, comparisons and policy decisions with links to evidence. |

Provide **one standard measurement profile** with configurable parameters, category selection and saved overrides. Record the fully resolved values and their version. Keep this distinct from the system profile and evaluation policy. No separate quick, standard and extensive presets are required.

A and B use the same [submission and scheduling interface](B-ESTABLISHED-BENCHMARKING.md#3-execution-planning). A executes measurements in strict order. B allows resource-aware reordering. Analysis and visualization consume saved records independently. Their command syntax remains open.

Replay uses the target profile. B accepts its declared limits and capabilities directly. Preserve compatible original inputs exactly. Record unsupported requests explicitly. A changed input or newly selected point belongs to a supplemental plan. Comparing or changing policy requires no inference or live credentials.

### Measurement identity and reuse

Trust the supplied declaration. Keep the endpoint ID for scheduling and the run ID for provenance. Neither determines whether two observations are interchangeable.

- **Identity** includes the declared model and revision, quantization, engine and version, declared hardware characteristics, serving configuration, harness and version, benchmark or probe revision, scorer, inputs and effective measurement settings. Include reasoning effort, sampling, token policy, seed and any workload concurrency specified by the protocol. A change to any such field creates a distinct identity.
- **Location** is independent of identity. Hostnames, IP addresses, ports, endpoint URLs and credentials never enter the reuse decision. Record routing information separately where useful and safe. Never archive credentials. A change to the declared API behavior still matters when the URL stays the same.
- **Reuse** requires an exact match for the requested item or measurement point and a valid completed result. Match each requested repetition to a distinct observation. Keep a reference to the original evidence. A valid zero is reusable. Missing identity fields are never wildcards. The `--rerun` option requests fresh work.
- **Analysis** may select and group by any subset of attributes. Filtering by model and engine alone can include versions 1.3 and 1.4 together. Preserve the version on each record and disclose mixed groups in aggregates. A broad query never changes reuse eligibility or overrides the comparison rules in section 6.

See the [example identity cases](../examples/identity.yaml). Test address changes, engine upgrades, changed hardware, repeated observations and a query spanning versions.

## 3. System characterization

A executes measurements in the requested order. Within a capacity measurement, freeze the initial points, search strategy, bounds and stopping criteria before execution. Persist each selected point, its outcome and the reason for the next step. Replay the recorded points for comparison. A new search may discover additional points.

A system profile describes **context per request at a specified concurrency** for one fixed serving configuration. Record available hardware, accelerator layout where applicable, runtime flags, cache and vision settings when known. Distinguish declared limits, operator restrictions, historical measurements and current observations. Never probe beyond an operator restriction.

Example of declared operating points, in tokens:

```yaml
operating_points:
  - {parallelism: 1,  context: 1048576}
  - {parallelism: 32, context: 1048576}
```

1. **Verify boundaries first.** For this example test only 1 × 1M and 32 × 1M at full declared capacity. Verify actual concurrent residency and accepted lengths, including output reservation. Queuing, truncation or serial execution does not confirm the requested point. Record nominal total context, input length and reserved output separately.
2. **Fall back on capacity failure.** At fixed parallelism, start at 32K tokens, double until failure or the permitted ceiling, then binary-search the successful/failing bracket to a configured resolution. Reuse known results. If the starting value fails, step down until a successful lower bound exists or report none. For parallelism hold context fixed, start at one, double and binary-search to an integer cutoff. Keep discovery bounded. Treat transient errors and non-monotonic results as inconclusive until resolved.
3. **Performance is optional.** Only when requested, sweep 1, 2, 4, 8, 16, … concurrent streams plus the actual maximum, at selected supported context lengths. Include irregular slot occupancy where supported. Separate cold and warm cache runs. Measure prefill, time to first token, decode, sustained code/prose, vision and long-context latency.
4. **Optionally write an updated profile** with observed bounds, evidence IDs, date and uncertainties. Preserve the prior version. Two successful endpoints confirm those points only. Intermediate combinations remain unmeasured.

When both capacity and retrieval are requested, use the retrieval workload for boundary probes. Send distinct deterministic inputs on all concurrent streams. Record capacity and retrieval accuracy separately. A wrong answer alone does not establish a capacity failure. Reuse matching observations and run only missing retrieval points after resolving the usable limit. Never substitute a single-stream observation for concurrent verification.

Subsequent A measurements consume validated operating points. No GPU-count sweep is implied. A different deployment configuration receives its own identity.

## 4. Corpus and measurement positions

Check a small original standard corpus into Git, authored for this project. Include prose, code, structured data, mathematics, multilingual text and tool interactions. Record provenance and redistribution terms. Provide a deterministic generator for additional documents with a fixed, overridable seed. Generate once per corpus version and reuse across endpoints. Save generator version, seed, parameters, exact documents and hashes. Store large generated material outside Git in a durable, accessible artifact store. Freeze any model-generated continuations once.

Use exact token counts. K and M denote powers of 1024. Let **L** be the usable input budget for the specific point after reserving output and accounting for required framing. Record how lengths were counted.

- **Shared length grid** — start at 2K by default, double through L, append L itself, sort and deduplicate. For L below 2K use L when the workload fits. Make the start configurable. No fixed 200K requirement or default percentage grid.
- **Numerical probes** — at each grid length probe offsets −1, 0 and +1 by default. Configure offsets, clip to valid positions by excluding out-of-range values and deduplicate. Record the actual prefix length and identity. Use the same frozen continuation regardless of the model's predicted token. Reuse cached prefixes or a forward pass where possible and verify actual processing. Keep instrumentation separate from performance timing.
- **Retrieval** — use the same doubling lengths including L, without the numerical offsets. Place five deterministic records by default at 10%, 30%, 50%, 70% and 90% of the document. Include the query within budget. Record actual positions, expected values, answers and correctness separately for each record and length. Configure record count and placement. Report insufficient space explicitly.

Document count, content classes, sampling density and probability depth are configurable.

### Concurrent numerical validation

For incremental engine qualification, exercise the actual batched decode path. Configure a subset of prefixes and layouts alongside the length grid. Use distinct documents per stream. Replay each document alone and with different neighbours, holding its exact prefix and continuation fixed. Feed one known continuation token per decode step and capture the top-k distribution before advancing. A prefill-only forward pass can miss decode-specific defects.

For a four-slot engine, cover contiguous occupancy of one through four slots and gaps such as {0,2} and {0,1,3}. Include unequal prefix lengths and a stream finishing while others continue. Keep at least one stream unchanged across the transition. Add long-prefix concurrent numerical cases when changing attention, KV management or context-dependent paths. Concurrent retrieval alone does not measure numerical agreement.

Record logical stream, physical slot, peer prefixes, decode step, cache state and observed batch membership for each sampled position. Verify actual co-batching from engine instrumentation. Overlapping HTTP requests alone cannot establish this. Mark unverified layouts inconclusive. Collect performance timings separately with instrumentation disabled.

Compare each stream to the frozen reference under the same layout. Also compare the change from isolated to batched execution against the reference's own layout sensitivity. Calibrate with repeated reference observations on the same inputs and layouts before evaluating candidates. Keep per-layout maxima and failures visible. Never average away a failing slot or count missing coverage as a pass.

## 5. Observations and reproducibility

Each record must be independently readable from its manifest and verified dependencies. A hash alone cannot recover a missing input.

| Preserve | Required detail where available |
|---|---|
| Provenance | Schema, run ID, timestamps, runner and protocol versions, system profile, configuration and resolved plan |
| System | Hardware, drivers, runtime, engine build, model revision, weight and quantization identity, tokenizer, template, relay transformations, provider version or fingerprint |
| Inputs | Exact text, token sequences, messages, tools, images, positions, corpus references, seeds, sampling, reasoning settings and budgets |
| Outputs | Raw responses, token IDs and log probabilities, calls and arguments, trajectories, finish reasons, errors and retries |
| Operations | Input, generated and cached tokens, actual concurrency, request and total time, prefill, decode, latency distributions, memory, energy, tool use and resource pressure |
| Benchmarks | Dataset, harness, sandbox and scorer identities, native settings, question IDs, attempts, limits, valid grades, verifier evidence and exceptions |

Keep raw samples and failures alongside summaries. Identify unavailable and estimated fields explicitly. Use immutable, checksummed dependencies and versioned readers. Exclude credentials and protect private evidence. Import legacy records with unknown fields marked. For hosted APIs preserve exact requests and observation dates even when the provider hides internals or changes the model later.

## 6. Offline comparison and evaluation

**Compare only the intersection of actually measured, compatible points.** Join by workload, exact input or question identity, position, conditions and metric semantics. Declare the dimensions intentionally varied, such as hardware or engine. Flag confounding differences. Never interpolate, match by array index alone or infer observations from declared capacity.

Every comparison must show definition differences, matched counts, denominators, points unique to either side and reasons for exclusions. Report capability changes separately. An empty intersection is not a pass. Optionally emit a plan for missing points without executing it.

- **Numerical** — store ranked token IDs and log probabilities for configurable top-k alternatives at each prefix, historically 50. These are alternatives for one next token. Compare first choice, reference-choice log-probability change, distribution divergence and confidence margins. Require compatible tokenizer mappings and identical prefixes. Report k, missing tokens, residual mass where known and approximation method. Never label truncated estimates as full-vocabulary KL.
- **Functional** — compare deterministic text, tool names, argument validity and serialization, structured outputs, vision answers and retrieval by position. Freeze temperature, seed and output budget. Distinguish exact equality from semantic or task correctness.
- **Benchmarks** — pair by question and protocol. Report scores, changed verdicts in both directions, timeouts, missing results and cost per solved item. Keep published conditions fixed. Separate differently timed protocols and infrastructure failures.
- **Operational** — compare like timing boundaries, cache states, workloads and actual concurrency. Separate API client latency from internal engine time. Missing probabilities or server telemetry do not prevent compatible answer comparisons.

### Evaluation policies

Store a comparison independently of its evaluation. Choose a baseline and candidate by immutable measurement ID. Either may be archived, collected on another machine or recorded through a hosted API. Retain the comparison inputs, differences and coverage so that applying a different policy requires no inference or live endpoint. Keep a frozen quality reference and, where needed, a separately identified performance reference.

Select a versioned policy explicitly. A tolerance describes what the user will accept for a given purpose. It cannot establish how the candidate was built. Freeze the policy before qualification and archive its exact contents with each evaluation. Record the reference used for each metric when references differ.

| Example policy | Decision |
|---|---|
| [Implementation update](../examples/policies/implementation.yaml) | Require identical first choices and deterministic outputs, including tools and vision. Bound probability drift by repeated reference measurements. |
| [Quantization](../examples/policies/quantization.yaml) | Allow independently configured numerical and functional changes. Report each separately. |
| [Performance optimization](../examples/policies/performance.yaml) | Preserve implementation quality and limit throughput loss and latency increases per workload. |
| [Alternative model or public API](../examples/policies/alternative.yaml) | Describe compatible observations without a quality verdict. To require acceptance, use evaluate mode with explicit rules for the supported metrics. |

All example thresholds are illustrative. Evaluate each rule at each required operating point in the baseline scope. Preserve the underlying protocol's aggregation units. A faster workload cannot offset a regression elsewhere.

- `max_value` bounds a directly measured difference. Rates use fractions from 0 to 1. For `reference_self_variation`, resolve the limit from archived calibration for the same metric, workload and conditions. Record its ID and resolved value. Missing calibration makes the rule inconclusive.
- `max_loss` bounds degradation. For higher-is-better metrics compute baseline minus candidate. For lower-is-better metrics compute candidate minus baseline. Relative loss divides this difference by the absolute baseline. A zero denominator makes relative evaluation inconclusive. An absolute loss of 0.01 in accuracy is one percentage point.
- Compare unrounded values. Exceeding the maximum fails. Otherwise exceeding an optional `warn_above` gives a warning. Equality is within that limit. A negative loss is an improvement. Reject unknown rules, invalid units, inverted limits and empty evaluation policies.
- Require all rules in evaluate mode. Record missing observations as `not_measured` and incompatible ones as `not_comparable`. Incomplete required coverage prevents a pass. In describe mode disclose gaps and retain compatible results. An empty intersection is inconclusive in either mode.

### Machine-readable evaluation results

Provide one versioned JSON object on standard output in machine-readable mode. Send diagnostics to standard error. Scripts can branch on the process exit code and inspect stable fields without parsing prose. This contract applies to evaluation, independently of submission and waiting. Command syntax remains open.

| Exit code | Overall status | Meaning |
|---|---|---|
| 0 | `pass` | All required checks passed or improved. |
| 1 | `warning` | At least one warning and no failure or required evidence gap. |
| 2 | `failure` | At least one required limit was exceeded. |
| 3 | `inconclusive` | Required evidence is insufficient or no compatible observations exist. |
| 4 | `descriptive` | A comparison was reported without an acceptance decision. |
| 64 | `error` | Invalid policy, unreadable input or evaluation error. |

For mixed outcomes use the first applicable status in this order — error, failure, inconclusive, warning, pass. Keep every individual finding. Descriptive runs return only descriptive, inconclusive or error. Reserve zero for an affirmative acceptance decision.

Follow the [synthetic JSON example](../examples/evaluation.json). Include schema version, comparison and measurement IDs, policy ID and version, overall status, matching exit code, results and exclusions. Each result identifies the metric and point, coverage, applicable values and limits, status and stable reason code. Include exclusion reasons even when other checks pass. For errors include a machine-readable error code and any available IDs. Version breaking changes to fields, codes or meanings.

Acceptance tests must cover exact threshold boundaries, both metric directions, zero baselines, missing calibration, partial coverage, mixed verdicts and an API lacking probabilities. Verify process codes against JSON and reevaluate one saved comparison under two policies with both endpoints offline.

### Qualification of incremental engine changes

Use subsystem A for semantics-preserving optimizations, including ordinary development milestones. GPQA and other subsystem B runs are optional and never triggered by passing A. Keep one fixed serving configuration throughout qualification.

1. **Engine-specific correctness.** The engine team verifies that changed kernels actually execute, checks edge cases and fallbacks, and requires bitwise equality where the arithmetic is intended to be bit-exact. Link that evidence to the build.
2. **System characterization.** Explicitly enable performance measurements for this policy. Preserve verified operating points and compare prefill, decode by layout, sustained code and prose, fresh vision and long-context latency against the accepted performance reference. Record memory and resource use. An example policy requires four concurrent 262144-token slots, at least 95% of reference throughput per required test and at most 110% of reference image and lookup latency on like workloads.
3. **Numerical agreement.** Require identical first choices and bound both estimated mean KL and maximum absolute reference-choice log-probability change by calibrated self-drift, including concurrent validation. Keep the quality reference frozen across successive optimizations. Calibrate each new probe against repeated baseline runs.
4. **Functional agreement.** Require exact deterministic text, tool names and serialized arguments, structured outputs and vision answers. Preserve retrieval performance at each required operating point. Combine boundary and retrieval requests as described in section 3.

Passing these checks establishes agreement on tested cases. It cannot guarantee unchanged task scores. For lossy quantization, approximate algorithms or changed model semantics, define a separate quality policy and request relevant task benchmarks when needed. For GPQA comparisons with multiple baseline passes, pair questions across those passes and report reference-to-reference variation.

**Reuse of capacity evidence.** A bounded compute-only change may inherit previously measured capacity points when the plan records the original evidence ID, exact configuration and a reviewed comparison of all changes since that measurement. Require unchanged device placement, runtime, model and vision residency, slot limits, KV layout, attention, context management, scheduling, allocations and workspace requirements. Check compiler resource reports for spills and changes in local memory, verify startup limits and observed headroom, and repeat long-context retrieval, concurrent numerical checks and performance measurements. Label capacity as inherited. This is a separate engineering decision and never produces a matching measurement for the new build. Recheck full concurrent boundaries if evidence is missing, any relevant resource or path changes, or a check raises doubt. A declared limit or a single long lookup is insufficient.

**Parallel serving objective.** For vision deployments, prioritize sustained aggregate throughput with multiple active requests. Report per-request latency, progress under mixed image and text arrivals, irregular occupancy, and GPU count alongside throughput. Preserve fast vision, tools and long context. More GPUs are acceptable for a separately identified operating point. Requalify capacity there and report both total and per-GPU rates.

**Combined changes.** Freeze each candidate and its checks before qualification. Continue independent development on the next candidate while the frozen one runs. Keep one configuration per candidate and record the component set and dependencies. For a reproducible failure, bisect the changes against the last passing build using the failing probe. Test complementary subsets and interactions if neither half reproduces it. Confirm the repaired combination with the complete applicable checks. Never promote a diagnostic subset automatically.

## 7. Implementation handover and acceptance tests


Use a separate plan per endpoint, including identical replicas. Coordinate shared resource reservations across plans and preserve deployment identity throughout each repetition. Keep locked images, no sandbox swap, startup recovery and evidence verification before cleanup. Preserve completed grades. Cancelled ungraded attempts require fresh trials. Keep all attempts and distinguish valid zeros from missing grades.

Suggested delivery order and acceptance criteria:

1. **Schemas and offline replay.** Export existing evidence without changing it. Compare archived measurements with both endpoints unavailable. Reject corrupted dependencies. Reapply a different policy without rerunning inference.
2. **Characterization and planning.** A simulated 1×1M and 32×1M profile requires only two successful capacity points. Test an unexpected cutoff, a failed 32K start, a non-power-of-two maximum and optional profile output. Verify the performance sweep remains opt-in.
3. **Corpus and runners.** Regenerate identical bytes from pinned inputs. For usable L = 1,048,576 expect 10 lengths, 29 numerical positions per document and 50 retrieval records with defaults. Test a non-power-of-two L and a window below 2K.
4. **Comparators and reports.** Compare partially overlapping runs, disjoint grids and an API lacking probabilities. Verify exclusion reasons, missing versus zero grades and per-question joins. Include a case where every first choice matches but probability drift exceeds the calibrated threshold.
5. **Integration.** Rehearse parallel dispatch, interrupted attempts and recovery against isolated endpoints before migrating live workloads. Keep historical results readable.
6. **Concurrent numerical validation.** Replay a matching control and inject a probability change confined to one slot after a peer exits. Require detection even with unchanged top choices. Reject serialized execution as evidence of batching. Verify that a complete incremental qualification can finish without scheduling GPQA.

Run unit and integration tests with synthetic endpoints and tasks by default. Include framework compatibility, cancellation, crashes during dispatch and grading, recovery, resource exhaustion, archive transfer and offline analysis. Real endpoints require an explicit test selection.

**Open decisions** include exact corpus size and seed, capacity search resolution and probe retry limits, repetition counts, probability-depth default, statistical calibration for quantization, API adapters, A-specific payload formats and remaining CLI spelling.
