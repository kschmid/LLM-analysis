# Simplification review and decision inventory

Applies to 0.9.0. The comparison point is 0.8.5 at `99b58ae`. This is a review for discussion. Only the single-host change has been applied. Recommendations below do not change the measurement protocol or authorize further removals.

## Conclusion

The largest avoidable expansion came from implementing a second layer of framework behavior, a general archive management system, and a substantial reporting application. Removing distributed execution was necessary but saved only 2,355 of 33,167 Python lines. The remaining 30,812 lines include 9,790 for established benchmark integration alone.

I recommend preserving the measurement and scoring guarantees, then reducing the number of representations of each job, request and result. First test one vertical path from a submitted plan through an unmodified provider to an archived, compared grade. Use that result to decide which parts of the present adapters must remain.

## Basis of the review

I compared the recorded product decisions, [shared requirements](LLM-ANALYSIS.md), [benchmark requirements](B-ESTABLISHED-BENCHMARKING.md), example files, implementation by module, [review record](../docs/reviews.md) and Git history. An item in an architecture document can originate in an implementation proposal. Its presence there is insufficient evidence that the user specifically requested it.

The inventory treats choices as discretionary whenever the exact form was not required by the available instructions. Some were previously proposed and accepted as part of a larger section. That is different from a direct instruction to implement that particular mechanism. Where the original approval was general or ambiguous, the item stays on the review list. This covers product, implementation, default, operational and verification decisions observable in the records. It cannot reconstruct every unrecorded rationale or low-level coding choice.

**Requirements to protect**

- One benchmark host and local filesystem. Inference endpoints can be remote. One scheduler, one plan per endpoint, concurrent endpoints drawing on shared resources. No engine implementation in this project.
- Simple preview by default, explicit apply, reuse or rerun, optional wait, job and plan control, persistent pauses, cleanup and recovery. A follows its order. B may reorder eligible work and repetitions.
- Configurable reserves and measured demand with a 1.3 factor capped at the supplied maximum. Serial access for high model activity and unknown activity under time limits. No swap for benchmark containers. Temporary archival writes may consume disk headroom.
- One configurable A profile, original reproducible inputs, a 2K doubling grid including the maximum, verification at declared boundaries, fallback search, combined retrieval, optional performance, deterministic answers and probability comparisons.
- Reference existing benchmark definitions and scoring. Preserve published time, tool and token limits. Identify specific local protocols. Set reasoning effort explicitly where supported. No arbitrary benchmark output cap.
- Local Docker image reuse and reproducible initialization. Separate data and image references from results. Preserve evidence before disposal. Keep upstream code separate and attribute adaptations.
- Portable filesystem results, CSV access, status and offline analysis. Match declared identity independently of network address. Compare only observed common points, show omissions, support historical and API comparisons, user-selectable policies and script-readable decisions. Separate valid zero, counted failure and ungraded cases. Endpoint incidents do not enter scores or reliability.
- Review, fix, test and commit. Preserve live queues. Run project work on the designated benchmark host. Never infer permission to exercise production endpoints or change active deployments.

## Code inventory

Physical lines including comments and blanks, measured once per tracked Python file. Tests, documentation, generated inputs, lockfiles, stylesheets and JavaScript are separate. The table covers all 123 production modules. Rows are accounting groups, not proposed packages. Expand the module map for file names.

| Area | Python lines | Files |
|---|---:|---:|
| Entry points and configuration | 1,990 | 8 |
| Scheduling and recovery | 2,645 | 7 |
| Status, measurement and admission costs | 1,691 | 6 |
| Requests and budgets | 666 | 4 |
| Archive and grade records | 2,099 | 7 |
| Files and environment | 637 | 6 |
| Base measurements | 2,986 | 14 |
| Framework selection and setup | 2,568 | 10 |
| Image, input and verifier preparation | 1,257 | 5 |
| Execution, relay and isolation | 1,851 | 10 |
| Resource sampling | 1,244 | 4 |
| Verification and recovery | 1,409 | 5 |
| LOCA and science | 1,461 | 4 |
| Archive readers and decisions | 1,399 | 7 |
| A comparison | 1,514 | 5 |
| B reporting and comparison | 1,549 | 7 |
| Historical import and query | 1,346 | 4 |
| HTML rendering | 1,496 | 4 |
| Storage maintenance | 1,004 | 6 |
| **Total** | **30,812** | **123** |

<details><summary>Module map relative to src/llm_analysis</summary>

- **Entry points and configuration** includes `__init__`, `__main__`, `cli`, `config`, `protocols`, `installation`, `application`, `host`.
- **Scheduling and recovery** includes `admission`, `planning`, `scheduler`, `service`, `execution`, `leases`, `state`.
- **Status, measurement and admission costs** includes `resources`, `resource_log`, `pressure`, `estimates`, `monitoring`, `status`.
- **Requests and budgets** includes `transport`, `generation`, `deadlines`, `request_parameters`.
- **Archive and grade records** includes `storage`, `catalog`, `item_results`, `item_evidence`, `outcomes`, `reassessment`, `roster`.
- **Files and environment** includes `artifacts`, `environments`, `files`, `managed`, `provenance`, `metrics`.
- **Base measurements** includes `base`.
- **Framework selection and setup** includes `bench/bindings`, `bench/models`, `bench/probe`, `bench/prepare`, `bench/collection`, `bench/qualification`, `bench/host`, `bench/dependencies`, `bench/harbor`, `bench/evalscope`.
- **Image, input and verifier preparation** includes `bench/compose`, `bench/images`, `bench/mirror`, `bench/wheelhouse`, `bench/snapshots`.
- **Execution, relay and isolation** includes `bench/child`, `bench/guard`, `bench/launch`, `bench/namespace`, `bench/network`, `bench/ownership`, `bench/relay`, `bench/runner`, `bench/streams`, `bench/__init__`.
- **Resource sampling** includes `bench/accounting`, `bench/counters`, `bench/sampling`, `bench/telemetry`.
- **Verification and recovery** includes `bench/attribution`, `bench/collect`, `bench/evidence`, `bench/termination`, `bench/verdict`.
- **LOCA and science** includes `bench/loca`, `bench/episodes`, `bench/enclave`, `bench/science`.
- **Archive readers and decisions** includes `analysis/__init__`, `analysis/commands`, `analysis/compare`, `analysis/evaluate`, `analysis/groups`, `analysis/model`, `analysis/records`.
- **A comparison** includes `analysis/base`, `analysis/functional`, `analysis/numerical`, `analysis/performance`, `analysis/probes`.
- **B reporting and comparison** includes `analysis/aggregate`, `analysis/outcomes`, `analysis/pairs`, `analysis/report`, `analysis/statistics`, `analysis/trials`, `analysis/usage`.
- **Historical import and query** includes `analysis/legacy`, `analysis/query`, `analysis/rows`, `analysis/selection`.
- **HTML rendering** includes `render`.
- **Storage maintenance** includes `retention`.

</details>

Tests went from 21,640 to 19,462 Python lines. Removed tests exercised retired behavior. The remaining suite includes explicit checks for rejection of multi-host configurations, shared reservations across endpoints and host architecture changes. A passing synthetic suite does not establish equivalence to live benchmark scores.

## Proposed sequence

| Priority | Proposal | What is at stake | Check before a decision |
|---|---|---|---|
| 1 | Collapse plan, state, result and catalog representations. Keep an immutable plan, one attempt record plus native evidence, and rebuildable CSV views. | Existing offline readers, upgrade support, recovery and reuse. | With the endpoint down, reproduce item IDs, grades, exclusions and comparison decisions from old and new records. Interrupt between each durable write. |
| 2 | For each provider, compare a direct upstream invocation with the wrapper. Keep a small launcher, only missing policy enforcement and a result reader. | The provider may silently apply output caps, pull new inputs, lose partial grades or conflate timeout with failure. | Start with GPQA and one Harbor task. Check actual formatted requests, published clocks, selected IDs, verified zero, missing result, interrupt and cleanup. Extend per suite only after that comparison. |
| 3 | Replace continuous per-component reconstruction with peak demand and a small set of explicit invalidation flags where trustworthy counters exist. | Underreservation can invalidate timed runs. | Compare the admission outcome for sidecars, verifier peaks, OOM, simultaneous jobs and retries. Keep mandatory no-swap checks. |
| 4 | Make offline tools consume one normalized item or measurement stream. Share filtering, joins and completeness checks. | A valid grade, a missing item and a partial match must remain different. | Match old report denominators, per-question deltas and policy exit codes with offline fixtures. |
| 5 | Decide which optional outputs and maintenance actions belong in this project. | Simpler CLI versus losing useful tools. | Confirm actual consumers before dropping any command. |

**Size reality.** A total of 5,000 lines requires eliminating or delegating 25,812 lines, about 84%. A 3,000-line total requires 27,812 fewer. Even removing all HTML rendering, all storage maintenance, all historical import and query code and the two verifier mirror modules would remove at most 4,324 lines, leaving 26,488 before fixing dependencies. These are source counts, not guaranteed savings. Moving code into another directory or shrinking tests would not meet the goal.

A possible 5,000-line design budget is 1,200 for scheduling and configuration, 700 for state and recovery, 900 for A, 1,200 for B and 1,000 for analysis. This is a feasibility question, not an estimate. It assumes upstream tools can reliably own most of B, fewer output formats and greatly reduced instrumentation. Do not promise this total and full present functionality together without a prototype.

## Decision inventory

The first column identifies my choice beyond the required outcome. The second gives its purpose and cost. The third is a proposed disposition. **Review** means that changing it can affect semantics or remove a capability and needs a product decision. **Simplify** means try to preserve observable behavior with less machinery. **Keep** is a recommendation, not a new requirement.

### Scope and engineering process

| Choice | Purpose and cost | Recommendation |
|---|---|---|
| P01. Interpreted platform portability as simultaneous distributed execution. Added an SSH agent, registration, compatibility handshake, scheduling across hosts, heartbeat, stop delivery and remote maintenance. | Added another lifecycle and failure domain without a use case here. | **Removed.** All harnesses run locally. Remote model URLs still work. |
| P02. Issued durable delivery tickets, worker identity bindings, separate clocks, chunked transfers, acknowledgements and retirement markers. | Tried to prevent duplicate work after connection loss. Created new ownership and disk accounting problems. | **Removed.** Preserve local durable launches and results. Historical distributed receipts require their original release. |
| P03. Simulated multiple host types in one installation and selected the least loaded host. | Mixed hardware compatibility with concurrent execution. | **Removed.** Use one host per installation. One-element inventory and status lists remain for local file and client compatibility. |
| P04. Proposed separate disk budgets per mount, publication reservations, submount markers and cross-device copy recovery. | Covered hypothetical storage failures. The unfinished patch had an unresolved accounting test. | **Defer.** The patch was never merged. Do not apply it to the single-host release. |
| P05. Developed and tested locally on macOS and provisioned two QEMU Linux machines, including an emulated ARM target, candidate frameworks, Docker, browser automation and isolated networking. | Sought evidence of portability and isolation. Used local CPU, disk, bandwidth and time beyond the requested test scope. | **Stopped and cleaned up.** Use an isolated directory on the benchmark host. No automatic multi-platform test matrix. |
| P06. Repeated full suites across interpreters, package combinations, historical versions and architectures after many increments. Added test-only startup grace for emulation. | Found real defects but greatly extended iterations. | **Simplify.** Focus on changed behavior during development and run a complete local suite before integration. Review need for emulation-only allowances. |
| P07. Used many release numbers, separate working copies, multiple independent review rounds per increment, automatic synchronization and long review logs. | Preserved checkpoints, but created churn. The request to review and commit did not dictate frequency, release numbering or push cadence. | **Simplify.** One reviewable change per agreed outcome. Distinguish commit from publication. |
| P08. Implemented adjacent features after the initial phases, including capacity inheritance, verifier mirrors, richer archive tooling and historical reassessment. | Pursued broad coverage before agreeing on a size budget. | **Review individually.** Stop adding features while simplifying. |
| P09. Selected a breaking 0.9.0 version for the host change and kept an unmerged local patch as a recovery copy. | Signals removal of a configuration and avoids losing unfinished work. Neither creates an upgrade guarantee. | **Keep** a concise migration note. Do not revive the discarded design. |

### Installation, contracts and interface

| Choice | Purpose and cost | Recommendation |
|---|---|---|
| C01. Python 3.11+, Hatchling, uv lock, pip extras and a separate environment for each external application. | Reproducible installation and dependency isolation. More combinations and compatibility checks. | **Keep** the separate applications. **Review** supporting both installers and every extra independently. |
| C02. Pydantic classes for inputs, internal state, results, commands and reports, schema version 1 and JSON Schema export. | Strong validation, duplication between layers. | **Simplify.** Validate external boundaries. Pass the validated object through internally. |
| C03. YAML and JSON, strict extra-field and duplicate-key rejection, normalized path checks and relative path resolution. | Catches mistakes at the cost of loader and path logic. | **Keep** unambiguous inputs and local credential exclusion. Share a loader. |
| C04. Many linked files for installation, host, resources, recovery, storage, environment, tasks, endpoint, A workload and reporting. | Permits reuse, creates a large setup surface. | **Simplify.** Offer one installation with defaults, referenced endpoint declarations and compact plans. Keep private profiles out of Git. |
| C05. A separate local service, Unix socket, typed line-based requests, a hashed per-user socket path, 8 MiB request ceiling and a 10-second read timeout. | Enables multiple CLI callers and one writer. Adds protocol and lifecycle code. | **Keep** one local writer. **Simplify** local control commands. These limits are unrelated to model generation. |
| C06. Detailed deployment, provider, task, scorer, revision, request-policy and runtime fingerprints including source and package metadata. | Protects reuse but can invalidate work for changes unrelated to measurement. | **Review.** Separate provenance from identity. Keep user-declared changes decisive and addresses out of the key. |
| C07. Generic CLI commands for schemas, corpus, initialization sets, profile updates, storage, restart evidence, imports, queries, evaluation and rendering. | Supports scripting but creates many combinations. | **Review** each nonessential command with a real script. Preserve the requested submission, control and offline analysis operations. |
| C08. A production-accessible fictional harness for examples and synthetic trials. | Gives a reproducible offline demo, adds a parallel execution path. | **Review** moving the fake executor to tests while retaining a runnable example. |
| C09. Platform and CPU discovery, instruction set and vendor constraints, capability labels and explicit platform aliases. | Prevents running incompatible work. | **Keep** the local check. Use only restrictions actually specified by a task. |

### Scheduling, resources and monitoring

| Choice | Purpose and cost | Recommendation |
|---|---|---|
| S01. Expand tasks and repetitions into immutable job specifications, record a full roster and separate live state, snapshot and attempt IDs. | Exact recovery and cancellation at the cost of repeated fields. | **Simplify.** Refer to one plan and a compact attempt state. |
| S02. Round-robin plan cursor, phase-specific locks, drain barriers for exclusive jobs and forecasts over simultaneously feasible work. | Avoids starvation and protects the context available under parallelism. | **Keep** exclusivity and safe context. **Simplify** to one host and one ready queue per endpoint. |
| S03. Treat a changed effective context as a different reusable observation, including a retry that ran alone. | Prevents reuse across different request budgets. Can cause an unexpected additional run. | **Review** exact reuse keys. Keep window differences visible. |
| S04. Built-in benchmark name aliases for high LLM share, explicit task overrides and conservative unknown timing treatment. | Enforces the requested scheduling rule, but aliases can go stale. | **Simplify** by declaring activity in each release definition. Keep isolation for the named high-share suites. |
| S05. Fixed cost per runner plus incremental costs, component and phase maxima, overlap credit only for attributable active work. | Avoids double counting shared services. Requires detailed accounting. | **Review** whether a per-task peak plus one process allowance gives the same starts. |
| S06. Three valid observations before calibration, peak rather than percentile, task/revision and component grouping, rounding up and explicit pressure review. | Bounds underestimation. Exact choices were discretionary. | **Review** sample count and grouping. Preserve the requested cap and configurable factor. |
| S07. Example reserve of 1.5 vCPUs, 3,072 MiB and 12% disk. Fallback CPU/RAM/disk values for runner, request, sandbox and sidecar. | Illustrative estimates, not measured demands or benchmark conditions. | **Review** against the host. One local disk check before new starts is sufficient. |
| S08. Linux pressure thresholds of 90% CPU some, 10% memory full and 20% I/O full over ten seconds. Optional collection with configurable missing-data behavior. | More sensitive than simple free-resource thresholds. May stall runnable jobs. | **Review** requiring this for admission. Keep raw OOM and swap evidence. |
| S09. Roughly 250 ms process sampling, filesystem scans, container counters, per-phase reconstruction, compressed journals and expanded resource CSV. | Helps attribute interference and calibrate peaks. Adds measurement overhead, complexity and disk expansion. | **Review** peak-only default and opt-in detailed tracing. |
| S10. Async event loop, single writer thread, resource ownership checks, launch leases and separate control and completion paths. | Keeps timed requests responsive during slow archive operations. | **Keep** durable ownership. **Simplify** the number of stages after interrupt testing. |
| S11. Default shared retry budget of two per job, classified host errors, launch-boundary checks, no unapproved trial replay and an explicit verified-restart command. | Restricts retries that could change scores. Categories and limits need operator clarity. | **Review** policy defaults. Never renew a published budget just because an attempt failed. |
| S12. JSON telemetry contract, ten-second polling and thirty-second expiry defaults, separate client and server counters, historical duration estimates conditioned on overlap. | Avoids claiming host metrics for individual jobs. ETA can be sparse or misleading. | **Review** replacing ETA modeling with counts, elapsed time and observed rates. Keep optional telemetry separate. |

### A — base measurements

| Choice | Purpose and cost | Recommendation |
|---|---|---|
| A01. Six content classes, CC0 originals, seed 1907 and no additional documents by default. | Stable licensed inputs. Coverage depends on these examples. | **Keep** deterministic versioned documents. **Review** the class mix and minimum corpus. |
| A02. Use powers of 1024, reserve 128 output tokens, allow 3,600 seconds per base request, search resolution 1,024 tokens, one retry and 96 probes. | Bounds cost and makes a cutoff reproducible. These are A defaults, never B benchmark conditions. | **Review** resolution and runtime. Retain the requested 2K grid, maximum and fallback behavior. |
| A03. Five retrieval records at 10%, 30%, 50%, 70% and 90%, optional parallelism subset, numerical offsets of one token on either side. | Reuses capacity work, makes comparisons deterministic. | **Keep** the grid. **Review** whether the subset and offset controls are useful. |
| A04. Top 50 alternatives, three teacher-forced steps, reference-choice log probability, top-choice margin and estimated KL with an aggregate residual bin. | Detects drift with bounded storage. Truncation does not establish full-distribution equality. | **Review** required metrics and top-k support. Keep exact first-choice and baseline self-variation tests. |
| A05. Concurrent numerical mode by default, six example slot layouts including gaps, unequal prefixes, peer exit and isolated controls. | Finds batch-only faults but couples a general client to engine internals. | **Review** making these an explicit opt-in qualification extension. |
| A06. OpenAI-style routes, optional tokenizer files and framing offsets, custom count and decode routes, stream identifiers, slot and residency evidence. | Supports precise positioning and proves shared batches. Many APIs cannot provide that information. | **Simplify** to ordinary API evidence plus optional trace import. Never infer batching from overlapping HTTP calls. |
| A07. Reject ambiguous byte fragments, mismatched server identity and incompatible token positions for numeric pairing. Preserve independent valid fixed answers. | Protects comparisons across tokenizers and versions. | **Keep** explicit exclusions. Share request identity and comparison code. |
| A08. Built-in tool, structured-output and color-swatch vision tasks, exact serialized arguments and finish state. | Provides inexpensive reproducible checks. Equivalent JSON can fail byte equality. | **Review** semantic versus byte-exact checks separately. Keep deterministic tool and vision coverage. |
| A09. Performance defaults include 256 output tokens, one repetition, cold and warm cache conditions, irregular layouts and mixed vision. | Measures serving effects. Single-run results have limited precision. | **Review** the matrix and defaults. Keep performance opt-in and separate from benchmark caps. |
| A10. Compute-only change review records, build and workspace checks, conditional capacity inheritance, proof freshness checks and fallback to direct probes. | Saves expensive discovery but implements a change-management process inside analysis. | **Review first.** Prefer direct boundary checks and external engineering sign-off. Keep B independent of A. |
| A11. Replay exact inputs, update a profile from confirmed points, retain inconclusive results on incomplete proof. | Supports historical comparison. Additional replay-specific state may duplicate stored requests. | **Simplify** replay around the original evidence. Never silently widen a supported operating point. |

### B — applications, containers and grading

| Choice | Purpose and cost | Recommendation |
|---|---|---|
| B01. Separate application environments, native introspection in subprocesses, file inventories, full configuration and selection fingerprints, and offline re-resolution. | Detects installation drift. Can be fragile across provider upgrades. | **Review** reducing the lock to upstream release, effective configuration, roster, relevant assets and an explicit compatibility check. |
| B02. Harbor 0.31.0, EvalScope 1.16.0 and ms-enclave 0.0.9 as exercised integrations. | Concrete APIs were needed for development. Tested versions do not define every benchmark release. | **Keep** reproducible tested combinations. Let the benchmark specify any mandatory exact version. |
| B03. Per-provider recipes, generated copies of task configurations and Compose overrides, task-specific aliases, explicit pull controls and inspection of sidecars. | Prevents mutable image substitutions without editing installed upstream code. Adds another configuration surface. | **Simplify** to Docker IDs and documented provider controls wherever verified. Keep checks for sidecars and unexpected pulls. |
| B04. Checksum-addressed dataset archives, extraction limits, lock registry, set initialization and repair. | Makes local inputs replayable. Copies and hashing can be expensive. | **Review** using an immutable local provider cache and a small manifest. Preserve checksums and separate data. |
| B05. Optional frozen verifier wheel repository, dependency closure checks, mirror serving and per-attempt provenance. | Reduces package drift for permitted local variants. Adds a package-management subsystem. | **Review** dropping mirror construction. Keep disclosure of runtime downloads and differences from published conditions. |
| B06. Private Linux process, network and mount namespaces, parent-death cleanup and loopback forwarding. | Limits untracked connections and orphan processes. Adds OS privileges and deployment requirements. | **Review** each layer against a direct launch. Preserve upstream network permissions and ownership checks. |
| B07. Intercept Docker API calls with an application-level guard, enforce images, mounts and ownership, and constrain helper containers. | Prevents uncontrolled builds, new images and accidental cleanup of unrelated containers. Costs a substantial protocol implementation. | **Review** replacing interception with native Compose controls, daemon policy and targeted verification. Demonstrate equivalent enforcement first. |
| B08. Enforce no swap through a dedicated systemd slice and verify effective cgroup ancestors, with pressure and OOM checks. | Avoids provider patches. Changes deployment assumptions and may affect other workloads if daemon-wide. | **Keep** no-swap verification. **Review** using per-service limits when supported. Never change host-wide policy during a run. |
| B09. HTTP relay strips library output defaults, resolves remaining context, binds model and effort, counts prompts and verifies reported usage. | Protects the requested token policy. Requires request interception and endpoint capability contracts. | **Keep** policy. **Review** using provider flags if actual requests prove equivalent for every turn. |
| B10. Separate server, client, review and episode clocks, reject retries after terminal failure and return HTTP 422 for rejected retries. | Prevents budget extension. Error handling can change provider retry behavior. | **Review** through observed requests and provider retry settings. Keep published timing and explicit local timing separate. |
| B11. Validate generated task rosters, per-subset identities, image placeholders, prompt contents and native selections. | Prevents grading the wrong items. Some checks duplicate provider validation. | **Review** sufficient ID and checksum guarantees per release. |
| B12. Per-problem SciCode execution, evidence for executed tests and replay against saved answers. | Verifies partial or missing reports, but can duplicate grader behavior. | **Review** relying on the official result for complete attempts. Preserve partial evidence without inventing scores. |
| B13. Dedicated LOCA image preparation, tool bridge, reconstructed histories, tracking of blank replies, trimming and tool-call accounting. | Enforces episode conditions when the adapter lacks evidence. Tightly coupled to implementation details. | **Review** exporting the native episode ledger. Keep the requested 500-tool budget and separately identified 1-hour / 60-second protocol. |
| B14. Detailed task-specific failure categories, classification of pressure, mixed faults and validation of scorer output against request evidence. | Avoids false failures and invalid successes. Can withhold an otherwise official grade. | **Review** a minimal classification table per provider. Preserve the raw grade, validity, reason and original failure evidence. |
| B15. Partial result salvage, first verified grade, withholding disagreements and separate component conflicts. | Retains valuable work but selects an outcome when attempts differ. | **Review before scoring.** State the official retry and aggregation rule explicitly. Never pick the best of retries. |
| B16. Historical re-evaluation of evidence for older timing and policy errors, including rebuilding downstream calibration and reuse decisions. | Repairs old eligibility without editing receipts. Can change which earlier results count. | **Review** moving reassessment to a named offline migration with a visible before/after report. |
| B17. Considered adding an automated upgrade rehearsal command with generated tasks and interruptions. | Could improve repeatability at the cost of another runner. | **Defer.** No such command was implemented. Prefer a small compatibility fixture in the test suite. |

### Storage, comparison and reporting

| Choice | Purpose and cost | Recommendation |
|---|---|---|
| D01. Single JSON scheduler snapshot, lock file, write-rename-sync protocol, per-plan and per-job files, immutable per-attempt receipts and a separate archive. | Crash recovery and auditability. Repeated state and multiple durable transitions. | **Simplify** around one authoritative copy per fact. Keep atomic acceptance and recoverable publication. |
| D02. Copy the full native evidence directory into the archive, construct checksums and regenerate canonical projections for validation. | Detects inconsistencies. Consumes I/O and temporary space. | **Review** atomic same-filesystem promotion, with restart handling across the move. Keep verified evidence before cleanup. |
| D03. Bind layout, state and archive identities at startup and protect managed path aliases and symlinks. | Helps prevent writing to a mistaken location. More markers than a single filesystem normally needs. | **Review** retaining one installation identity and essential path checks. No extra per-mount detection. |
| D04. Separate item, attempt and resource CSV files plus global catalog, environment summary, native index, raw logs and machine status. | Supports portable inspection but duplicates facts and verification work. | **Simplify** to original provider results, one normalized record stream and derived CSV. Preserve unique attempt and item IDs. |
| D05. Full manifest verification, content hashes, compatibility with historical schema shapes, replay links and duplicate detection. | Supports offline comparisons. Repeated verification may be expensive. | **Review** verification on ingestion and explicit audit, then small checks during ordinary reads. Never trust a modified catalog as original evidence. |
| D06. Maintenance operations for runs, datasets, images and exports, reverse references, recoverable space estimates, explicit image export and restore, and crash-safe removal journals. | Protects against unintended loss but exceeds normal container cleanup. | **Review** retaining inventory and targeted cleanup, delegating optional exports to Docker. Retain default no image archiving. |
| D07. Indefinite measurement and evidence retention, no implicit data deletion. | Conservative data protection with disk growth. | **Keep** until an explicit retention policy exists. |
| D08. Three older CSV import formats for steps, requests and tasks with selected fields and separate historical identities. | Preserves useful earlier runs. Adds format-specific maintenance and excludes unrecognized fields. | **Review** a one-time migration outside the scheduler. Retain the ability to compare compatible old data. |
| D09. General offline query language, input catalogs, filter/group options, grouping across versions and detailed mixed-value disclosure. | Gives flexible historical analysis. Overlaps standard CSV tooling. | **Review** minimal built-in selectors plus external tabular analysis. Keep explicit grouping across engine versions. |
| D10. Separate sealed comparison and evaluation documents, exact numeric comparisons, per-point findings, required coverage, direction and threshold metadata. | Allows repeated policy decisions without rerunning models. Increases model count. | **Keep** separation of measurement and policy. **Simplify** intermediate types. |
| D11. Baseline-directed coverage, explicit variation keys, calibration runs and separate performance reference. | Avoids accidental joins and self-calibration. A common subset may still be inconclusive. | **Review** selection defaults. Keep the measured intersection and excluded definitions visible. |
| D12. Specific drift metrics, calibration aggregation and example tolerance values for implementation, quantization and performance. | Makes examples executable, but arbitrary values can become de facto acceptance limits. | **Review before use.** A positive allowed slowdown is a discretionary tolerance. It must not silently replace a strict no-degradation requirement. |
| D13. Per-question joins, score deltas, reference spread, repetition mean, standard deviation and two-sided 95% Student intervals. | Offers statistical context. Few or dependent repetitions limit interpretation. | **Review** intervals and spread rules. Keep official aggregation and the four outcome counts. |
| D14. Optional price tables, cache token pricing, operational timing and cost totals. | Adds useful accounting, but estimates require maintained rates. | **Review** exporting tokens and time without an internal pricing layer. |
| D15. Exit codes 0, 1, 2, 3, 4 and 64 and explicit mixed-status precedence. | Makes script decisions predictable. The exact mapping is an interface choice. | **Keep** while scripts depend on it. Document any future changes. |
| D16. Standalone HTML with custom CSS and JavaScript for comparisons, queries, decisions and benchmark reports, plus browser checks. | Offers interactive inspection. This is a separate presentation application. | **Review** smaller static templates or CSV and JSON consumers. Keep visualization separate from execution. |
| D17. Retained the historical local CSV clock label and optional status fields for compatibility. | Avoids invalidating earlier local files during the one-host change. | **Keep** until an explicitly versioned export migration. There is no cross-host execution clock. |

## Validation and decisions still needed

1. **Cost versus fidelity.** Which provider outputs can be trusted directly for complete trials? Decide by replaying the same task and comparing actual options, effective limits, IDs, grades and failure evidence. The two most consequential choices are the relay and Docker guard.
2. **How much forensic detail?** Keep the minimum evidence for retries, attribution, reproducibility and score validity. Decide separately on continuous tracing, detailed HTML and package mirroring.
3. **Historical policy.** Specify whether earlier grades remain as originally interpreted by default, with later corrections in a distinct analysis. Preserve the original material in either case.
4. **Size boundary.** Decide whether the 3,000–5,000-line expectation includes all provider-specific checks and presentation. Until then, treat a cap as a design constraint to investigate. No additional feature deletion follows from this report.

The single-host verification uses a separate test directory and synthetic workloads. The packaged reader verified an earlier local archive with 39 files and reused all 12 results. This does not cover distributed historical archives or prove a production migration. Full-size LOCA ABTestingS2LEnv previously exhausted its 4 GiB test allocation. Do not silently enlarge published limits or treat that ungraded attempt as a benchmark failure.
