# B · Established benchmarking

Part of [LLM Analysis](LLM-ANALYSIS.md). See the [acknowledgements](../ACKNOWLEDGMENTS.md) for upstream projects.

## 1. Benchmark integration

**Run the upstream benchmark application as a separate process.** Install each application and its dependencies in an isolated environment. Use documented commands, configuration and result formats. Keep the application responsible for task execution and native scoring. Avoid importing private classes, replacing methods at runtime or editing installed files.

| Component | Responsibility |
|---|---|
| Shared scheduler | Accept explicit assignments. Reserve host resources and an eligible replica before launch. Keep a multi-turn trial on one endpoint. |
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

Intersect the plan's permitted workers with verified capabilities before reserving resources. Record the selected worker and evidence for the match. If no worker qualifies, report the unmet requirements and leave the unit unscored. Continue independent work. Never silently enable emulation or relax the protocol.

Test the [example plan](../examples/plan.yaml) with both workers, then with only worker-a. Expect worker-b in the first case and an explicit architecture mismatch in the second. Removing the architecture constraint in a synthetic control should make both workers eligible.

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

The execution plan references this definition and selects work for a run. Keep endpoint assignments, scheduling and draw selection separate from the reusable definition. Preserve any repetition or sampling rules mandated by the protocol.
