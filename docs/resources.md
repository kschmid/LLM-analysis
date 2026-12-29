# Worker capacity and resource evidence

Use [the example policy](../examples/resources.yaml) as a starting point for the [worker inventory](../examples/workers.yaml). Configure headroom for the machine that runs the clients and sandboxes. The declared endpoint and [timed task rules](core.md#endpoint-sharing) independently bound concurrency.

## Admission

For each phase the scheduler adds the resources of simultaneously active components. It takes the largest phase total for each resource. This includes any persistent agent and sidecars while a separate verifier is running. Each external application process gets its own runner allowance and staging space. Runners shared within a plan entry pay the fixed cost once per worker.

1. Reserve published limits or conservative estimates until the component has enough valid observations of the same task and revision. The default is three. A valid zero counts. Changing inference endpoint alone keeps that history.
2. With reliable observations, use `measurement_factor` times the highest peak, capped at the binding maximum. Round up to a whole MiB or 0.001 vCPU. A 2 vCPU peak under a 4 vCPU limit reserves 2.6 vCPUs at the default factor of 1.3. Required minima and dedicated capacity still apply. The actual container limit stays at 4.
3. Check both reservations and measured free resources against headroom before dispatch. Credit only overlapping use that can be attributed to an active attempt on this worker. Cap the credit at its own reservation. A result from an earlier attempt cannot offset a retry. The worker checks free space and RAM before and after each attribution scan and uses the higher consumption. Missing attribution can reduce utilization.
4. Defer new starts during excessive pressure or missing required telemetry. Enforce the same checks on a remote worker before it accepts a dispatch. An existing job keeps its time and tool budgets.

On Linux, `pressure` uses the kernel's [pressure stall information](https://docs.kernel.org/accounting/psi.html) at `/proc/pressure`. The following ten-second average thresholds are configurable scheduler defaults. They apply at or above the specified value.

| Policy key | Default | What the worker observes |
| --- | ---: | --- |
| `cpu_some_percent` | 90 | At least one task waiting for CPU |
| `memory_full_percent` | 10 | All non-idle tasks stalled on memory |
| `io_full_percent` | 20 | All non-idle tasks stalled on I/O |

Set a threshold to `null` to disable that check. `require_metrics` defaults to false. With true an unavailable enabled gauge blocks admission. Inspect `workers[].pressure_report` in `llm-analysis status --json` for values, missing gauges and triggered thresholds. The offline fixture simulates capacity.

## Evidence for a native attempt

```sh
llm-analysis verify local/archive/RUN_ID
python - local/archive/RUN_ID <<'PY'
import csv, sys
from pathlib import Path
with (Path(sys.argv[1]) / "resources.csv").open(newline="") as stream:
    for row in csv.DictReader(stream):
        if row.get("record_kind") in {"sizing", "gap"}:
            print(*(row[k] for k in ("attempt_id", "phase", "component",
                                      "coverage", "eligible", "impaired")))
PY
```

The scheduler stores the reservation and its basis under `active.claim.sizing` in each `attempts/ATTEMPT_ID.json`. `resources.csv` ties the attempt to the worker, the reservation at dispatch, observed concurrency and time series. Blank measurements are unavailable. A numeric zero was observed.

| `record_kind` | Interpretation |
| --- | --- |
| `reservation` | Attempt with no component sizing measurements |
| `sizing` | Per-component observations, coverage, eligible metrics and impairments |
| `sample` | Timestamped reading for one source. `cpu_phase` and, for overlapping demand, `cpu_also_in` identify the phases covered by the CPU interval |
| `phase_peak` | Largest sampled values per phase, source and instance. Columns can peak at different times. The timestamp is the end of the last observation in that group |
| `gap` | An interrupted journal, failed or missing monitor, or work in a shared process that cannot be attributed to one job |

`worker_jobs_at_start` and `endpoint_streams_at_start` describe the dispatch decision. `worker_jobs` and `worker_endpoint_jobs` count executing jobs visible to this worker at the sample. The latter can omit peer activity on other machines. A recovered attempt may lack live counts.

The worker keeps the raw logs and a compressed projection in `native/JOB/ATTEMPT/`. The worker transfers the sealed evidence with the result. Verification reconstructs the resource table from the committed receipts and sample journals. Older published archives keep the original columns.

## Reading the counters

- **Applications**. Sample the supervisor and descendants roughly every 250 ms, recording CPU time, resident memory, private memory where available and reported I/O. If the process tree changes during collection the reading is unavailable. Shared worker preparation and collection have no separate process-tree attribution. Their costs keep the fixed estimate.
- **Containers**. The [Linux cgroup v2 counters](https://docs.kernel.org/admin-guide/cgroup-v2.html) describe charged memory, the kernel charge peak, swap, OOM events, CPU consumption, throttling and I/O. Summed process RSS can count shared pages more than once. Only the cgroup charge peak can calibrate container RAM. The lifetime upper bound applies to each overlapping phase.
- **Disk**. Scan allocated blocks under the trial and staging directories during execution, after setup and after any grading replay. Deduplicate hard links and skip symlinks. Partial scans give lower bounds. Live admission credits only stable single-link files on the worker filesystem, matching device, inode, change time and size in complete scans on both sides of a host reading. An observation cannot guarantee the absence of future bursts. [Docker inspection](https://docs.docker.com/reference/cli/docker/inspect/) exposes writable layer size separately. Shared images, external volumes and device traffic are excluded from that figure. Disk measurements cannot reduce the configured estimate.
- **Concurrent demand**. Each interval contributes to every phase it overlaps. An interval ending exactly at verification belongs to the preceding phase. An early verifier startup also puts concurrent agent activity into the verifier budget. The worker samples CPU inside the same host interval and credits only matching live processes or cgroups. Memory overlap uses private process memory and fresh anonymous cgroup usage.

A reduction requires a valid result, consistent container identity and clocks, at least four readings, no sampling gap over a second and a final live reading within 750 ms of the verified Docker stop time. CPU needs four intervals in the phase, at least three with activity, at least 750 ms in total and no interval above 750 ms. A falling memory peak, a peak below the charge, or missing event counters rules out memory calibration. Sparse evidence restores conservative sizing. Earlier native estimates without this coverage are ignored.

OOM, swap or throttling invalidate the affected metric. A task without a binding maximum then needs a [reviewed estimate](core.md#operating-notes-from-the-first-review). Pressure observations alone never change an official grade. An unverified mandatory sandbox policy or a container OOM can leave an attempt ungraded for investigation. Preserve the underlying logs.
