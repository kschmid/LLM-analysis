# Progress and monitoring

```sh
llm-analysis status
llm-analysis status PLAN_ID --watch
llm-analysis status JOB_ID --json
llm-analysis status PLAN_ID --watch --json
```

The [overviews and filters](../architecture/B-ESTABLISHED-BENCHMARKING.md#9-monitoring-and-progress-reporting) use the same versioned snapshot for measurements and benchmarks. Each refresh prints one object on a single line with `--json`. A targeted watcher stops when the job or plan reaches a terminal state. Closing a watcher leaves the plan running. To inspect a completed run offline, keep its original directory name under the configured archive and supply the plan or job ID. Offline status verifies the archive first.

## Reading the snapshot

- `endpoints` shows which plan owns each endpoint, including a paused plan. `remaining` counts pending, blocked and running jobs. An incomplete, cancelled or completed job has no work in progress. A valid zero counts as completed. Retries stay within the same job and repetition.
- `by_repetition` gives separate counts for each benchmark and repetition. `blockers` distinguishes a full endpoint or worker from missing images, incompatible workers, uncertain ownership and other obstacles. Inspect `items` in a plan snapshot for individual attempts and interruptions.
- The active job shows the worker, attempt, current phase, elapsed time since dispatch, last activity and available log and evidence paths. Preview, live status and archived job detail retain `requested_parallelism` and effective `parallelism`. The task timeout and current request timeout have different scopes. `request_timeout_kind` gives the known origin of the request deadline. Preparation and collection can extend the elapsed time beyond a native task deadline. A quiet log or an old sample cannot confirm a stall.
- `workers` reports configured capacity, headroom, measured host use, use charged within the configured ceiling, reservations and capacity available after headroom. Reservations already reflected in measured managed use are counted once. Status reads the latest scheduler sample. Polling status does not take extra CPU samples. CPU is in virtual cores, RAM and disk in MiB. The [resource guide](resources.md) explains the pressure thresholds and missing gauges in `pressure_report`.
- `incidents` preserves diagnostic endpoint interruptions, resolution and any required intervention. A resolution cannot add a grade. An incomplete job may need attention even after its incident is resolved.
- `eta.remaining_seconds_range` estimates time for the work still in progress. At least two successful measurements of each remaining task must match the declared measurement identity, effective context and observed concurrent stream count. The estimator reconstructs overlapping attempt intervals within each plan. An attempt contributes at its peak concurrency only when it spent more than half of its elapsed time there. A partially overlapping attempt never counts as a solo observation. Valid zeroes qualify. Reuse and interrupted attempts add no time sample. The estimate assumes current concurrency continues. It uses the observed minimum and maximum durations after subtracting elapsed time, distributing pending jobs over the observed slots. Where available, current completions per busy wall second widen the range. Overlapping successful intervals count once. This is a descriptive range with a timestamp and basis, without any confidence guarantee. Insufficient history, changed concurrency, a pause, an unresolved blocker or an attempt that has exceeded the historical range can leave the estimate unknown.

## Endpoint metrics

An [endpoint without a monitoring section](../examples/minimal-endpoint.yaml) needs no additional service. For an endpoint with a read-only metrics URL, use the [hosted example](../examples/hosted.yaml). The `json-v1` adapter makes an HTTP GET at the configured interval while the production scheduler is running. It never sends inference traffic. Previews and offline fixture installations skip monitoring. Metrics use their own optional bearer credential, from a private file or environment variable. Redirects are disabled.

The metrics provider returns a JSON object no larger than 64 KiB. Use `llm-analysis schema endpoint-reading` for field types. Include a timezone in `sampled_at`. An example reading follows.

```json
{
  "schema_version": 1,
  "sampled_at": "2026-01-01T10:05:55Z",
  "active_requests": 1,
  "output_tokens_per_second": 0,
  "window_seconds": 10,
  "context_tokens": 4096,
  "context_capacity_tokens": 16384
}
```

All metric fields are optional. A rate requires its measurement window. A utilization fraction requires observed occupancy and the corresponding real capacity. Neither context length nor configured parallelism alone gives that capacity. Missing, unsupported and stale values appear as `null` with a reason. Measured zeroes stay zero. On a failed read the last fresh sample remains visible until its own timestamp reaches `stale_after_seconds`. The latest poll error is reported separately. A failure to collect metrics has no effect on dispatch, scoring or endpoint incidents.

The [snapshot excerpt](../examples/status.json) illustrates the distinction between `telemetry` for the entire endpoint and `client` for one attempt. The client counts in-flight model requests and divides completed output tokens by wall time since the first inference request, including any tool time in that window. Missing completion usage leaves the rate unknown. These observations cannot establish endpoint-wide utilization.
