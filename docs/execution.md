# Running prepared benchmarks on Linux

This example submits the synthetic question from the [preparation guide](initialization.md). Keep the same storage root and the same external application environment. The scheduler uses that worker's actual CPU architecture. CPU-only Harbor tasks require the Docker capability. A host EvalScope question does not require Docker.

## Connect a deployment

Copy the examples, then edit the private copies. Set the worker ceilings within the actual resources available to the process. Set the endpoint, model, declared deployment, supported context points and reasoning effort. Add credentials only to local configuration. The fictional endpoint in the example cannot serve a request.

```sh
cp examples/prepared-worker.yaml local/workers.yaml
cp examples/resources.yaml examples/storage.yaml examples/recovery.yaml local/
cp examples/prepared-endpoint.yaml local/profile.yaml
cat > local/installation.yaml <<'EOF'
inventory: workers.yaml
endpoints: [profile.yaml]
prepared:
  - {lock: choice.json, venv: evalscope}
EOF
llm-analysis validate installation local/installation.yaml
llm-analysis --root local submit examples/prepared-plan.yaml --endpoint sample
```

An offline preview inspects the installed framework and local artifacts in temporary storage. It never submits a job, contacts a model, pulls images or downloads a dataset. A preview through the scheduler uses the worker's most recent qualification and current reservations. Resolve missing dependencies with `init` before starting the scheduler.

```sh
llm-analysis --root local serve
```

In another shell, run the following commands. Use `--rerun` to request a new observation explicitly. The [core guide](core.md) covers pause, cancel, resume, shutdown and global drain.

```sh
llm-analysis --root local submit examples/prepared-plan.yaml --endpoint sample --apply --wait
llm-analysis --root local status --json
llm-analysis --root local shutdown
```

Add other locks to `prepared` and select their benchmark names in the plan. For Harbor, use the task names from initialization. A lock resolved with the reference agent measures the test environment only. Keep its results separate from model results. Do not mix offline fixtures and real applications in a single installation.

## Request policy

The application runs inside a private process and network namespace. The installed framework receives only a local placeholder key. Its loopback relay forwards requests to the declared endpoint. Use a configured count route for the rendered prompt, including tools, images and prior messages. The route must report `prompt_tokens` or `count`. The relay verifies the count against actual inference usage. Where the server is known to grant all remaining context when the output field is absent, use `omitted_output: uses_remaining_context` instead of a count route. That mode still requires usage records and cannot enforce a published output budget.

For each request, the relay removes framework token defaults. It sets the applicable output allowance from remaining context, the actual endpoint ceiling and any sourced published limits. The relay sends the selected reasoning effort explicitly on supporting endpoints. It retains request settings, response packets, usage, elapsed time, stop reason and the limiting conditions in `requests/`. A mismatched count, unsupported hidden control or unexplained truncation prevents acceptance. A missing verdict never receives an inferred zero.

Omitting a revision on a published token limit binds that limit to the benchmark definition's revision when a new plan is resolved. Include an explicit revision when a separate release defines the budget. The scheduler checks a cumulative budget against the selected native unit. A different unit with multiple samples can still require a separate integration.

### Request deadlines

Use `request_timeout_seconds` only to represent a real deadline. Add `request_timeout_policy` to specify its origin. The [local timing example](../examples/timed-benchmark.yaml) and the [LOCA client](../examples/loca-recipe.yaml) show two different cases. For a published deadline, supply the URL and revision of the actual rule. This fictional example shows the syntax.

```yaml
request_timeout_seconds: 90
request_timeout_policy:
  kind: published
  source: https://benchmark.example.invalid/rules
  revision: sample-1
```

An explicit timeout without a policy defaults to `local`. A clock provided by the installed framework defaults to `framework`. LOCA's original 60-second client deadline always belongs to the framework. Review, episode and sandbox clocks keep their own scopes. A relay deadline covers the formatted count and the model request together. If it expires, the journal gives the origin and seconds. A published expiry is a `published_limit`. A local or framework expiry is an `infrastructure_failure`. Neither creates an endpoint outage or an automatic retry. An official timeout grade requires the benchmark's own grading evidence.

On a timed-out stream the journal keeps the status, safe packets, time to first token and model latency observed so far. Usage remains unknown until the server supplies counts. Even a recorded usage packet cannot certify a response interrupted by the deadline. Recovery compares each successful call with the original duration, scope, source and revision. A mismatch prevents aggregate reuse while preserving other independently verified items. If a client retries after a terminal relay error, it receives HTTP 422. The journal marks the rejected call with `relay_rejection` and `client_status`. It adds no model time or tokens. The original error and measured time remain visible. The journal keeps the original native verdict. The item report identifies the affected request and shows `request_deadline_mismatch` even when another item in that batch failed for a different reason.

Use `timeouts.request_policy.kind` in catalog queries. Earlier records retain unknown origins when that distinction was unavailable. New native request deadlines include the scope `relay_request`, the origin and seconds in the measurement identity. A prior client-only clock cannot satisfy a new relay deadline. Finish older active runs with the original installation or explicitly cancel and resubmit them when the scheduler reports `configuration_changed`.

## Isolation and cleanup

Linux must permit unprivileged user, PID, mount and network namespaces and have `unshare`, `ip` and `/proc`. Check the namespace facilities on the worker with `unshare -Urnpf --kill-child=KILL --mount-proc -- true`. Use a trusted worker and trusted external applications. The controls verify benchmark conditions within that machine boundary.

For all containers follow the [no-swap instructions](../architecture/B-ESTABLISHED-BENCHMARKING.md#enforcing-a-no-swap-policy-for-benchmark-containers) and start the dedicated slice at boot. No host configuration changes are made by the application. The per-attempt Docker socket verifies images, effective limits, mounts, ownership and network membership. It rejects pulls, builds and shared writable environments. A restricted service must share the initialized egress helper's network and retain the resolved phase policy. Public agents and verifiers retain their published access. Downloads made inside them may change. The archive marks unobserved dependency resolution as unknown. A [frozen verifier snapshot](mirrors.md) is available for compatible local protocols. See `environment.json` for each native attempt's network decisions, dependency observations and evidence path.

Each native invocation needs a fresh working tree. Admission reserves the framework process cost for each invocation and the full packed dataset size as a conservative staging estimate. The isolated application owns its task timers. A scheduled attempt retains its reservation during collection, verification and disposal. On interruption the process supervisor terminates descendants. Before launch the supervisor records the attempt ID, inode and a hash of the random token held in the lock file. An active, missing or replaced lock on an unsealed launch blocks another start. A pre-upgrade launch with an application log still requires its original plain lock. A disposed trial can recover from a verified outcome. Startup checks owned containers, preserves native files and verifies completed outcomes before releasing disposable resources. Cleanup errors leave a recoverable reservation. Never delete the state directory or run a global Docker prune as part of recovery.

## Reading the evidence

- `results.csv` records individual items, including retries, valid zeros and references to prior observations. `attempts.csv` records the batch verdict and token totals once per attempt. See [the table definitions](storage.md#read-results-and-attempts) for older runs.
- `native/JOB/ATTEMPT/` contains the external application's output, a verified initialization manifest, bound settings, request journal and normalized index. For a single-turn EvalScope task, the adapter checks sample IDs, prepared inputs, targets and attributable requests before importing the official report. A Harbor grade requires its own trial identity and valid native reward. A missing aggregate stays unavailable.
- `resources.csv` records [reservations, timed samples, peaks and gaps](resources.md) for the application, containers and trial files. `containers/` contains the raw cgroup series, including the enforcing ancestor and the child's own swap limit. OOM events invalidate memory calibration.
- Use `llm-analysis verify local/archive/RUN_ID` before moving evidence or comparing it. The data directory can contain prompts, user content and outputs. Protect it as private application data.

## Evidence at completion and restart

A completion needs an attributable answer and a recognized stop. An unexplained truncation, conflicting stop reasons or an aborted response cannot supply a grade. A reported length stop needs evidence that the actual allowance was exhausted. LOCA can discard a response only under its own retry protocol. A binary Harbor reward must be zero or one. A fractional grade must lie between zero and one.

Collection distinguishes an absent verdict from a read failure. A temporary read error holds the trial and its evidence for recovery. Once the files are readable, the scheduler can finish grading without repeating model requests. Only an attempt that used the endpoint can establish a successful run there. An oracle trial does not resolve an endpoint incident.

When upgrading, the scheduler rechecks older decisions in unpublished plans, including references to previous runs. A rejected completion stays under review and cannot trigger an automatic rerun. The earlier receipt and any published archive remain unchanged. The scheduler rebuilds affected resource estimates from verified observations, keeps pressure holds and rechecks incident resolution on the original endpoint. Archived reports can therefore differ from a historical CSV. See [how to interpret an earlier grade](benchmark-reports.md#earlier-grades).

### Interruption and retry

A committed immediate pause or cancellation interrupts the current attempt. A graceful request lets it finish. If the scheduler or worker fails in the meantime, the saved pause or cancellation still applies. Before releasing the reservation, recovery checks the process lease, captures owned output and verifies any existing grade. An interrupted application without a result records `scheduler_interrupted`. Unexpected cancellation of a runner holds the reservation until ownership is clear. The job reports `reconciling` during this interval. A pause cannot restore a spent tool or output budget, override an expired deadline or make a disputed request eligible for another attempt. The original wire records and native verdict stay available for inspection.

A temporary host error such as a full disk or process limit before application launch records `prestart_resource_failure`, the operating system error code and the observed phase in `end.json`. The next admission must pass the same resource checks. A failure after launch retains its phase and cannot trigger a prelaunch retry. A changed installation requires fresh verification. Failure to preserve evidence leaves the attempt pending for reconciliation.

The benchmark rules and the remaining retry count apply to every eligible retry. Harbor requires specific evidence of an eligible pre-agent failure. A missing official aggregate with all item grades verified stays under review even after an immediate pause. If a distinct transport failure leaves a gap in an indivisible batch, a permitted retry retains the earlier item grades and records any disagreements. Neither a pause nor a service failure grants a new clock after an observed deadline or additional tokens or tools after exhaustion. The last response can consume a published budget even when the application never requests another turn. A direct LOCA answer at exactly 500 counted calls stays legal. A Harbor agent time or turn limit without a verified reward remains ungraded.

## EvalScope grading

For single-turn tasks, initialization fingerprints each prepared example including the media and grading metadata. During execution the importer matches the rendered question and answer with one wire request, model prediction and review. For MeasureBench, the target is empty. The importer checks the instrument evaluator and ranges in the metadata, and maps the item field `acc` to the report's `accuracy`. The other native metrics stay available in the evidence.

SciCode-Verified uses the installed adapter's official prompt sequence and its two-environment verifier. Each problem runs through the upstream application. Each scored step gets at most 1,800 seconds per environment. The second runs if the first fails. On completion the adapter renders the same sequence again from saved answers with no model or grader traffic, including any inserted reference steps. The importer verifies prompt order, request evidence and native verdicts. A missing verifier result cannot count as a failed solution. The archive retains the official problem pass rate and the separate step pass rate. Only generated steps enter the latter denominator.

Unsupported selections and modes need an explicit integration before their scores can be accepted.

Each SciCode verification script has to match both the upload and execution recorded by the Docker guard. Each problem runs in its own verifier. If a scheduler restart interrupts collection, the runner recreates missing prompt checks from the locked dataset, unmodified adapter and saved predictions. It makes no new model calls to finish collecting a grade.

In a partial EvalScope run, `results.csv` can retain individual verified grades, including zero, when a later request failed. The job still has no aggregate score or reusable completion. An incomplete, disputed or truncated sample stays ungraded. Archive verification covers the original native files including any partial final lines.

## LOCA episodes

[Initialize the local export](initialization.md#loca-preparation) first. The runner gives each task and seed its own offline agent container. It uses the official EvalScope harness and LOCA ReAct client. The read-only relay directory contains the local socket and the loopback bridge. Only the scheduler has access to the actual endpoint credential.

The standard timing protocol is 3,600 seconds per episode and 60 seconds per request. A different episode duration needs a reason in `changes.timing` and its own comparison group. This client enforces 60 seconds per request. Historical runs using an extended request timeout retain their original identities. The required 500-tool budget applies under both protocols. A zero output reserve in the ReAct history trimmer is removed by the relay. The endpoint receives the remaining formatted context allowance subject to its declared output ceiling or the explicitly verified omission behavior.

Before contacting the model, the relay checks that each enabled tool server supplied functions. It verifies a stable catalog throughout the episode. The budget guard forwards the executable prefix up to call 500, saves the complete original response and records withheld calls. A claim within the allowed prefix can receive its native grade. A normal final answer remains possible after exact exhaustion. An additional executable call or a further request following an overflowing batch ends the attempt without a fabricated answer or score. Unknown functions and unparseable arguments consume no tool action under this wrapper.

The runner preserves the native configuration, evaluation, trajectory and summary before releasing the container. It checks the commands, seed, messages, tool results, usage, history trims, model answer and native accuracy and steps. The installed model-message converter interprets saved answers again with networking disabled. Missing tools, conflicting grades and unverifiable episodes cannot become reusable scores.

For LOCA, the archive additionally retains the ReAct configuration, task map, token statistics, combined trajectories and environment log when present. The relay preserves native retries after a blank answer or an explicit length limit. A discarded response contributes to token usage. Only calls accepted by the client consume the tool budget. An authenticated harness deadline, a setup failure or a lost MCP service invalidates the episode. The local episode deadline gives an ungraded `episode_timeout`, separate from a published scored timeout. A container memory kill stops an affected LOCA run and leaves the evidence under review.
