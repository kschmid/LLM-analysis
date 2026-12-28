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

## Isolation and cleanup

Linux must permit unprivileged user, PID, mount and network namespaces and have `unshare`, `ip` and `/proc`. Check the namespace facilities on the worker with `unshare -Urnpf --kill-child=KILL --mount-proc -- true`. Use a trusted worker and trusted external applications. The controls verify benchmark conditions within that machine boundary.

For Harbor follow the [no-swap instructions](../architecture/B-ESTABLISHED-BENCHMARKING.md#enforcing-a-no-swap-policy-for-benchmark-containers) and start the dedicated slice at boot. No host configuration changes are made by the application. The per-attempt Docker socket verifies images, effective limits, mounts, ownership and network membership. It rejects pulls, builds and shared writable environments. A restricted service must share the initialized egress helper's network and retain the resolved phase policy. Public agents and verifiers retain their published access. Downloads made inside them may change. The archive marks unobserved dependency resolution as unknown.

Each native invocation needs a fresh working tree. Admission reserves the framework process cost for each invocation and the full packed dataset size as a conservative staging estimate. The isolated application owns its task timers. A scheduled attempt retains its reservation during collection, verification and disposal. On interruption the process supervisor terminates descendants. A surviving lease blocks another start. Startup checks owned containers, preserves native files and verifies completed outcomes before releasing disposable resources. Cleanup errors leave a recoverable reservation. Never delete the state directory or run a global Docker prune as part of recovery.

## Reading the evidence

- `results.csv` records scheduled attempts, including retries, valid zeros and references to prior observations. `items.csv` records native samples on attempts with an initialization record. A reused job links to its source run instead of generating extra sample observations.
- `native/JOB/ATTEMPT/` contains the external application's output, a verified initialization manifest, bound settings, request journal and normalized index. For a single-turn EvalScope task, the adapter checks sample IDs, prepared inputs, targets and attributable requests before importing the official report. A Harbor grade requires its own trial identity and valid native reward. A missing aggregate stays unavailable.
- `resources.csv` records component observations for attributable container measurements. `containers/` contains the raw cgroup series, including the enforcing ancestor and the child's own swap limit. OOM events invalidate memory calibration.
- Use `llm-analysis verify local/archive/RUN_ID` before moving evidence or comparing it. The data directory can contain prompts, user content and outputs. Protect it as private application data.

The host EvalScope adapter handles a complete single-turn selection. A sandbox or a multi-turn tool protocol needs its own integration. Unsupported selections must be qualified with a suitable adapter before a score can be accepted.
