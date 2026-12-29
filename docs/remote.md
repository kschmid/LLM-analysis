# Running jobs on separate machines

One scheduler assigns each attempt to one worker. Every machine uses its own local filesystem. An SSH channel connects the scheduler to a worker process. Workers run assigned jobs and return progress and evidence. Only the scheduler selects jobs, controls retries and publishes results.

## First run

Start with the [synthetic coordinator](../examples/remote-installation.yaml) and [ordinary installation](../examples/installation.yaml). Use private copies with their linked files in `local/`. Adapt the [inventory](../examples/workers.yaml) to the actual operating systems, architectures and capacities. Use explicit OS and architecture values for remote entries. Keep the same worker declarations and resource policy on each machine. Each machine needs the same application release and source digest. Python versions and CPU architectures may differ.

1. Configure the two host aliases in OpenSSH. Check that the scheduler account can already log in noninteractively with verified host keys. The transport uses batch mode, strict host key checks and disabled agent and port forwarding. An optional `ssh_config` path is relative to the installation. Use an absolute remote `root` and executable path. Give each worker a dedicated writable root on a local filesystem.
2. On the ARM64 host, launch the following command using the installation without `remotes`. On x86-64 use `--worker worker-b`. Wait for qualification before submitting jobs.

```sh
llm-analysis --config local/installation.yaml --root /srv/analysis/agent serve-worker --worker worker-a
```

3. On the scheduler, run the commands below. The preview contacts workers to check their availability. It starts no jobs and creates no scheduling state.

```sh
export LLM_ANALYSIS_CONFIG="$PWD/local/remote-installation.yaml"
export LLM_ANALYSIS_ROOT="$PWD/local/coordinator"
llm-analysis submit examples/plan.yaml --endpoint demo-hosted
llm-analysis serve
```

4. In another scheduler shell with the same root, use `llm-analysis submit examples/plan.yaml --endpoint demo-hosted --apply --wait`. The example uses simulated work and capacity readings. The native verifier requires x86-64 Linux. The text tasks may run on either architecture. Inspect `llm-analysis status --json` for worker state. Use [the usual commands](core.md) for pause, resume, cancellation and shutdown. Drain the scheduler before stopping the worker processes with SIGTERM.

An inventory can include one local worker in addition to the remote ones. Omit that ID from `remotes`. Each worker ID represents a separate resource pool. Never register the same machine twice. Use `cpu_vendor` and `instructions` only where required. For instance, setting `cpu_vendor: GenuineIntel` and `instructions: [avx2]` in both a worker declaration and task requirements requires the worker to confirm both locally. The scheduler checks OS, architecture, vendor and instruction set independently. It never requests emulation.

## Model requests and native applications

The executing worker reads its own [endpoint profile](measurements.md), API key and tokenizer. The coordinator needs the same declared measurement identity. Its endpoint address and credentials can differ. The optional [monitoring adapter](monitoring.md) runs on the coordinator and needs its own access there. For replay, stage the verified source archive on every eligible worker and reference it in the local installation.

For [prepared benchmarks](execution.md), initialize the datasets, images and external application on each eligible worker. Copy the sealed lock to the coordinator. A coordinator using only remote execution may omit the `venv` field in a `prepared` binding. A worker that executes it needs the binding with its local `venv`. The scheduler checks the advertised installation fingerprint, individual task images and available resources. The worker checks the assignment, local policy and capacity again before launch. The receipt records the selected worker and its actual software runtime.

## Recovery

- The scheduler commits the attempt ID and reservation before transmission. The running scheduler registers a compatible worker before dispatch. The worker binds its storage to that scheduler ID, journals each assignment before execution and deduplicates subsequent deliveries. Read-only preview leaves registration unchanged. Pending work survives a scheduler restart. Preserve both roots including `state/coordinator.json` and `.llm-worker/`.
- If the connection breaks, the reservation remains held. On reconnect the scheduler queries the original worker. If no assignment arrived, the worker permanently rejects late packets for that ID. A retry then needs its own attempt ID and follows the original retry rules.
- Worker startup collects recoverable outcomes and checks cleanup before new work starts. A replaced worker, conflicting ownership or evidence mismatch requires operator attention. Restore the original worker, storage and configuration. Never clear a reservation merely because a machine is unreachable.
- Evidence moves in bounded blocks. The scheduler checks the index, attempt identity, grade and file digests before committing the receipt. An interrupted transfer may reread blocks. Before admission the scheduler reserves two copies of the `runner_fixed.disk_mib` estimate per remote job. It checks the real transfer size against the space left after headroom, local reservations and publication of earlier evidence. This includes earlier attempts and paused plans. State and archive volumes may differ. If the disk reserve would be crossed, free space on the coordinator and keep the worker copy intact.
- The worker retires the staged evidence only after the scheduler independently verifies its durable copy and acknowledges that exact outcome. A small retirement record prevents duplicate launches. A worker storage synchronization error stops admissions until that worker restarts and reconciles its journal. The SSH bridge opens no additional network listener. The scheduler, workers and local accounts are trusted.

Remote receipts separate worker execution time from reservation and delivery times. For a recovered grade with no execution interval, the total reservation time remains available and does not train runtime estimates. A later receipt alone cannot establish that an outage ended. Within one worker, execution timestamps determine order. Across workers, require a success dispatched after the coordinator learned of the outage, or a separately verified restart. Keep system clocks synchronized for telemetry. A fresh SSH reply cannot renew an expired resource sample.

See the [independent review log](reviews.md) and [failure tests](../tests/test_remote.py).
