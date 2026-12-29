# Frozen verifier dependencies

Use `dependency_mirror` for a local Harbor protocol that explicitly permits a file-backed package snapshot. The current implementation supports one pip installation in a separate verifier. Both its setup and its grading phase must already have `no-network`. The agent keeps its declared permissions. Use `benchmark_required` for the [published Terminal-Bench and SWE-rebench conditions](../architecture/B-ESTABLISHED-BENCHMARKING.md#published-network-conditions).

## Exercise the adapter

The [example generator](../examples/make_mirror.py) creates two small original Python wheels and one synthetic Harbor task. The first wheel supplies a constant. The grader requests the second wheel, which depends on the first. The verifier checks for a clean Python installation before each run. Its fixed calculation is an installation test, unrelated to model quality.

Start in the checkout with the [Harbor worker extra](../README.md#install), a separate Harbor environment at `local/harbor` and the [required Linux worker configuration](execution.md#isolation-and-cleanup). Use a new directory for the example. For a different native platform, set `platform` and verify image availability before initialization.

```sh
mkdir -p local/wheel-demo
python examples/make_mirror.py local/wheel-demo/tasks
cp examples/mirror-recipe.yaml local/wheel-demo/recipe.yaml
cp examples/{prepared-worker,prepared-endpoint,storage,recovery,resources}.yaml local/wheel-demo/
cd local/wheel-demo
sed -i 's|^venv: harbor$|venv: ../harbor|' recipe.yaml
export LLM_ANALYSIS_ROOT="$PWD/root"
llm-analysis init recipe.yaml --output lock.json --resources resources.yaml
llm-analysis init recipe.yaml --output lock.json --resources resources.yaml --apply
cat > installation.yaml <<'YAML'
inventory: prepared-worker.yaml
endpoints: [prepared-endpoint.yaml]
prepared: [{lock: lock.json, venv: ../harbor}]
YAML
printf 'benchmarks: [{name: local-wheel-check, repetitions: 2}]\n' > plan.yaml
llm-analysis --config installation.yaml serve
```

Set the example capacity and resource estimates to match the worker. Use a second shell with the same virtual environment from `local/wheel-demo`.

```sh
export LLM_ANALYSIS_ROOT="$PWD/root"
llm-analysis submit plan.yaml --endpoint sample --apply --wait
llm-analysis shutdown
```

The reference agent uses no model service. Expect two ones on a compatible worker. Inspect `environment.json` in the resulting archive. Try changing a wheel in the input directory and initializing to a new lock. Initialization must reject a checksum mismatch. The original verified cache remains separate. To intentionally change the package set, name a new snapshot, document the change, pin the new hashes and write a new lock.

## Snapshot contract

* In the [recipe](../examples/mirror-recipe.yaml), set `environment.verifier_mirror` and name the verifier's permission in `changes.verifier_mirror`. The upstream registry and official configurations reject this mode. The trust boundary includes the operator's declaration of a compatible local protocol.
* Provide a top-level sibling of the task directories under `source`, with just the `wheels` listed by filename and SHA-256. The `repository.url` identifies provenance. The worker never queries it. A supplied directory or checksum-verified source tar must contain the snapshot before initialization. The ordinary dataset cache holds its bytes. There is no separate runtime cache.
* Specify the directly `requested` distributions for every task. Use one wheel per distribution, no source archives, fallback, direct URLs, extras or conditional requirements. Initialization reads wheel metadata and checks the complete transitive dependency set and version constraints. Choose wheels compatible with the verifier Python, OS and architecture. Use a single main verifier service and a fresh environment where these packages are absent.
* The verifier must run a single normal pip install by name with [pip report version 1](https://pip.pypa.io/en/stable/reference/installation-report/). The trusted grading script must honor the supplied options and exit without publishing any grade if installation fails. The script must copy the fresh `$PIP_REPORT` to `$LLM_ANALYSIS_PIP_RECEIPT` only after successful installation. Pip can write its report before the install finishes. See [the example script](../examples/make_mirror.py) for the required ordering. Multiple installs overwriting the report, dry runs, alternative installers and task-defined pip overrides fall outside this contract.

## Verification and limits

The controller checks [Docker bind mounts](https://docs.docker.com/engine/storage/bind-mounts/) and the effective pip environment before starting the verifier. Only that service receives the read-only wheel directory and its own empty, writable receipt file. The temporary pip report stays inside the disposable verifier. The [pip install options](https://pip.pypa.io/en/stable/cli/pip_install/) disable indexes, caches, upstream version checks and source builds. Harbor's network controller enforces offline access. Package selection alone cannot establish network isolation.

After stopping writers the worker checks every digest again. It matches pip's reported direct and transitive names, versions, local file URLs and hashes against the initialized set. Missing or conflicting evidence leaves the native reward available for diagnosis and excludes it from scoring, even if it is zero. A missing verifier before agent startup retains its original failure classification.

`verifier-mounts.json` identifies the service and inspected policy. `verifier-dependencies.json` contains the validated resolution and source report checksum. The worker discards arbitrary pip metadata and unapproved URLs with the private scratch directory. The report describes pip's resolution. It does not independently prove import behavior or capture other package managers. Public agent downloads remain unknown. The [benchmark comparator](benchmark-reports.md) explains changes and excludes incompatible environments.
