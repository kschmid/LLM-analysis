# Acknowledgements and source inventory

The core ships its own Python implementation. It vendors no framework source, patches, datasets, model weights or container images. See the [attribution requirements](architecture/LLM-ANALYSIS.md#mandatory-attribution-for-reused-code) for adding integrations.

## Earlier implementation

The first-party predecessor is the private `LLM-Benchmarking` repository, revision `2aff34de6953c7e2a238e71a697a156cc40390f1`, directory `benchy/phase2/`. The references below use that revision because there is no public source URL. The new implementation has no runtime dependency on that checkout. No third-party harness code or local deployment configuration came across.

| Predecessor file and functions | Use in [the core](src/llm_analysis) |
| --- | --- |
| `runner.py` · `strict_dict`, `members`, `selection`, `parse` | `files.py` adapts duplicate-key rejection to JSON and YAML. `config.py` and `planning.py` use typed selectors and expand repetitions. |
| `dispatch.py` · `save_json`, `endpoint_locks`, `Pool` | `files.py` adapts atomic file replacement and adds directory synchronization. `state.py`, `scheduler.py` and `admission.py` replace per-run locks and routing with a single writer, persisted reservations and one plan per endpoint. |
| `tb_memory.py` · `Budget`, `_budget`, `reservation` | `resources.py` generalizes admission to CPU, memory, disk, phases, shared services, headroom and per-task calibration. |
| `token_policy.py` · `published` and `tasks.py` · `check_controls`, `generation` | `config.py`, `planning.py` and `generation.py` require sourced protocol limits and account for formatted input and cumulative budgets using the declared profile. |
| `verdict.py` · `verifier_reward` and `tasks.py` · `collect`, `rows_of`, `harbor_rows` | The grade validity and item/attempt distinctions inform `protocols.py` and `storage.py`. The [native importer](src/llm_analysis/bench/verdict.py) adapts the predecessor’s independent verifier reward check and distinguishes an absent grade from a valid zero. |

The [historical importer](src/llm_analysis/analysis/legacy.py) implements the CSV contracts of `benchy/bench.py` (`STEP_COLS`, `REQUEST_COLS`, `Bench.record` and `Bench.send`) and `benchy/phase2/tasks.py` (`COLS`, `run_selected`, `collect`, `rows_of` and `harbor_rows`) at the same first-party revision. The column names and interpretation come from those producers. The reader, filters and tests are new. All test rows are synthetic.

The [benchmark activity defaults](src/llm_analysis/benchmark_defaults.json) include the registered IDs `loca`, `swer`, `tb21` and `tb41` from the predecessor's `tasks.py` registry at the revision above. The activity classifications are local scheduling settings. They do not represent upstream concurrency mandates.

## Imported dependencies

The [package metadata](pyproject.toml) declares supported versions. The [lock file](uv.lock) pins distributions and hashes for development and reproducible installations. The following runtime packages are installed separately and used unmodified. Copyright notices and full license texts accompany each installed distribution. Each attempt records the actual direct dependency versions, the source digest, and the checksums of this inventory and the lock file.

| Project | Locked release | License | Purpose |
| --- | --- | --- | --- |
| [Pydantic](https://github.com/pydantic/pydantic) | 2.14.4 | MIT | Input contracts, persisted records and JSON Schema |
| [PyYAML](https://github.com/yaml/pyyaml) | 6.0.5 | MIT | Safe configuration parsing |
| [psutil](https://github.com/giampaolo/psutil) | 7.2.2 | BSD-3-Clause | Local host resource readings |
| [pydantic-core](https://github.com/pydantic/pydantic-core) | 2.50.5 | MIT | Validation runtime |
| [annotated-types](https://github.com/annotated-types/annotated-types) | 0.9.0 | MIT | Validation metadata |
| [typing-extensions](https://github.com/python/typing_extensions) | 4.16.0 | PSF-2.0 | Typing support |
| [typing-inspection](https://github.com/pydantic/typing-inspection) | 0.4.5 | MIT | Annotation inspection |
| [HTTPX](https://github.com/encode/httpx) | 0.29.0 | BSD-3-Clause | Asynchronous requests and streaming |
| [httpcore](https://github.com/encode/httpcore) | 1.0.9 | BSD-3-Clause | HTTP transport |
| [packaging](https://github.com/pypa/packaging) | 26.4 | Apache-2.0 OR BSD-2-Clause | Parse wheel metadata and distribution requirements for the optional verifier snapshot |
| [Tomli-W](https://github.com/hukkin/tomli-w) | 1.2.0 | MIT | Write the verified trial copy of a task configuration |
| [dockerfile-parse](https://github.com/containerbuildsystem/dockerfile-parse) | 2.0.1 | BSD-3-Clause | Read Dockerfile build stages and parent images |
| [h11](https://github.com/python-hyper/h11) | 0.16.0 | MIT | HTTP protocol |
| [AnyIO](https://github.com/agronholm/anyio) | 4.16.0 | MIT | Asynchronous I/O |
| [certifi](https://github.com/certifi/python-certifi) | 2026.11.20 | MPL-2.0 | Certificate bundle |
| [idna](https://github.com/kjd/idna) | 3.22 | BSD-3-Clause | Domain encoding |
| [Tokenizers](https://github.com/huggingface/tokenizers) | 0.23.3 | Apache-2.0 | Optional offline tokenizer JSON support |

Tomli-W, dockerfile-parse and packaging are optional worker dependencies. The optional tokenizer distribution brings its own dependencies as recorded in `uv.lock`. Tokenizer files remain user-supplied. Loading a local file does not use a model hub.

## Base capabilities

- [llama-benchy](https://github.com/eugr/llama-benchy) provided speed measurements in earlier experiments.
- [CPython](https://github.com/python/cpython) source and documentation provided inputs for earlier probability checks. The [standard corpus](src/llm_analysis/base/corpus.json) and deterministic generators are original synthetic material prepared for this repository. The six source documents are offered under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). They contain no copied source excerpts or benchmark questions. The base probes are independent implementations of the [measurement design](architecture/LLM-ANALYSIS.md), including batched teacher forcing and a synthetic endpoint for tests.

## Established benchmarking

The [frozen verifier](docs/mirrors.md) uses [pip install](https://pip.pypa.io/en/stable/cli/pip_install/) and the [pip installation report](https://pip.pypa.io/en/stable/reference/installation-report/) in a separate container. The [wheel generator](examples/make_mirror.py), synthetic task and package contents are original.

These independent projects informed the benchmark integrations. They run outside the LLM Analysis Python environment. No installed application files are changed.

The [preparation adapters](src/llm_analysis/bench) use the public task model, verifier environment resolution, application CLI and content-addressed image builder from [Harbor 0.31.0](https://github.com/harbor-framework/harbor/tree/v0.31.0/src/harbor). Relevant interfaces include `models/task/task.py`, `models/task/verifier_mode.py`, `cli/jobs.py`, `models/job/config.py`, `trial/network_policy.py`, `publisher/packager.py` and `environments/docker/utils.py`. The status display interprets per-phase timeouts using the precedence and multipliers in [Harbor trial.py](https://github.com/harbor-framework/harbor/blob/v0.31.0/src/harbor/trial/trial.py#L1791-L1837). Harbor controls their enforcement. The read-only compatibility probe checks the two backend constants `_EGRESS_CONTROL_KERNEL_PROBE_IMAGE` and `_EGRESS_CONTROL_SIDECAR_DOCKER_NAME`. Failure to identify the installed dependencies blocks restricted tasks. The restricted-network example identifies the kernel probe image from that release's `environments/docker/docker.py`. [EvalScope 1.16.0](https://github.com/modelscope/evalscope/tree/v1.16.0/evalscope) supplies `TaskConfig`, `api/registry.py` and the registered data adapter methods. Its own code defines prompts, sample selection and metrics. The project calls those interfaces in separate Python processes, with no imported framework source in this repository.

The [execution adapters](src/llm_analysis/bench/runner.py) invoke Harbor’s `run` command and EvalScope’s `run_task`. The latter uses `models/utils/openai.py` to render the expected wire messages. The [per-item checks](src/llm_analysis/bench/attribution.py) and [report verification](src/llm_analysis/bench/verdict.py) follow the installed review format and the four-digit normalization described in EvalScope’s `report/report.py`. The [Docker guard](src/llm_analysis/bench/guard.py) checks Harbor’s Compose labels, `docker-compose-egress-control.yaml`, role policies and controller commands from `environments/docker/docker.py`. The runner uses Docker Engine and Compose, Linux cgroup v2, util-linux `unshare` and iproute2 `ip` installed on the worker. No upstream module is modified.

- [EvalScope](https://github.com/modelscope/evalscope) provides benchmark adapters and evaluation protocols.
- [Harbor](https://github.com/harbor-framework/harbor) provides task orchestration, agent execution and verification for benchmarks including [Terminal-Bench](https://github.com/harbor-framework/terminal-bench).
- [ms-enclave](https://github.com/modelscope/ms-enclave) provides sandbox support for evaluation workloads.
- [LOCA-bench](https://github.com/hkust-nlp/LOCA-bench) provides the long-context agent benchmark and tool environment.

### EvalScope vision and sandbox integrations

The [native probe](src/llm_analysis/bench/probe.py), [sandbox preparation](src/llm_analysis/bench/enclave.py) and [step importer](src/llm_analysis/bench/science.py) use interfaces and output conventions from [EvalScope 1.16.0](https://github.com/modelscope/evalscope/tree/v1.16.0/evalscope). The relevant files are `api/evaluator/cache.py`, `api/dataset/hub.py`, `api/benchmark/adapters/vision_language_adapter.py`, `api/sandbox/docker_image.py`, `api/mixin/code_execution_sandbox_mixin.py` and the registered adapters under `benchmarks/{gpqa,kina,mmmu_pro,measure_bench,scicode,scicode_verified}`. The last adapter supplies its step exclusions, cumulative prompts, build context and environment verdicts. The project reads these through the installed package and reuses the provider's `run_inference` with saved answers during verification. The scheduler checks limits from [ms-enclave](https://github.com/modelscope/ms-enclave) 0.0.9, `sandbox/model/config.py` and `sandbox/boxes/docker_sandbox.py`. Neither the upstream prompts nor the test datasets are distributed here.

### LOCA

The [LOCA integration](src/llm_analysis/bench/loca.py) and [episode checks](src/llm_analysis/bench/episodes.py) use [EvalScope 1.16.0](https://github.com/modelscope/evalscope/tree/v1.16.0/evalscope/benchmarks/loca_bench_256k) `Dockerfile`, `harness.py`, `loca_bench_256k_adapter.py`, `api/dataset/hub.py` and `models/utils/openai.py`. EvalScope invokes [LOCA-bench at 8b6fac4](https://github.com/hkust-nlp/LOCA-bench/tree/8b6fac49d9edd92922593e703b74ea255357c3ec). The relevant interfaces and behavior are in `inference/run_react.py`, `gem/tools/tool_env_wrapper.py`, `gem/tools/mcp_tool.py` and `gem/tools/mcp_server/config/`. The image uses the installed provider's source and adds local dependency caches. No benchmark tasks, MCP implementations or upstream patches are distributed here.

The first-party predecessor's `Dockerfile.loca-reference`, `loca_protocol.py`, `loca_client.py` and `BENCHMARK-LIMITS.md` informed the dependency checks, seven budget boundary scenarios, timing distinction and generation policy. The new implementation enforces the limit outside the benchmark at the model relay.

### Benchmark reports

The [offline aggregation code](src/llm_analysis/analysis/aggregate.py) follows the metric identities and scoring units exposed by the installed frameworks. The references for [Harbor 0.31.0](https://github.com/harbor-framework/harbor/tree/v0.31.0/src/harbor) are `models/metric/config.py` and `metrics/{base,mean,sum,min,max}.py`. For [EvalScope 1.16.0](https://github.com/modelscope/evalscope/tree/v1.16.0/evalscope) they are `report/report.py` and the adapters under `benchmarks/{scicode,scicode_verified,loca_bench_256k,measure_bench}`. The project keeps the providers' own reported scores and implements the offline checks separately. The Student interval uses an independent implementation of the trigonometric integral for the t distribution.

### HTML report checks

The [optional browser check](tests/browser_report_check.py) uses [Playwright for Python](https://github.com/microsoft/playwright-python) and a separately installed Chromium browser to exercise the generated reports. The renderer ships its own markup, styles and script. The reports have no browser library dependency.
