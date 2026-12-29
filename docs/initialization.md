# Preparing established benchmarks

Initialize each benchmark on a compatible Linux worker. Start with a separate Python environment for each external application. Keep the application, dataset and recipe outside the LLM Analysis checkout or in its ignored `local/` directory. The trusted worker needs `unshare -Urn` and `ip`. Containers use a dedicated local Docker Engine with systemd on cgroup v2, Compose v2 and Buildx. See the [host policy](../architecture/B-ESTABLISHED-BENCHMARKING.md#enforcing-a-no-swap-policy-for-benchmark-containers). Initialization never changes the daemon, kernel or systemd configuration.

Choose the [worker extras](../README.md#install) in the LLM Analysis environment. Harbor needs the Dockerfile parser and TOML writer. A frozen verifier repository also uses `packaging`. EvalScope's SciCode-Verified and LOCA environments need the Dockerfile parser. The host-only EvalScope example below needs neither. Both `init` and `init-set` check the selected local helpers before writing a lock. Existing manifests remain readable on a minimal coordinator. If a worker upgrade drops a required helper, restore the extra and restart the worker to qualify the installation again.

Use one virtual environment per application, outside the scheduler environment. Multiple releases can use the same installation of the same application when its recorded identity matches. Directory aliases referring to a single installation count as one environment. The interpreter executable can be shared. The initialization set checks the selected destination directories and helper packages before writing its first manifest. A valid existing manifest can be inspected on read-only storage. Each entry is committed separately, so a later framework error leaves earlier verified entries available.

## Synthetic example

The example uses a new question in GPQA format. It exercises the real adapter without accessing a benchmark or model service. These are the versions used in the isolated integration test. The adapter checks capabilities and records the installation. Use `required_version` only where a benchmark mandates an exact release.

```sh
mkdir -p local/questions
cp examples/evalscope-recipe.yaml local/recipe.yaml
uv venv local/evalscope
uv pip install --python local/evalscope/bin/python 'evalscope==1.16.0' openai httpx
cat > local/questions/train.jsonl <<'EOF'
{"Question":"Which weekday follows Monday?","Correct Answer":"Tuesday","Incorrect Answer 1":"Saturday","Incorrect Answer 2":"Wednesday","Incorrect Answer 3":"Sunday"}
EOF
llm-analysis validate recipe local/recipe.yaml
llm-analysis --root local init local/recipe.yaml --output local/choice.json
llm-analysis --root local init local/recipe.yaml --output local/choice.json --apply
llm-analysis validate prepared local/choice.json
```

Use `linux/arm64` on native ARM Linux. Each recipe names a single platform. The preview uses a disposable directory and local application processes in an isolated network namespace. It lists additional downloads or builds and gives sizes when measurable. Unknown remote sizes are reported as null. Image sizes before layer sharing are upper bounds for the unique images. Allow space for the source, temporary copies, application cache and the packed snapshot. Use `--storage` and `--resources` to select the worker policies. Without a resource policy, initialization reserves ten percent of disk capacity. The preview estimates peak dataset staging and reports Docker availability separately. External download and build sizes depend on the provider. A null estimate gives no guarantee of sufficient disk space.

`--apply` permits initialization downloads, local builds, new image aliases and creation of a manifest. A second invocation verifies existing artifacts and fills missing content using locked identities. Changed inputs require a new `--output`. Retain the previous virtual environment, lock and images. A digest alone cannot restore a deleted private build. A deleted dataset can be restored from an identical source.

Use the lock and virtual environment in the installation. Paths are relative to the declaring file. Configuration and credentials for the model belong in the endpoint profile. Do not copy secrets into recipes, task directories or native overrides.

```yaml
inventory: workers.yaml
endpoints: [profile.yaml]
prepared:
  - {lock: choice.json, venv: evalscope}
```

## Native selection and environments

- **EvalScope** resolves the registered adapter with an explicit local dataset. By default all available native subsets form one schedulable unit named `all`. Supply `subsets` for an exact list, or use `split_subsets: true` for independently reportable subsets. The lock contains exact sample IDs and a fingerprint of each rendered example, including choices, answers and metadata. Item offsets and limits cannot stand in for unavailable selection. Preserve the whole dataset when native aggregation spans subsets. Sandbox-dependent entries require additional preparation and can specify a finer unit of work.
- **Harbor** uses the [recipe example](../examples/harbor-recipe.yaml) and an environment installed with `uv pip install --python local/harbor/bin/python 'harbor==0.31.0'`. Create the venv first. Every local task directory supplies the upstream `task.toml`, environment and verification files. The reference agent (`oracle`) is a local compatibility check. For a model deployment select `terminus-2`. Use `source: {harbor: org/name@revision}` for a released Hub export and `harbor: {official: org/name@revision}` for its published configuration. The adapter downloads by the digest resolved with the official configuration and checks all task IDs against the release roster. A local copy cannot claim that official binding. Use the same exact revision in both places. The official configuration is requested with `--official-config --print-config`. Missing settings, custom agent or item filters outside the supported interface stop initialization. A local protocol requires an explicit source description.
- **Both** accept a supplied directory or `source: {url: https://example.invalid/snapshot.tar, sha256: …, folder: tasks}`. Use a complete regular-file tree. Linked, special or ambiguous files are rejected. The dataset cache stores one normalized tar per SHA-256, with paths, contents and executability preserved. Configuration fields identify the benchmark, revision and protocol. Document additions and deviations in `changes`. `llm-analysis schema recipe` describes the public inputs.

Harbor resolves each agent and verifier separately, including the inherited application defaults. Use `benchmark_required` for each role of the published Terminal-Bench and SWE-rebench protocols described in [section 5](../architecture/B-ESTABLISHED-BENCHMARKING.md#published-network-conditions). The adapter rejects conflicting offline declarations. For local protocols that authorize a frozen, offline pip installation, use the [verifier snapshot guide](mirrors.md).

The installed application selects its own network-helper image when required. The isolated compatibility probe reads the installed Docker backend’s helper identifiers. Use `network_probe` to require a specific digest. Unknown helper bindings block initialization. The image manager calls the local Docker CLI to inspect native platform and image IDs and uses Buildx for local Dockerfiles. The manifest contains build inputs, parent identities and immutable local aliases. Only a disposable task copy receives local image bindings. Dynamic Compose settings, shared storage, external paths, unverified accelerators and multi-step tasks without an exact mapping are rejected.

## Verification boundaries

`validate prepared` checks structure and the manifest checksum without starting the provider. Run `init` again on the worker to check installed packages, interpreter, dataset, native defaults, item mapping and image presence. The `ready` field in its output describes the prepared inputs. Before dispatch the scheduler separately requires a worker to confirm compatibility with this manifest. A lock establishes the initial environment. A public agent or verifier can still download changing content. Keep those observations separate in comparisons. No image bytes, local environment paths or machine profiles need to be committed to Git.

## EvalScope selections

Supply a complete local dataset snapshot in the format expected by the native adapter. Include its dataset card and split metadata. EvalScope can read local folders using the Hugging Face dataset loader. A bare Parquet file can be assigned to a different split or variant. Inspect the resolved roster, item count and version in the lock before measuring. A local subset can verify an installation without establishing full benchmark coverage.

| Selection | Recipe settings and inputs |
| --- | --- |
| GPQA Diamond | `dataset: gpqa_diamond` with its native training split. See the [synthetic example](#synthetic-example). |
| KINA | `dataset: kina` with the test split and complete option and answer metadata. |
| MMMU-Pro | `dataset: mmmu_pro` with native configuration `standard (4 options)`, test split, embedded images and subject metadata. The selectable subsets are subjects. |
| MeasureBench | [Real-world split](../examples/measurebench-recipe.yaml) with embedded images and per-question evaluator specifications. |
| LOCA 256K | [Episode recipe](../examples/loca-recipe.yaml) with the original `default_test.jsonl`. Keep `name`, `env_class` and `configuration_json` from the local EvalScope export. |
| SciCode-Verified | [Science recipe](../examples/scicode-recipe.yaml) with `data/problems_test.jsonl` and `test_data_cleaned.h5` under the source directory. Use the official prompt mode with both grading environments. |

For a sandbox install `uv venv local/evalscope-sandbox` and `uv pip install --python local/evalscope-sandbox/bin/python 'evalscope[sandbox]==1.16.0' openai httpx`. The tested installation resolved ms-enclave 0.0.9. Keep external environments isolated. Check the [no-swap instructions](../architecture/B-ESTABLISHED-BENCHMARKING.md#enforcing-a-no-swap-policy-for-benchmark-containers) and configure the worker's Docker capability. The runner and the SciCode verifier are offline. This integration resolves CPU and memory from the installed Docker sandbox settings. In the tested installation these were two vCPUs and 4 GiB, plus the separate runner reservation.

During `init --apply`, EvalScope prepares its own content-addressed image. LLM Analysis records the tag returned by that application, verifies the image ID and fingerprints the build context, including the actual grading data. A new lock can accept an existing native tag only with a matching local record of the verified build, including the parent identities. Keep the original lock when moving the exact image to another worker. Requalification checks the installed adapter, its settings and local inputs. An unavailable or changed base image, data file or grader must be resolved at initialization. The execution socket refuses builds and downloads.

For SciCode-Verified, each problem gets a separate scheduler task and a fresh verifier. Use the original problem ID as a quoted string in `tasks`. A selection containing unknown IDs fails. Initialization checks the fingerprint of each individual selection against the corresponding full-set example. EvalScope assigns new positional indices on selection. The stable problem ID, step IDs, prompts, tests and metadata remain part of the fingerprint.

MMMU-Pro and MeasureBench initialization checks the raw split roster against the rendered prompts. Missing items, missing image placeholders, undecodable embedded images and invalid target intervals stop preparation.

### LOCA preparation

Initialize the [LOCA recipe](../examples/loca-recipe.yaml) once with Docker and the sandbox extra. Init resolves every seed as a separate task, for example `ExampleEnv.42`. It checks each single-row selection against the complete loader output. Omit `tasks` to schedule the entire selection. The example uses a synthetic revision. Reference the exact revision of the export you supply.

The installed adapter supplies a Dockerfile that fetches a specific upstream commit. A dependency layer caches the tokenizer, the Node tools, the two `uvx` tools and the internal MCP project. It checks the MCP interfaces offline. The image ID and build inputs are part of the lock. A new initialization may resolve different dependency versions. Reuse an existing verified lock and its image to repeat a measurement. Rebuilds with changed identities require separate measurements.

Use a profile with one stream supporting at least 262,144 tokens. Use the runner's default offline policy and configure a Docker worker with the no-swap parent. LOCA receives one exclusive endpoint reservation per episode.

The Docker manager's 4 GiB default can be too small for input generation. In an isolated test with 5,000 scenarios and 500 days, the A/B generator hit this limit and was killed before a model answer. It consumed no swap. If the provider declares no benchmark memory limit, a documented `evalscope.episode_memory_mib` map keyed by environment name can raise the local allocation. For instance, `episode_memory_mib: {ExampleEnv: 8192}` requests 8 GiB for each seed of a synthetic environment. Give the reason in `changes`. This value is illustrative. The capacity needed for the full A/B generator has not been measured. A new lock records the change. The scheduler uses the corresponding reservation and verifies Docker's limit.
