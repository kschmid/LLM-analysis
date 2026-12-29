# A · Base measurements

The [standard measurement profile](../examples/base-profile.yaml) is a workload. The [system profile](../examples/base-endpoint.yaml) describes one fixed deployment. A [plan](../examples/base-plan.yaml) requests independent repetitions. Each repetition holds the endpoint exclusively and runs the selected categories in order.

## First use

```sh
uv sync --locked --no-dev --extra tokenizer
source .venv/bin/activate
llm-analysis schema measurement-profile
llm-analysis validate installation examples/base-installation.yaml
llm-analysis --config examples/base-installation.yaml submit examples/base-plan.yaml --endpoint sample --json
llm-analysis corpus examples/base-profile.yaml --store local/corpora
```

These commands stay offline after installation. On a shared worker, include any [benchmark extras](../README.md#install) in the same uv sync command. The synthetic profile uses a fictional server and a one-byte vocabulary. For a real endpoint copy the files to an ignored directory. Adapt the endpoint, worker capacity, measurement settings and limits before applying. Start with `categories: [load, functional]` for a small API check. The endpoint must support the requested modalities. Missing controls and unverified evidence are explicit in the results.

```sh
mkdir -p local/client
cp examples/base-*.yaml examples/resources.yaml examples/recovery.yaml examples/storage.yaml local/client/
export LLM_ANALYSIS_CONFIG="$PWD/local/client/base-installation.yaml"
export LLM_ANALYSIS_ROOT="$PWD/local/base-run"
# Edit the copies before starting.
llm-analysis serve
```

In a second terminal with the same environment and storage root, preview the selected job. The second command sends inference requests and may incur costs.

```sh
llm-analysis submit local/client/base-plan.yaml --endpoint sample --json
llm-analysis submit local/client/base-plan.yaml --endpoint sample --apply --wait --json
llm-analysis shutdown
```

`--rerun` requests fresh observations, including repeated reference measurements. Record the plan ID and the attempt ID in the results. Repeated observations from one execution cannot establish self-variation. A successful measurement establishes coverage of its requests. Accepting an implementation is a separate offline policy decision.

## Endpoint contract

- The HTTP client resolves `chat/completions` and `completions` relative to the configured base URL. Put an API prefix such as `/v1` in that URL. Configure a local `api_key` or `credential_env` when needed. The client sends bearer authorization and does not follow redirects. Requests and raw JSON responses exclude authorization headers.
- Use `interface.tokenizer: tokenizers` for an exact local tokenizer. Supply `tokenizer_file` relative to the endpoint file and `tokenizer_sha256`. The client disables padding, truncation and automatic special tokens. Select `completion_ids` for raw token lists, `completion_text` or `chat` for exact round-tripping text. An unavailable tokenizer prevents token-based claims. The `bytes` setting applies only to actual byte-token vocabularies, including the test fixture.
- `framing_tokens` is the measured overhead outside the supplied input. For a server renderer, `count_route: analysis/count` receives the complete prospective body and returns `prompt_tokens`. The alternatives `tokenize` and `../tokenize` accept the input fields and return `count` or `prompt_tokens` including formatting. This operation must be non-generating. Include tools and images in the count. If operator restrictions apply and no renderer exists, give conservative `fixed_input_bounds` for the fixed requests. A missing bound blocks that case. The fictional counts in the example are specific to its test protocol.
- Select `output_field`, `send_seed`, `send_temperature`, `stream`, `probabilities` and `supports_effort` to match the server. Deterministic cases require an explicit seed or temperature zero. Reasoning effort is sent when supported. A fixed workload output length is specific to A. Scored benchmarks use their own published rules.
- With `residency_trace: true` the client sends `X-LLM-Analysis-Group`, `X-LLM-Analysis-Stream` and `X-LLM-Analysis-Size`. Each response must include `usage.prompt_tokens`. Capacity needs positive proof of the output reservation, either the requested completion count actually generated or the confirmed `reserved_output` in `llm_analysis` or its residency record. Concurrency above one requires a matching `llm_analysis.residency` record. Report `group`, `stream`, physical `slot`, `event_id`, `resident_streams` and `reserved_output`. The event must be an actual shared residency observation of the full group with distinct slots. Echoing the request headers is insufficient. A standard API lacking this information cannot confirm concurrency.
- Optional `decode_trace: true` enables `POST analysis/decode`. This project-specific instrumentation interface takes `model`, `trace_version: 1`, `top_k`, applicable reasoning effort and `streams` with logical `stream`, physical `slot`, `document`, `prefix` IDs and a frozen `continuation`. The server executes teacher-forced decoding. Each `steps` entry reports `step`, `path: decode`, a nonempty string `batch_id` and the actual `members`. For each member report stream, slot, `prefix_tokens`, `prefix_sha256`, `cache_state`, `forced_token` and `top` pairs with integer `id` and natural-log `logprob`. Hash the current prefix IDs as a compact JSON array with no whitespace. The [synthetic server](../tests/synthetic_endpoint.py) shows the wire format. A normal completion alone supplies only a prefill observation.
- `slot_control` enables `slot_id` for irregular performance layouts. The server must report actual `llm_analysis.slot`. Use standard `usage.prompt_tokens_details.cached_tokens` for cache evidence and optional `timings.prompt_per_second` and `timings.predicted_per_second` for server throughput. Timings and trace runs are separate. The observed performance of simultaneous HTTP requests describes offered load. Verified residency is reported separately.

## Choosing the work

The default configuration probes declared boundaries within the intersection with `operator_limits`. Each bound describes total context **per stream**. A confirmed boundary uses exact input, framing and output lengths. Only a specific capacity rejection triggers fallback. Context search starts at 32 Ki tokens, steps down as needed, doubles and bisects to 1,024 tokens by default. Stream counts are resolved to one. The default allows one transient retry and at most 96 probes. Inspect `discovery.json` for all choices and uncertainty.

Retrieval shares the capacity probe when selected. A wrong code is a retrieval error and can coexist with a confirmed capacity. The standard [original corpus](../src/llm_analysis/base/corpus.json) covers prose, code, structured data, mathematics, multilingual text and tools. Add deterministic variants with `additional_documents` and `seed`. The reusable content-addressed copy lives under the configured dataset store, with the exact source and requests in the attempt.

The length grid starts at 2,048, doubles and includes the usable end. Five retrieval records per document are centered in equal-width intervals. Numerical probes use offsets −1, 0 and +1 and retain the best 50 tokens and the residual mass by default. The concurrent checks include unequal lengths, gaps and peer departures with isolated controls. Test data never establishes that a particular production engine implements these extensions.

Performance is opt-in. Add `performance` after `capacity`. The default concurrency sweep uses powers of two and the maximum. Use `performance.lengths` for requested content lengths. An empty list selects the first and last supported length. Results distinguish cold and warm cache evidence, per-stream and aggregate throughput, latency, vision with mixed arrivals, and retrieval time. The runtime cannot infer hidden counters. Missing evidence remains visible.

## Evidence, replay and updated profiles

`archive/PLAN_ID/native/JOB_ID/ATTEMPT_ID/` contains `measurement.json`, `system.json`, `corpus.json`, the case directories and a completed `index.json`. Each case records its exact requests before transmission, raw response packets, timings, input identity, outcome and extracted observations. `outcome.json` seals the evidence for restart. Incomplete cases remain inspectable. Keep identifiers and the entire verified archive together.

```sh
llm-analysis verify "$LLM_ANALYSIS_ROOT/archive/PLAN_ID"
llm-analysis update-profile "$LLM_ANALYSIS_ROOT/archive/PLAN_ID" --attempt ATTEMPT_ID \
  --profile local/client/base-endpoint.yaml --output local/client/observed.json
```

The export refuses overwrite, omits inline keys, retains local credential references and records observed boundaries, date, uncertainties and evidence IDs. It never replaces a deployment. Reference the new file from the private installation to run retrieval, numerical or performance checks using verified points without a new search.

For exact replay add the following to a **separate private installation** with the same measurement profile. Select the target endpoint and submit the same measurement plan. Replay keeps original requests except for the target model field, records unsupported points, and never starts a supplemental search.

```yaml
replay:
  archive: ../base-run/archive/PLAN_ID
  attempt_id: ATTEMPT_ID
```

The [operating guide](core.md) covers graceful interruption, receipts and archive integrity. See the [review log](reviews.md) for what has been exercised.
