# Configuration

## Model Backends

| Backend | Implementation | Typical use |
|:--|:--|:--|
| `openai-chat` | `models/openai.py` | Qwen on vLLM or an OpenAI-compatible service |
| `openai-responses` | `models/openai.py` | Native OpenAI Responses API |
| `anthropic` | `models/anthropic.py` | Native Anthropic Messages API |
| `google` | `models/gemini.py` | Google GenAI API |

All paths above are relative to `graph2vision/`. A configuration selects the backend,
served model name, generation parameters, and environment-variable names for the endpoint
and API key. The package reads credentials from the environment at runtime.

## Environment Variables

| Variable | Purpose |
|:--|:--|
| `G2V_DATA_ROOT` | Root for relative image paths in dataset manifests |
| `G2V_BASE_URL`, `G2V_API_KEY` | OpenAI-compatible subject model endpoint and key |
| `G2V_JUDGE_BASE_URL`, `G2V_JUDGE_API_KEY` | OpenAI-compatible judge endpoint and key |
| `OPENAI_API_KEY` | Native OpenAI credentials |
| `ANTHROPIC_API_KEY` | Native Anthropic credentials |
| `GOOGLE_API_KEY` | Native Google credentials |

Set the variables used by the chosen config in your shell or job scheduler. `.env.example`
lists the available variables; the package does not load an `.env` file automatically.
For an unauthenticated local service, use the nonempty placeholder key required by that
service. No key or endpoint is copied from a developer machine.

## Local Model Serving

Use a vLLM environment that supports the actual model and GPU platform:

```bash
bash scripts/serve_vllm.sh "$MODEL_DIR" Qwen3.5-27B "$MODEL_PORT"
```

The served name must match the configuration. Set `TENSOR_PARALLEL_SIZE`, `MAX_MODEL_LEN`
and `VLLM_HOST` as needed. The script defaults to a local binding and does not install
dependencies or download model weights. Subject and judge servers may use separate
environments and hardware.

## Training Environment

The six-backbone LoRA recipe uses `requirements/train.txt`: ms-swift 3.12.6, torch 2.5.1
and transformers 4.47.1. Install a torch wheel compatible with your CUDA platform.
DeepSeek-VL and Janus also require an upstream repository supplied through `--local-repo`.
Use the upstream `InternVL2_5-*` names for local InternVL2.5 directories to avoid ambiguity
in Transformers dynamic module loading. Training and model serving can use separate environments.

## Results and Resuming

Answer generation and judging checkpoint each result atomically. Repeating a command with
the same inputs resumes completed samples; `--retry-errors` retries failed requests.
Run identity includes prompts, image hashes, model settings and the judge round. A changed
configuration needs a new result file.

Failed requests have an error status instead of fabricated answers or scores. Exception
classes are retained for diagnosis; raw provider exceptions may include credentials and
are not persisted. Check protected service logs for detailed failures.

Use one writer per output. After an interrupted process, confirm that the writer has stopped
before removing a stale `.lock` file. Dataset exports and statistical summaries refuse to
overwrite existing files. `results/`, `runs/`, checkpoints, local environments and secrets
are excluded from source control. Swift exports contain resolved local image paths and
should remain runtime artifacts.

## Dependency Inspection

```bash
g2v doctor
```

This reports installed package versions without loading model weights or calling APIs.
In restricted environments, configure the approved package mirror, proxy and certificate
bundle through the standard environment or package-manager settings.
