# RWKVServe

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

**High-performance RWKV inference and serving framework, aligned with vLLM design, providing an OpenAI-compatible API with Continuous Batching.**

<p align="center">
  <a href="README_zh.md">中文文档</a>
</p>

## Features

- **Continuous Batching** — Dynamic scheduling via SchedulerCore; short requests are never blocked by long ones; Chunked Prefill to control peak memory
- **OpenAI-Compatible API** — Full implementation of `/v1/chat/completions` and `/v1/completions`, works directly with the OpenAI SDK
- **State Cache** — Trie-based prefix-level state caching for accelerated repeated-prefix inference
- **LoRA Adapter** — Load LoRA adapters and serve them online (vLLM-style `--enable-lora --lora-modules name=path`)
- **Reasoning Output** — Thinking mode support (`<think>...</think>`), separates reasoning from the final answer via `reasoning_content` field
- **Tool Calls** — OpenAI `tools`, `tool_choice`, `tool_calls` and `tool` messages, in the official RWKV-7 G1 function call formats, for text models and vision readers, with streaming
- **Data Parallel** — One worker process per GPU (text models with their LoRA adapters, vision reader checkpoints); requests go to the worker with the fewest in flight, and the next turn of a conversation stays on the GPU whose State Cache holds it (`/dp/stats`; check a box with `benchmarks/dp_check.py`)
- **Pipeline Parallel** — One model's layers split across several GPUs in one process (`--pp N`), for models larger than one GPU; outputs bit-identical to one GPU; combines with data parallelism (`--gpus 0,1,2,3 --pp 2`), the State Cache, LoRA, vision readers and CUDA graphs (check a box with `benchmarks/pp_check.py`)
- **Multi-Model** — Serve multiple models simultaneously, auto-routed by the `model` field
- **Structured Output** — JSON Schema enforcement for constrained generation
- **vLLM-style Python API** — `LLM.generate()` for offline batch inference with Continuous Batching over arbitrary number of prompts
- **API Key Auth** — Multi-key authentication, configurable via CLI or environment variable

## Installation

```bash
# Install from source
pip install -e .

# With structured output support
pip install -e ".[structured-output]"

# With all extras (dev tools included)
pip install -e ".[all]"
```

The GPU kernels are compiled when a machine uses them for the first time, a minute or two in all; this takes `g++` and CUDA's `nvcc`. On a machine without a CUDA toolkit pip can install the compiler, beside the CUDA libraries that PyTorch brought along, and rwkvserve finds it there:

```bash
pip install "cuda-toolkit[nvcc]"
```

On AMD cards the same kernels are built with ROCm's `hipcc`: install a ROCm build of PyTorch first; `cuda-toolkit` is not needed. The recurrence has its own code for them (models with head size 64), tested on a Radeon PRO W7900D (RDNA 3) with ROCm 10.0.

With no compiler at all the server still answers, on plain PyTorch and many times slower.

## Quick Start

Install the [matching PyTorch, TorchNPU, and CANN releases](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md) to use Ascend. Select an NPU with `rwkvserve --model-path /path/to/model --device npu --dtype fp32` or pass `device="npu:0"` when loading a model in Python. RWKV-7 runs the PyTorch recurrence on the selected device.

To generate directly from an exported model directory, run `rwkvserve-infer --model /path/to/model --device npu --prompt "Hello!"`. Standalone inference selects FP32 on Ascend by default. The directory supplies the model configuration, weights, and tokenizer exported by rwkvtune.

### 1. Start the API Server

```bash
# Single model
rwkvserve --model-path /path/to/model --max-batch-size 32

# With model name and dtype
rwkvserve --model-path /path/to/model --model-name rwkv-7 --dtype bf16

# Multi-model deployment
rwkvserve \
    --model model1:/path/to/model1 \
    --model model2:/path/to/model2:cuda:0

# Data parallel (multi-GPU)
rwkvserve --model model1:/path/to/model1 --gpus 0,1,2,3

# Pipeline parallel: one model's layers on two GPUs (models larger than one GPU)
rwkvserve --model big:/path/to/rwkv7-13.3b.pth --gpus 0,1 --pp 2 --dtype bf16

# Both: two data-parallel workers, each splitting the model over two GPUs
rwkvserve --model big:/path/to/rwkv7-13.3b.pth --gpus 0,1,2,3 --pp 2 --dtype bf16
```

### Multi-GPU serving

**Data parallelism** (`--gpus 0,1,...`): one worker process per GPU, each serving the whole model with its own engine
and State Cache; requests go to the worker with the fewest in flight, the next turn of a conversation to the worker
that holds it. Each worker runs `min(4, usable cores // workers)` CPU threads (PyTorch intra-op) unless
`OMP_NUM_THREADS`, `RWKVSERVE_DP_WORKER_THREADS` or `--dp-worker-threads` says otherwise: a spawned worker's PyTorch
would start one thread per core, N workers then oversubscribe the CPU and their kernel-launching loops starve (2 x RTX
5090, 28 cores, 1.5B: 0.42x one GPU with 28 threads per worker, 1.52x with 4; outputs unchanged).

**Pipeline parallelism** (`--pp N`): the model's layers are cut into N contiguous stages, one per GPU, in one process
(`rwkvserve/models/rwkv7/pipeline.py`).
- Placement: stages balanced by parameter bytes (`--pp-layers 30,31` sets them); the embedding, and a vision reader's
  tower, reader and prefix vectors, on the first GPU; `ln_out` and the head on the last. The model is loaded on the
  CPU and each part moved to its GPU, so it never has to fit on one.
- State: each layer's recurrent state (att_x_prev, att_kv, ffn_x_prev) lives on that layer's GPU: the continuous
  batcher keeps one state pool per stage with the same slot layout; State Cache entries (on the CPU) load layer by
  layer onto their GPUs. Only the hidden state `x` and `v_first` (layer 0's value, read by every later layer) cross a
  boundary: two `[batch, tokens, n_embd]` copies per boundary per step, asynchronous, no host sync.
- Exactness: the same kernels on the same values and shapes as on one GPU, so greedy outputs are bit-identical to one
  GPU of the same model (CPU tests compare bitwise; `benchmarks/pp_check.py` checks it on GPUs).
- Covered: prefill, chunked prefill, continuous batching, decode, the State Cache (save and restore across GPUs), LoRA
  adapters (merged after the split, on each layer's own GPU), vision reader checkpoints (image contexts are mirrored on
  each stage: the state-channel injections of later layers, the image-position LoRA of that stage's layers; the
  reader's question pass gets every layer's output back on the first GPU; the image prefill thread gets a side stream on
  every GPU), and `--cuda-graph`: one graph per stage and batch size, replayed in stage order with the boundary copies
  between them (a captured graph cannot span devices; same results as eager).
- With `--gpus`: the ids are taken N at a time, one data-parallel worker per group; each worker sees its group as
  `cuda:0..N-1` (`CUDA_VISIBLE_DEVICES` in group order, ordinals as this process sees them).
- Not supported: the older `rwkv7_vision` checkpoints (one device), the legacy decode layout
  (`RWKVSERVE_LEGACY_DECODE=1`), Ascend.

Capacity, not speed: the stages run one after the other, so one stream decodes at about one GPU's speed (the same
total work, plus the boundary copies) while each GPU holds 1/N of the weights and states. Prefill of a long prompt
overlaps a little on its own: chunk k+1's first stage only depends on the first stage's state after chunk k, so the
host can queue it while chunk k's later stages still run. Making decode overlap across GPUs needs two decode batches
in flight ("virtual engines", as vLLM's pipeline parallelism does): while batch A runs on GPU 1, batch B runs on GPU 0;
that means asynchronous sampling (tokens copied back on an event instead of `.tolist()` after every step), the compact
slot moves deferred until a batch's step has finished, per-batch slot offsets in the CUDA graphs, and the scheduler
alternating between the two batches. Splitting one decode batch into micro-batches inside a step is not enough: decode
is bound by reading the weights, and each micro-batch reads them again (13.3B on 2 x 5090: an estimated 7 ms per stage
per micro-batch, 13.3 GB at 1.8 TB/s), so it only pays at batch sizes where a step is compute-bound. Neither is implemented yet.

Tensor parallelism (not implemented; a possible later step for single-stream latency): every layer's matmuls split
across the GPUs. For RWKV-7 the time mix splits by heads: each GPU holds the receptance/key/value rows and the LoRA
outputs (w, a, v, g) of its heads, runs the WKV kernel and the per-head group norm on its heads only (the recurrent
state `att_kv` splits by head with them, no communication inside the recurrence), and the output projection is
row-parallel (one all-reduce); the token shift and `x_prev` need the full `x`, which every GPU has after the
all-reduce. The channel mix is the usual MLP split: `key` column-parallel (the 4 x n_embd hidden units split), relu^2
local, `value` row-parallel (one all-reduce). Two all-reduces per layer per step, so it needs NVLink-class bandwidth to
win; v_first splits by head like v.

### 2. Serve with LoRA Adapter

```bash
rwkvserve \
    --model-path /path/to/base_model \
    --enable-lora \
    --lora-modules my-lora=/path/to/lora_adapter
```

LoRA weights are merged into the base model at startup — zero runtime overhead. API requests select the adapter by its name via the `model` field (e.g., `"my-lora"`).

Every tensor of the adapter has to fit the base model. One that does not (another name or shape, a LoRA matrix without its partner, a rank other than the one in its settings) is an error that names it, and nothing is merged.

### 3. Enable Reasoning Mode

```bash
rwkvserve \
    --model-path /path/to/model \
    --enable-reasoning --reasoning-parser deepseek_r1
```

When enabled, `<think>...</think>` content in model output is automatically extracted into the `reasoning_content` field, consistent with vLLM's reasoning output.

A reply whose prompt opens the think block always gets an answer: a model that is about to end its turn inside the block gets the closing tag instead, and the turn does not end before the answer has begun (replies that close the block themselves and then say something are unchanged). `"thinking_budget": N` in the request body (or `extra_body`) also closes the block after N tokens of thinking, `0` at once.

### 4. Call with OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(api_key="dummy", base_url="http://localhost:8000/v1")

response = client.chat.completions.create(
    model="rwkv-7",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)

# Access reasoning_content (requires --enable-reasoning on server)
msg = response.choices[0].message
if hasattr(msg, "reasoning_content") and msg.reasoning_content:
    print("Thinking:", msg.reasoning_content)
print("Answer:", msg.content)
```

### 5. Offline Batch Inference (LLM.generate)

```python
from rwkvserve import LLM, SamplingParams

# Basic
llm = LLM(model="/path/to/model", max_batch_size=256, dtype="bf16")

# With LoRA adapter
llm = LLM(
    model="/path/to/base_model",
    enable_lora=True,
    lora_path="/path/to/lora_adapter",
    dtype="bf16",
)

params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=512)
outputs = llm.generate(["Hello, world!"] * 1000, params, use_tqdm=True)

for output in outputs:
    print(output.outputs[0].text)
```

### 6. Command-line Inference

```bash
# Single prompt
rwkvserve-infer --model /path/to/model --prompt "Hello!" --stream

# Interactive chat
rwkvserve-infer --model /path/to/model --chat
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/v1/models` | List available models |
| POST | `/v1/chat/completions` | Chat completion (streaming supported) |
| POST | `/v1/completions` | Text completion (streaming supported) |
| GET | `/health` | Health check |
| GET | `/docs` | Swagger API docs |

### Request Example

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rwkv-7",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 256,
    "temperature": 0.8,
    "stream": false
  }'
```

### Tool calls

`/v1/chat/completions` takes OpenAI's `tools` and `tool_choice` (`"none"`, `"auto"`, `"required"` or a named function), assistant messages with `tool_calls`, and `tool` messages with a string or a list of text parts (for vision readers also image parts). Calls come back as `message.tool_calls`, streamed as `delta.tool_calls` (each call in one piece, ordinary text without delay), with `finish_reason` `"tool_calls"`.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rwkv-7",
    "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
    "tools": [{"type": "function", "function": {
      "name": "get_weather",
      "description": "Current weather of a city",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    }}],
    "tool_choice": "auto",
    "max_tokens": 512,
    "temperature": 0
  }'
```

Prompts are written in one of the two official RWKV-7 G1 formats, chosen with `--tool-format`, the YAML key `tool_format` or a request's `"tool_format"`:

| | A call | Its result |
|---|---|---|
| `tags` (default) | JSON in `<tool_call>` tags | a user message with `<tool_response>` tags |
| `json` | JSON in a `` ```json `` fence | a user message `Function output:` |

With `tags`, RWKV-7 G1m 1.5B decides by itself whether a function is needed: over 120 small requests it made the right call in 67% of the cases that need one and answered in words in 75% of the others. With `json` it hardly ever calls unless `tool_choice` makes it (1 of 24); for such calls both formats are right equally often.

- The tools are a JSON list in the system message, after the client's own. An empty line ends a turn in RWKV's chat format, so requests with tools lose the empty lines of all their texts.
- Calls are found in both formats whatever the setting is. A call is valid JSON with the name of an offered function; everything else (code, other JSON, a call that `max_tokens` cuts) is returned as text. `max_tokens` is 100 unless the request sets it, which is little for a call.
- A call of an offered function can only become one that can be run: whole JSON, that function's own arguments with the required ones all there, values of their types (strings, booleans, `enum`, arrays and objects with their items and properties; where a number belongs a string is let through too). Which function is called stays the model's choice: when it names one that nobody offered it is not made to call another, its reply is text (with `"required"` or a named function the first call is always an offered one). Text outside of calls is never touched, and a call the model gets right by itself stays the same token by token. Not guarded: a `` ```json `` fence the model opens by itself, which may hold any JSON. `--no-tool-guard`, the YAML key `tool_guard` or a request's `"tool_guard": false` turns it off.
- `"required"` and a named function begin the call for the model, up to the function's name (up to its arguments when only one can be called), after its thinking if the prompt opens a think block.
- For vision readers a result is a user message: its images are read as usual, and one without images re-reads the last ones with its text, as any follow-up does (`"reread_followup": "off"` avoids that).
- HTTP 400: malformed tools, an unknown `tool_choice`, a `tool` message that answers no earlier call, tools together with a JSON `response_format`.

### Complete vision checkpoints

Install the version of `rwkvtune[vision]` that supports `rwkv7_vision` checkpoints and install `rwkvserve[vision]`. Point the standard loader at the directory containing `config.json`, the RWKV weights and tokenizer, the vision tower and processor, and the projector and LoRA weights.

```bash
rwkvserve --model-path ./vision-model --model-name rwkv-vision --device cuda
rwkvserve-infer --model ./vision-model --device cuda --image photo.jpg --prompt 'What is visible?'
```

The API accepts ordered inline image data URLs in `/v1/chat/completions`. Vision requests use single-turn, non-streaming greedy generation. Select `--device npu` on a compatible Ascend installation.

### Vision reader checkpoints (`rwkv7_vision_reader`)

Directories exported by `python -m rwkvtune.vision.reader.export` (frozen official RWKV-7 `.pth`, frozen Qwen3.5 vision tower, trained question-first reader) load with the same `--model-path`; the `.pth` needs no `config.json`. The reader prefills each image segment once into the RWKV state (in a worker thread); the rest of the prompt and decoding run in the normal continuous-batching engine, so sampling, streaming, `stop`, `n`, `max_tokens` and `--enable-reasoning` work as for text models. The state after every prompt is cached (keys: token ids plus image content hashes), so the next turn of a conversation only prefills its new messages. Text-only requests are plain RWKV requests (bit-identical to the base model). Image regions and choice scores are not supported.

Serving a trained reader and asking it about a picture (the openai package; pictures go inline as data URLs):

```bash
python -m rwkvtune.vision.reader.export --ckpt runs/reader/last.pt --qwen /path/to/Qwen3.5-0.8B \
    --rwkv /path/to/rwkv7-g1m-1.5b.pth --out ./reader          # the trained reader with the frozen RWKV and vision tower
rwkvserve --model-path ./reader --model-name reader --enable-reasoning --port 8000
```

```python
import base64
from openai import OpenAI

client = OpenAI(api_key="dummy", base_url="http://localhost:8000/v1")
url = "data:image/png;base64," + base64.b64encode(open("screen.png", "rb").read()).decode()
stream = client.chat.completions.create(
    model="reader", temperature=0, max_tokens=512, stream=True,
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "What does the error message say?"},   # question first, or the picture first
        {"type": "image_url", "image_url": {"url": url}},
    ]}],
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},     # thinking on; leave it out to answer directly
)
for chunk in stream:
    delta = chunk.choices[0].delta
    print(getattr(delta, "reasoning_content", None) or delta.content or "", end="", flush=True)
```

Pictures: PNG, JPEG, WebP or GIF data URLs (`data:image/png;base64,...`; of a GIF the first frame), up to 20 MiB and 50 million pixels each, at most 64
image readings a conversation by default (`--reader-max-images`; follow-up re-reads take only the room the
conversation's own pictures leave, those sent later included). A picture is read as it is shown: one stored on its side with an EXIF orientation (a phone
photo) is turned first; clear parts get a white ground (a black one under light drawings). Anything else, an `http(s)://` address
included, is a 400 error that says what is accepted; the server does not fetch addresses. On a GPU the loader reads one
small picture before the server takes requests, so the CUDA kernels built on first use (minutes on a machine that has not
built them yet) are built at start, not during the first request.

Concurrent requests share their image prefills: the requests waiting at a moment are prefilled as one batch (one tower call, the reader passes in a few groups of similar length, the final RWKV pass over common-length segments so every state ends exactly at its own prompt) in a worker thread, on its own CUDA stream so it overlaps the engine's decoding. `RWKVSERVE_READER_BATCH=0` returns to one prefill at a time, `RWKVSERVE_READER_STREAM=0` keeps the batches on the default stream. `benchmarks/decode_bench.py --reader DIR --images FILE.parquet` measures requests/s and latency at several concurrency levels through the API.

Trained by every recipe: one image in the first user message (text before the image: the reader sees the question; image first: it does not), text-only later turns. Several images in one message, images in later turns, system messages and thinking mode (`"chat_template_kwargs": {"enable_thinking": true}`) are served too; how well they work depends on what the checkpoint was trained with. Direct answers are the default.

Re-reading images (prompt layouts of the reader chat; server settings, overridable per request):

| Option | Default | What it does |
|--------|---------|--------------|
| Follow-up re-read: `--reader-reread-followup {off,last,auto,all,N}`, YAML `reader_reread_followup`, request `"reread_followup"` | `auto` (on) | The question being asked, when it comes without an image of its own, re-reads the conversation's images *with that question*, laid out like a question-first message: the images of the latest user message that had images (`last`), the N most recent distinct images (a number), every distinct earlier image (`all`), or none (`off`: the turn is plain text). `auto`: what the question says, in English or Chinese: the images it names by number ("in the second screenshot", "第三张图"), the 8 most recent when it speaks of several or of earlier ones ("which screenshot", "compare both images"), as `last` when it speaks of the latest or is only what a function returned. A question that does not say goes on with what the one before it was about; when none has said, it reads the images of the last message that had some and, next to an image that came alone, the one before it ("Is it fixed now?", "Which of the two is newer?"). Follow-up questions that have been answered are plain text, so a conversation of any length keeps its images where they were sent and re-reads them only for the question at hand. |
| The question said again: `--reader-ask-again N`, YAML `reader_ask_again`, request `"ask_again"` | 256 | Images that come after the question they are for (the screenshot a function returns; a picture sent after "please send me the image") get that question said again with them, laid out like a question-first message; a question of more than N tokens with its beginning and end (`0`: never). A turn with a text of the user's own is left alone. |
| Same-message re-read: `--reader-reread` / `--no-reader-reread`, YAML `reader_reread`, request `"reread"` | on | A user message whose images come before its text reads them blind, then the text, then the same images again, this time with the text (`false`: read them once). |

The follow-up re-read is the agent case: a screenshot shared as context, the question a few turns later. The reader only saw the image with the first turn's text, so without it a follow-up question loses accuracy; on a trained reader (turn 1 "describe the image", turn 2 the benchmark question) MMBench / MMStar / RealWorldQA / ChartQA were 66.5 / 38 / 45.5 / 57.5 without it and 71.0 / 40.0 / 47.5 / 69.5 with it, against 70.5 / 38 / 47.5 / 69.0 with the question in the first turn: the whole loss is recovered, with no training. Cost per follow-up turn: one more reader pass per re-read image, the image's positions in the sequence again (first and second look: about 1.9k positions for a 1344x1344 image) and a tower pass per distinct image; earlier turns stay in the State Cache (a prompt that re-reads images is prefilled in two parts, and the state before its last message is kept for the next request).

A question that leans on what was said before ("and in 2020?") needs a reader that is given the conversation: a checkpoint trained with rwkvtune's `--context` and `--followup` gets the latest turns (up to its recipe's `context` tokens) with every image of a message that has turns before it. That also covers a screenshot that arrives as a tool result, after the request it is for. No setting, and the prompt itself does not change.

The same-message re-read is for the image first, question after case (a screenshot pasted before the question). Untrained it was mixed (DocVQA +4.8, ScreenSpot +8.5, CountBench and MMBench about -2); a reader trained with it (rwkvtune `--reread-frac 0.5`; 12 benchmarks x 500 questions, image first) goes from 62.93 read once to 65.17 re-read (question-first 65.77), UI group 52.2 -> 63.7, DocVQA 58.1 -> 72.1, with no loss on CountBench (64.6 -> 64.2) or MMBench (69.8 -> 69.8); another checkpoint of the same run: 62.65 -> 65.07, and 64.05 -> 67.65 with thinking on (question-first 68.47). Cost: one more reader pass per image of an image-first message and the image's positions in the sequence again (about 1.9k for a 1344x1344 image). `--no-reader-reread`, YAML `reader_reread: false` or a request's `"reread": false` reads the images once.

Per request, at the top level of the body or in `extra_body` (OpenAI SDK: `extra_body={"reread_followup": "off"}`): `"reread": true|false`, `"reread_followup": "off"|"last"|"auto"|"all"|N` (`true` = `"auto"`, `false` = `"off"`); absent or `null` = the server's setting; any other value is a 400 error. Data-parallel workers get the server settings too (`DataParallelEngine.worker_stats()` reports them per worker as `reader_reread`).

`"reread_strip": W` (same places) lays the readings a re-read adds out in vertical strips of W columns, each row by row, instead of row by row over the whole width (`1` = column by column, `0` = row by row). Absent or `null` = as the reader was trained (its recipe's `reread_strip`, rwkvtune `--reread-strip`; normally row by row). There is no server setting for it.

### Visual regions

A registered vision runner with region support accepts an optional `image_url.region` in `/v1/chat/completions`. Use `[left, top, right, bottom]` coordinates normalized to the full image, for example `[0.25, 0.5, 0.5, 0.75]`, alongside the inline image `url`. The runner encodes the full image and selects the visual features inside the requested region. Multiple parts can refer to the same inline image with different regions.

### Visual choice scores

Send `model`, `messages`, and `choices` to `POST /v1/vision/choice-scores` with a scoring-capable vision runner. Use the same single user message and inline images as visual chat. Supply two to sixteen distinct exact single-token continuations, such as `[" A", " B"]` for a runner whose answer tokens include a leading space. The endpoint returns the raw next-token logits in request order and counts only prompt tokens. Compare results from the same model and prompt. Keep the question and labels fixed when comparing images. Use `/v1/chat/completions` for generated answers.

## CLI Reference

```
rwkvserve [options]

Model:
  --model-path PATH           Path to model directory
  --model-name NAME           Model name in API (default: rwkv-7)
  --model NAME:PATH[:DEVICE]  Multi-model config (repeatable)
  --model-config FILE         YAML model config file

LoRA:
  --enable-lora               Enable LoRA adapter support
  --lora-modules NAME=PATH    LoRA module to load (repeatable)

Reasoning:
  --enable-reasoning          Enable reasoning content extraction
  --reasoning-parser NAME     Parser name (default: deepseek_r1)

Replies:
  --default-max-tokens N      The most tokens of a reply when the request names no limit. YAML: default_max_tokens
  --repetition-detection JSON End a reply that goes round in circles, with finish_reason "repetition" (off by default):
                              when its last tokens are one pattern of min_pattern_size to max_pattern_size tokens,
                              min_count times in a row and min_tokens tokens long in all, e.g.
                              '{"max_pattern_size": 160, "min_count": 4, "min_tokens": 48}'; a request's
                              "repetition_detection" overrides it. YAML: repetition_detection

Tool calls:
  --tool-format {json,tags}   How calls and their results are written in the prompt: <tool_call> and <tool_response>
                              tags (tags, the default), or a ```json fence and "Function output:" (json); a
                              request's "tool_format" overrides it. YAML: tool_format
  --no-tool-guard             Leave calls as the model writes them. By default a call of an offered function can only
                              become one that can be run; a request's "tool_guard" overrides it. YAML: tool_guard

Vision reader (rwkv7_vision_reader):
  --reader-reread-followup {off,last,auto,all,N}
                              A later question without images re-reads the conversation's images with it
                              (default auto: the ones it speaks of; when it does not say, as last, the latest
                              user message's images, and the one before an image that came alone; N: the N most
                              recent ones; all: every distinct one); a request's "reread_followup" overrides it
  --reader-reread / --no-reader-reread
                              An image-first message reads its images again after its text (default on:
                              trained readers gain, ~1.9k more positions per 1344x1344 image; --no-reader-reread
                              reads them once); a request's "reread" overrides it
  --reader-ask-again N        Images that come after their question (a function's screenshot) get it said again with
                              them, at most N tokens of it (default 256; 0: never). YAML: reader_ask_again
  --reader-max-images N       Image readings a conversation may have, re-reads included (default 64; above it
                              a request gets a 400 that says so). A long conversation costs prefill time, not
                              memory: the RWKV state is fixed, earlier turns come from the State Cache, and a
                              prefill puts at most 16 images through the tower at once. YAML: reader_max_images

Runtime:
  --device {auto,cuda,cpu,npu}    Compute device (default: auto)
  --dtype {fp32,fp16,bf16}    Model precision
  --max-batch-size N          Max batch size (default: 32)
  --prefill-chunk-size N      Chunked prefill block size (default: 512)
  --fused-block               Every block as one C++ call with fused kernels, in prefill and decoding (or
                              RWKVSERVE_FUSED_BLOCK=1): bit-identical, faster; bf16 on CUDA/ROCm, elsewhere
                              without effect; compiled at the first start; off by default
  --cuda-graph                Replay CUDA graphs for decode steps (captured at startup; off by default;
                              with --pp one graph per stage and batch size)
  --pp N                      Pipeline parallelism: each model's layers split across N GPUs in one process
                              (default 1). Without --gpus: N consecutive GPUs from the model's device; with
                              --gpus: the ids N at a time, one data-parallel worker per group
  --pp-layers N1,N2,...       Layers per pipeline stage (default: balanced by parameter bytes)
  --cuda-graph-sizes LIST     Captured decode batch sizes (default: 1-8, then steps of 8/16/32 up to
                              --max-batch-size); a batch pads to the next size, larger ones run eagerly.
                              Padding changes the matmul shapes, so padded steps are not bit-identical to
                              eager decoding; "all" captures every size 1..--max-batch-size (bit-identical,
                              longer startup: ~0.1 s per size; the graphs share one output buffer)

Server:
  --host HOST                 Listen address (default: 0.0.0.0)
  --port PORT                 Listen port (default: 8000)
  --gpus IDS                  Data-parallel GPU list (e.g. 0,1,2,3): one worker process per GPU (per group
                              of --pp GPUs), least outstanding requests + conversation affinity; one id
                              (one group) = serve on that GPU (those GPUs) in-process
  --dp-worker-threads N       CPU threads per data-parallel worker (default: OMP_NUM_THREADS if set, else
                              min(4, cores // workers); one thread per core per worker oversubscribes the CPU)
  --stop                      Stop running service and clean up resources
  --api-key KEY               API key for auth (repeatable)

State Cache:
  --max-cache-memory GB       State cache memory limit (default: 4.0)
  --cache-level LEVEL         Cache level: none / exact / prefix (default: prefix)
```

## Project Structure

```
rwkvserve/
├── models/            # RWKV model implementation (RWKV-7)
│   └── rwkv7/         #   Model definition, config, CUDA operators, pipeline.py (layer split)
├── inference/         # Inference engine
│   ├── scheduler_core.py    # Continuous Batching scheduler
│   ├── state_cache.py       # Trie-based State Cache
│   ├── pipeline.py          # Inference pipeline
│   └── structured_output.py # Structured output enforcement
├── api/               # OpenAI-compatible API server
│   ├── api_server.py        # FastAPI application
│   ├── async_serving_chat.py      # Chat completions handler
│   ├── async_serving_completion.py # Text completions handler
│   ├── tools.py            # Tool calls: requests to prompt text, replies to calls
│   ├── model_manager.py    # Multi-model management & routing
│   └── protocol.py         # Request / response protocol
├── entrypoints/       # Entrypoints
│   └── llm.py         #   LLM.generate() offline batch inference
├── reasoning/         # Reasoning output parsing
│   ├── base.py        #   Abstract parser & registry
│   └── deepseek_r1.py #   <think>...</think> parser
├── peft.py            # LoRA adapter loading & weight merging
├── sampling_params.py # Sampling parameters (vLLM-style)
├── outputs.py         # Output type definitions
├── cli/               # CLI tools
│   ├── serve.py       #   rwkvserve command
│   └── infer.py       #   rwkvserve-infer command
└── data/tokenizers/   # Tokenizer implementations
```

## Examples

The `examples/` directory provides ready-to-use scripts:

| Script | Description |
|--------|-------------|
| `start_server.sh` | Start the API server with LoRA and Reasoning config |
| `test_server.sh` | Test API endpoints with curl |
| `test_openai_sdk.py` | Test chat inference with OpenAI SDK |
| `test_llm_generate.py` | Test offline batch inference with LLM.generate() |

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Based on the official [RWKV-LM](https://github.com/BlinkDL/RWKV-LM) implementation
- API design aligned with [vLLM](https://github.com/vllm-project/vllm)
- Built with [FastAPI](https://fastapi.tiangolo.com/) and [PyTorch](https://pytorch.org/)
