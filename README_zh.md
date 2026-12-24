# RWKVServe

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

**高性能 RWKV 推理服务框架，对标 vLLM 设计，提供 OpenAI 兼容 API 与连续批处理能力。**

<p align="center">
  <a href="README.md">English</a>
</p>

## 特性

- **Continuous Batching** — 基于 SchedulerCore 的动态调度，短请求不会被长请求阻塞，支持 Chunked Prefill 控制显存峰值
- **OpenAI 兼容 API** — 完整实现 `/v1/chat/completions` 与 `/v1/completions`，可直接对接 OpenAI SDK
- **State Cache** — 基于 Trie 的前缀级状态缓存，加速重复前缀推理
- **LoRA 热加载** — 支持加载 LoRA 适配器并在线推理（vLLM 风格的 `--enable-lora --lora-modules name=path`）
- **Reasoning 输出** — 支持思考模式（`<think>...</think>`），分离推理过程与最终回答，兼容 `reasoning_content` 字段
- **工具调用** — 支持 OpenAI 的 `tools`、`tool_choice`、`tool_calls` 和 `tool` 消息，按 RWKV-7 G1 官方的函数调用格式书写，文本模型和视觉读图器都可用，支持流式
- **Data Parallel** — 每张 GPU 一个工作进程（文本模型连同其 LoRA 适配器、视觉读图器 checkpoint 均可）；请求发给在途请求最少的进程，同一对话的下一轮留在缓存了它的那张 GPU 上（`/dp/stats`；实机检查用 `benchmarks/dp_check.py`）
- **Pipeline Parallel** — 把一个模型的各层分到同一进程里的几张 GPU 上（`--pp N`），用于单卡放不下的模型；输出与单卡逐位相同；可与数据并行组合（`--gpus 0,1,2,3 --pp 2`），支持 State Cache、LoRA、视觉读图器和 CUDA graph（实机检查用 `benchmarks/pp_check.py`）
- **Multi-Model** — 同时部署多个模型，按 `model` 字段自动路由
- **Structured Output** — 通过 JSON Schema 约束生成输出格式
- **vLLM 风格 Python API** — `LLM.generate()` 离线批量推理，支持任意数量 prompt 的连续批处理
- **API Key 鉴权** — 支持多 Key 认证，兼容环境变量配置

## 安装

```bash
# 从源码安装
pip install -e .

# 安装结构化输出支持
pip install -e ".[structured-output]"

# 安装全部依赖（含开发工具）
pip install -e ".[all]"
```

GPU 算子在一台机器上第一次用到时现场编译，一共一两分钟，需要 `g++` 和 CUDA 的 `nvcc`。机器上没有 CUDA 工具包时，可以用 pip 装编译器，它和 PyTorch 自带的 CUDA 库放在一起，rwkvserve 会自己找到：

```bash
pip install "cuda-toolkit[nvcc]"
```

AMD 显卡上，同样的算子用 ROCm 的 `hipcc` 编译：先装好 ROCm 版 PyTorch 即可，不需要 `cuda-toolkit`。循环核为 AMD 单独写了一份（头大小为 64 的模型），在 Radeon PRO W7900D（RDNA 3）、ROCm 10.0 上测过。

一个编译器都没有时服务照常回答，只是退回纯 PyTorch，慢很多倍。

## 快速开始

### 1. 启动 API 服务

```bash
# 单模型
rwkvserve --model-path /path/to/model --max-batch-size 32

# 指定模型名称和精度
rwkvserve --model-path /path/to/model --model-name rwkv-7 --dtype bf16

# 多模型部署
rwkvserve \
    --model model1:/path/to/model1 \
    --model model2:/path/to/model2:cuda:0

# 数据并行（多 GPU）
rwkvserve --model model1:/path/to/model1 --gpus 0,1,2,3

# 流水线并行：一个模型的各层分到两张 GPU（单卡放不下的模型）
rwkvserve --model big:/path/to/rwkv7-13.3b.pth --gpus 0,1 --pp 2 --dtype bf16

# 两者组合：两个数据并行进程，每个把模型分到两张 GPU
rwkvserve --model big:/path/to/rwkv7-13.3b.pth --gpus 0,1,2,3 --pp 2 --dtype bf16
```

### 多 GPU 服务

**数据并行**（`--gpus 0,1,...`）：每张 GPU 一个工作进程，各自加载整个模型、有自己的引擎和 State Cache；请求发给在途最少的进程，
同一对话的下一轮发给缓存了它的进程。每个进程默认用 `min(4, 可用核数 // 进程数)` 个 CPU 线程（PyTorch intra-op），
`OMP_NUM_THREADS`、`RWKVSERVE_DP_WORKER_THREADS` 或 `--dp-worker-threads` 可覆盖。原因：spawn 出的进程里 PyTorch 默认每核一个线程，
N 个进程就把 CPU 超订 N 倍，发射 kernel 的 Python 循环抢不到核、GPU 空等（2 × RTX 5090、28 核、1.5B：每进程 28 线程时只有单卡的
0.42 倍，4 线程时 1.52 倍，输出不变）。

**流水线并行**（`--pp N`）：模型各层切成 N 段连续的层，每段一张 GPU，在同一进程里（`rwkvserve/models/rwkv7/pipeline.py`）。
- 放置：按参数字节数均衡分段（`--pp-layers 30,31` 可手动指定）；embedding 以及视觉读图器的视觉塔、读图器和前缀向量在第一张卡，
  `ln_out` 和 head 在最后一张卡。模型先加载到 CPU 再把各部分搬到各自的卡，所以不需要单卡放得下整个模型。
- 状态：每层的循环状态（att_x_prev、att_kv、ffn_x_prev）就在该层所在的卡上：连续批处理器每段一个状态池、槽位布局相同；
  State Cache（存在 CPU）的条目逐层装回各自的卡。跨段只传隐状态 `x` 和 `v_first`（第 0 层的 value，后面每层都要读）：
  每个分段点每步两次 `[batch, tokens, n_embd]` 拷贝，异步，不做主机同步。
- 精确性：与单卡同样的 kernel、同样的数值和形状，所以在同型号 GPU 上贪心输出与单卡逐位相同（CPU 测试逐位比较；
  `benchmarks/pp_check.py` 在 GPU 上检查）。
- 覆盖：prefill、分块 prefill、连续批处理、decode、State Cache（跨卡保存和恢复）、LoRA 适配器（分段之后在各层所在的卡上合并）、
  视觉读图器 checkpoint（图像上下文在每一段上镜像一份：后面各层的状态通道注入、该段各层的图像位置 LoRA；读图器读问题时每层的输出
  拷回第一张卡；读图 prefill 线程在每张卡上有自己的 stream），以及 `--cuda-graph`：每段、每个批大小一个 graph，按段依次重放，
  段间做边界拷贝（一个 graph 不能跨设备；结果与 eager 相同）。
- 与 `--gpus` 一起用：编号每 N 个一组，每组一个数据并行进程；进程内这一组按顺序看作 `cuda:0..N-1`
  （按组顺序设置 `CUDA_VISIBLE_DEVICES`，编号是本进程看到的序号）。
- 不支持：旧的 `rwkv7_vision` checkpoint（单设备）、旧的 decode 布局（`RWKVSERVE_LEGACY_DECODE=1`）、昇腾。

它带来的是容量，不是速度：各段依次执行，所以单条请求的 decode 速度约等于单卡（总工作量相同，外加边界拷贝），而每张卡只放 1/N 的权重和状态。
长 prompt 的 prefill 自己会有一点重叠：第 k+1 块的第一段只依赖第一段在第 k 块之后的状态，主机可以在第 k 块的后面几段还在跑时就把它排进去。
要让 decode 在多卡间重叠，需要同时有两个 decode 批在飞（vLLM 流水线并行的“虚拟引擎”做法）：批 A 在 GPU 1 上跑时批 B 在 GPU 0 上跑；
这要求异步采样（token 通过 event 拷回，而不是每步 `.tolist()`）、紧凑槽位的移动推迟到该批这一步结束之后、CUDA graph 支持每批不同的槽位偏移、
调度器在两个批之间交替。把一个 decode 批在一步之内拆成微批是不够的：decode 受读权重的带宽限制，每个微批都要再读一遍权重
（13.3B 在 2 × 5090 上：估算每段每个微批约 7 ms，13.3 GB ÷ 1.8 TB/s），只有在一步已经算力受限的批大小下才划算。两者目前都还没有实现。

张量并行（未实现；以后降低单条请求延迟时可以考虑）：每层的矩阵乘分到多张卡。RWKV-7 的 time mix 按 head 切：每张卡持有自己那些 head 的
receptance/key/value 行和 LoRA 输出（w、a、v、g），只对自己的 head 跑 WKV kernel 和按 head 的 group norm（循环状态 `att_kv` 也随 head 切开，
递推内部不需要通信），输出投影按行切（一次 all-reduce）；token shift 和 `x_prev` 需要完整的 `x`，all-reduce 之后每张卡都有。channel mix
就是常规 MLP 的切法：`key` 按列切（4 × n_embd 个隐单元分开），relu² 本地算，`value` 按行切（一次 all-reduce）。每层每步两次 all-reduce，
所以需要 NVLink 级别的带宽才划算；v_first 和 v 一样按 head 切。

### 2. 加载 LoRA 适配器

```bash
rwkvserve \
    --model-path /path/to/base_model \
    --enable-lora \
    --lora-modules my-lora=/path/to/lora_adapter
```

LoRA 权重在启动时合并到基础模型中，无额外推理开销。API 请求通过 `model` 字段选择适配器名称（如 `"my-lora"`）。

适配器里的每个张量都必须和基础模型对得上。对不上的（名字或形状不同、LoRA 矩阵缺了另一半、秩和设置里写的不一样）会报错并列出名字，一个都不合并。

### 3. 启用 Reasoning 模式

```bash
rwkvserve \
    --model-path /path/to/model \
    --enable-reasoning --reasoning-parser deepseek_r1
```

启用后，模型输出中的 `<think>...</think>` 内容会自动提取到 `reasoning_content` 字段，与 vLLM 的 reasoning 输出保持一致。

### 4. 使用 OpenAI SDK 调用

```python
from openai import OpenAI

client = OpenAI(api_key="dummy", base_url="http://localhost:8000/v1")

response = client.chat.completions.create(
    model="rwkv-7",
    messages=[{"role": "user", "content": "你好"}],
)
print(response.choices[0].message.content)

# 访问 reasoning_content（需服务端启用 --enable-reasoning）
msg = response.choices[0].message
if hasattr(msg, "reasoning_content") and msg.reasoning_content:
    print("思考过程:", msg.reasoning_content)
print("回答:", msg.content)
```

### 5. Python 离线批量推理（LLM.generate）

```python
from rwkvserve import LLM, SamplingParams

# 基础模型推理
llm = LLM(model="/path/to/model", max_batch_size=256, dtype="bf16")

# 带 LoRA 适配器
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

### 6. 命令行交互推理

```bash
# 单次推理
rwkvserve-infer --model /path/to/model --prompt "你好" --stream

# 交互式对话
rwkvserve-infer --model /path/to/model --chat
```

### 7. 视觉读图器：导出、启动和带图请求

用 `python -m rwkvtune.vision.reader.export` 导出的目录（冻结的官方 RWKV-7、冻结的 Qwen3.5 视觉塔和训练好的读图器）用同一个 `--model-path` 加载：

```bash
python -m rwkvtune.vision.reader.export --ckpt runs/reader/last.pt --qwen /path/to/Qwen3.5-0.8B \
    --rwkv /path/to/rwkv7-g1m-1.5b.pth --out ./reader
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
        {"type": "text", "text": "报错信息说了什么？"},                 # 问题在前，或图在前
        {"type": "image_url", "image_url": {"url": url}},
    ]}],
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},  # 打开思考；去掉这一行就直接作答
)
for chunk in stream:
    delta = chunk.choices[0].delta
    print(getattr(delta, "reasoning_content", None) or delta.content or "", end="", flush=True)
```

图片：PNG、JPEG、WebP 或 GIF 的 data URL（`data:image/png;base64,...`；GIF 只读第一帧），每张最多 20 MiB、5,000 万像素，一段对话默认最多读 64 次图（`--reader-max-images`；追问时的重读只用对话自己的图——包括后面才发的——留下的名额）。图按显示的方向读：带 EXIF 方向标记、像素横着存的照片（手机拍的）先转正；透明的地方垫白底（画的是浅色图案时垫黑底）。别的格式和 `http(s)://` 网址返回 400，错误信息里写明接受什么；服务端不去下载网址。在 GPU 上，加载时先读一张小图，第一次用到时才编译的 CUDA 内核（没编过的机器上要几分钟）在启动时编好，不会让第一个请求等。

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/v1/models` | 列出可用模型 |
| POST | `/v1/chat/completions` | 对话补全（支持流式） |
| POST | `/v1/completions` | 文本补全（支持流式） |
| GET | `/health` | 健康检查 |
| GET | `/docs` | Swagger API 文档 |

### 请求示例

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

### 工具调用

`/v1/chat/completions` 支持 OpenAI 的 `tools` 和 `tool_choice`（`"none"`、`"auto"`、`"required"` 或指定函数），以及带 `tool_calls` 的 assistant 消息和 `tool` 消息（内容可以是字符串或文字片段列表，视觉读图器还可以带图）。调用放在 `message.tool_calls` 里返回，流式时放在 `delta.tool_calls` 里（每个调用整块发送，普通文字不延迟），`finish_reason` 为 `"tool_calls"`。

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rwkv-7",
    "messages": [{"role": "user", "content": "奥斯陆现在天气怎么样？"}],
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

提示词按 RWKV-7 G1 的两种官方格式之一书写，用 `--tool-format`、YAML 键 `tool_format` 或请求里的 `"tool_format"` 选择：

| | 调用 | 调用的结果 |
|---|---|---|
| `tags`（默认） | `<tool_call>` 标签里的 JSON | 带 `<tool_response>` 标签的用户消息 |
| `json` | `` ```json `` 代码块里的 JSON | 用户消息 `Function output:` |

用 `tags` 时，RWKV-7 G1m 1.5B 能自己判断要不要调用：120 个小请求里，需要调用的有 67% 函数和参数都对，不需要的有 75% 直接用文字回答。用 `json` 时，除非 `tool_choice` 要求，它几乎不会调用（24 个里 1 个）；要求必须调用时，两种格式一样准。

- 工具以 JSON 列表写在系统消息里，排在客户端自己的系统消息之后。RWKV 的对话格式用空行分隔轮次，所以带工具的请求里，所有文字中的空行都会去掉。
- 不管设成哪种格式，两种写法的调用都能识别。能解析成 JSON、且函数名在 `tools` 里的才算调用；其余内容（代码、别的 JSON、被 `max_tokens` 截断的调用）一律按文字返回。请求不写 `max_tokens` 时默认 100，对调用来说偏小。
- 调用 `tools` 里的函数时，只能写成一个能执行的调用：JSON 完整，参数是这个函数自己的、必填的都在，值的类型对得上（字符串、布尔、`enum`、数组和对象，连同里面的元素和属性；该写数字的地方也放行字符串）。调哪个函数由模型自己定：它写了一个没有提供的函数名时，不会硬改成别的函数，回复按文字返回（`"required"` 和指定函数时，第一个调用一定是提供的函数）。调用之外的文字一律不动；模型自己写对的调用，逐 token 不变。模型自己打开的 `` ```json `` 代码块不受约束，因为里面可以是任何 JSON。用 `--no-tool-guard`、YAML 键 `tool_guard` 或请求里的 `"tool_guard": false` 关闭。
- `"required"` 和指定函数会替模型写好调用的开头，写到函数名为止（只有一个函数可调用时，写到参数为止）；提示词开了思考时，写在思考结束之后。
- 对视觉读图器来说，工具结果就是一条用户消息：带图就照常读图；不带图则和其他追问一样，带着这段文字把最近的图再读一遍（`"reread_followup": "off"` 可关闭）。
- 以下情况返回 HTTP 400：工具定义有误、`tool_choice` 无法识别、`tool` 消息找不到对应的调用、工具和 JSON 形式的 `response_format` 同时使用。

### 视觉区域

注册支持区域的视觉 runner 后，`/v1/chat/completions` 的 `image_url` 可以在内联图片 `url` 旁提供 `region`。坐标依次为相对整图归一化的左、上、右、下，例如 `[0.25, 0.5, 0.5, 0.75]`。视觉塔先编码整图，再取指定区域的特征。同一个请求可对相同图片指定多个不同区域。

### 视觉选项分数

向 `POST /v1/vision/choice-scores` 提交 `model`、`messages` 和 `choices`，选择已注册且支持评分的视觉 runner。`messages` 沿用视觉聊天的单条用户消息和内联图片。`choices` 需要 2 到 16 个不同的单 token 续写字符串。如果答案 token 包含前导空格，请按原样提交，例如 `[" A", " B"]`。返回值按请求顺序给出下一 token 的原始 logits，并记录提示 token 数。比较图片时保持问题和候选固定。自由生成继续使用 `/v1/chat/completions`。

## CLI 参数速查

```
rwkvserve [选项]

模型参数:
  --model-path PATH           模型目录路径
  --model-name NAME           API 中的模型名称（默认: rwkv-7）
  --model NAME:PATH[:DEVICE]  多模型配置（可多次使用）
  --model-config FILE         YAML 格式模型配置文件

LoRA 参数:
  --enable-lora               启用 LoRA 适配器
  --lora-modules NAME=PATH    LoRA 模块（可多次使用）

Reasoning 参数:
  --enable-reasoning          启用 reasoning 内容提取
  --reasoning-parser NAME     解析器名称（默认: deepseek_r1）

回复参数:
  --default-max-tokens N      请求没写长度上限时，一条回复最多多少个 token。YAML 键名 default_max_tokens
  --repetition-detection JSON 回复原地打转时提前结束，finish_reason 为 "repetition"（默认不检查）。
                              条件：结尾是同一段内容连着重复，这一段长 min_pattern_size 到 max_pattern_size 个
                              token，至少连着 min_count 次，合计至少 min_tokens 个 token，例如
                              '{"max_pattern_size": 160, "min_count": 4, "min_tokens": 48}'；
                              请求里的 "repetition_detection" 可覆盖。YAML 键名 repetition_detection

工具调用参数:
  --tool-format {json,tags}   调用和结果在提示词里的写法：<tool_call> 和 <tool_response> 标签（tags，默认），或
                              ```json 代码块和 "Function output:"（json）；请求里的 "tool_format" 可覆盖。
                              YAML 键名 tool_format
  --no-tool-guard             调用照模型写的原样返回。默认情况下，调用 tools 里的函数时只能写成能执行的样子
                              （JSON 完整、参数齐全）；请求里的 "tool_guard" 可覆盖。YAML 键名 tool_guard

视觉读图器参数（rwkv7_vision_reader）:
  --reader-reread-followup {off,last,auto,all,N}
                              当前的问题没有自己的图时，带着它把对话里的图再读一遍。默认 auto：问题点名了哪张
                              （“第二张截图里……”）就读哪张，说到好几张或更早的图（“哪张图”“两张有什么区别”）
                              就读最近 8 张；没说是哪张时读最近一条带图消息的图，那条只有一张时把它前面的一张也读上
                              （“现在修好了吗？”）；last：最近一条带图用户消息的图；N：最近 N 张
                              不同的图；all：之前出现过的每张图；off：不重读。
                              已经答过的追问在历史里只留文字；请求里的 "reread_followup" 可覆盖
  --reader-reread / --no-reader-reread
                              图在文字前的消息，读完文字后再带着文字把图读一遍（默认开：用 --reread-frac
                              训过的读图器明显受益，每张 1344x1344 的图多约 1.9k 个位置；--no-reader-reread
                              只读一遍）；请求里的 "reread" 可覆盖
  --reader-ask-again N        图在问题之后才到的（函数返回的截图；先说“请把图发来”，下一条才发的图），把那句问题
                              和图一起再说一遍，最多 N 个 token，更长的问题取开头和结尾（默认 256；0：不说）；
                              用户自己又写了话的那一条不动；请求里的 "ask_again" 可覆盖。YAML 键名 reader_ask_again
  --reader-max-images N       一段对话最多读多少次图，重读也算（默认 64；超过时请求返回 400 并说明）。长对话
                              花的是预填时间，不是显存：RWKV 状态大小固定，前面几轮来自状态缓存，一次预填
                              最多 16 张图过视觉塔。YAML 键名 reader_max_images

运行参数:
  --device {auto,cuda,cpu}    计算设备（默认: auto）
  --dtype {fp32,fp16,bf16}    模型精度
  --max-batch-size N          最大批大小（默认: 32）
  --prefill-chunk-size N      Chunked Prefill 块大小（默认: 512）
  --fused-block               每层合成一次 C++ 调用，用融合核，预填和解码都用（也可设 RWKVSERVE_FUSED_BLOCK=1）：
                              结果逐位相同，更快；只对 CUDA/ROCm 上的 bf16 起作用；第一次启动时编译；默认关
  --pp N                      流水线并行：每个模型的各层分到同一进程里的 N 张 GPU（默认 1）。不带 --gpus 时
                              从模型设备起连续 N 张；带 --gpus 时编号每 N 个一组，每组一个数据并行进程
  --pp-layers N1,N2,...       每段的层数（默认按参数字节数均衡）

服务参数:
  --host HOST                 监听地址（默认: 0.0.0.0）
  --port PORT                 监听端口（默认: 8000）
  --gpus IDS                  数据并行 GPU 列表（如 0,1,2,3）：每张 GPU（每组 --pp 张 GPU）一个工作进程，
                              按在途请求最少分配并保持对话亲和；只给一个编号（一组）则在该 GPU（这组 GPU）上进程内服务
  --dp-worker-threads N       每个数据并行进程的 CPU 线程数（默认：设置了 OMP_NUM_THREADS 就用它，否则
                              min(4, 核数 // 进程数)；每进程每核一个线程会超订 CPU）
  --stop                      停止运行中的服务并清理资源
  --api-key KEY               API Key 鉴权（可多次使用）

State Cache 参数:
  --max-cache-memory GB       状态缓存内存上限（默认: 4.0）
  --cache-level LEVEL         缓存级别: none / exact / prefix（默认: prefix）
```

## 项目结构

```
rwkvserve/
├── models/            # RWKV 模型实现（RWKV-7）
│   └── rwkv7/         #   模型定义、配置、CUDA 算子、pipeline.py（分层）
├── inference/         # 推理引擎
│   ├── scheduler_core.py    # Continuous Batching 调度器
│   ├── state_cache.py       # Trie-based State Cache
│   ├── pipeline.py          # 推理管线
│   └── structured_output.py # 结构化输出约束
├── api/               # OpenAI 兼容 API 服务
│   ├── api_server.py        # FastAPI 应用
│   ├── async_serving_chat.py      # Chat Completions
│   ├── async_serving_completion.py # Text Completions
│   ├── tools.py            # 工具调用：请求转成提示词文字，从回复里找出调用
│   ├── model_manager.py    # 多模型管理与路由
│   └── protocol.py         # 请求/响应协议定义
├── entrypoints/       # 入口
│   └── llm.py         #   LLM.generate() 离线批量推理
├── reasoning/         # Reasoning 输出解析
│   ├── base.py        #   解析器抽象基类与注册管理
│   └── deepseek_r1.py #   <think>...</think> 解析器
├── peft.py            # LoRA 适配器加载与权重合并
├── sampling_params.py # 采样参数（vLLM 风格）
├── outputs.py         # 输出类型定义
├── cli/               # CLI 工具
│   ├── serve.py       #   rwkvserve 命令
│   └── infer.py       #   rwkvserve-infer 命令
└── data/tokenizers/   # Tokenizer 实现
```

## 示例脚本

`examples/` 目录下提供了完整的使用示例：

| 脚本 | 说明 |
|------|------|
| `start_server.sh` | 启动 API 服务（含 LoRA 和 Reasoning 配置） |
| `test_server.sh` | 用 curl 测试各 API 端点 |
| `test_openai_sdk.py` | 使用 OpenAI SDK 测试对话推理 |
| `test_llm_generate.py` | 使用 LLM.generate() 测试离线批量推理 |

## 许可证

本项目基于 Apache License 2.0 许可。详见 [LICENSE](LICENSE)。

## 致谢

- 基于 [RWKV-LM](https://github.com/BlinkDL/RWKV-LM) 官方实现
- API 设计对标 [vLLM](https://github.com/vllm-project/vllm)
- 基于 [FastAPI](https://fastapi.tiangolo.com/) 和 [PyTorch](https://pytorch.org/) 构建
