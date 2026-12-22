"""Decode / prefill throughput of the serving engine (RWKVEngine, the path the API uses), and multimodal serving
throughput of a vision reader model through the real API path.

Decode: B requests are prefilled, then the engine is stepped (one token for each of the B sequences per step,
greedy sampling, nothing finishes) and tokens/s = B * steps / time. Prefill: one request of L prompt tokens in
chunks of --chunk, time to its first token. Runs against whichever rwkvserve is importable, so the same script
measures two checkouts (PYTHONPATH=<old checkout> / <new checkout>); with the new code, --legacy switches to the
previous gather/scatter decode path with per-sequence sampling (same as RWKVSERVE_LEGACY_DECODE=1), and
--cuda-graph replays captured CUDA graphs for the decode steps (captured when each engine is built).

Multimodal (--reader DIR --images PATH): the exported reader directory is served exactly as `rwkvserve --model-path
DIR` serves it (ModelConfig -> ModelManager -> ReaderChatService -> RWKVEngine), and N chat requests (one image +
question each, greedy) go through the FastAPI app in process (httpx ASGI transport, no sockets) at each concurrency
level: requests/s, latency percentiles, output tokens/s, image-prefill batch sizes, and whether the answers are the
same as at the first level. --url sends the same requests to a running server instead.

Examples:
  # real weights (official .pth or a model directory), bf16 on GPU
  python benchmarks/decode_bench.py --model /path/rwkv7-g1m-1.5b-20261130-ctx65536.pth
  python benchmarks/decode_bench.py --model /path/rwkv7-g1m-1.5b-20261130-ctx65536.pth --legacy
  python benchmarks/decode_bench.py --model /path/rwkv7-g1m-1.5b-20261130-ctx65536.pth --cuda-graph
  # random weights with the shapes of a size (tiny | 0.1b | 0.4b | 1.5b | 2.9b | 7.2b | 13.3b)
  python benchmarks/decode_bench.py --random 1.5b
  # correctness on the device: compact vs legacy greedy tokens on a mixed workload (new code only); with
  # --cuda-graph also graph vs eager (tokens on the mixed workload, and logits/states bit for bit per graph size)
  python benchmarks/decode_bench.py --random 1.5b --check --cuda-graph
  # fused element-wise decode ops (bit-identical): throughput, and the checks against the unfused eager decode
  python benchmarks/decode_bench.py --random 1.5b --fused-decode --cuda-graph
  python benchmarks/decode_bench.py --random 1.5b --check --cuda-graph --fused-decode
  # every block as one C++ call (bit-identical), decode and prefill; with --check / --check-decode against the module code
  python benchmarks/decode_bench.py --random 1.5b --fused-block
  # multimodal serving (a parquet with image + question columns, or a folder of images)
  python benchmarks/decode_bench.py --reader /path/reader_dir --images /path/mmstar.parquet --requests 64 \
      --concurrency 1,4,16,64
  python benchmarks/decode_bench.py --reader /path/reader_dir --images /path/mmstar.parquet --no-batch-prefill
  # CPU sanity run
  python benchmarks/decode_bench.py --random tiny --device cpu --dtype fp32 --batch-sizes 1,8,32 --prefill-lens 128,512
"""
import argparse
import asyncio
import gc
import inspect
import json
import os
import random
import sys
import time

import torch

SIZES = {   # n_layer, n_embd, dim_att_lora, dim_gate_lora, dim_mv_lora (rwkvserve/configs/models)
    "tiny": (4, 256, 32, 64, 32),
    "0.1b": (12, 768, 64, 128, 32),
    "0.4b": (24, 1024, 64, 128, 32),
    "1.5b": (24, 2048, 96, 256, 64),
    "2.9b": (32, 2560, 96, 320, 64),
    "7.2b": (32, 4096, 128, 480, 96),
    "13.3b": (61, 4096, 192, 384, 128),
}
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def random_model(size, device, dtype):
    """Random RWKV-7 of the given size, initialized directly on the device (no CPU copy)."""
    from rwkvserve.models.configuration import RWKVConfig
    from rwkvserve.models.rwkv7 import model as rwkv7
    n_layer, n_embd, d_att, d_gate, d_mv = SIZES[size]
    cfg = RWKVConfig(n_layer=n_layer, n_embd=n_embd, vocab_size=65536, head_size_a=64, dim_att_lora=d_att,
                     dim_gate_lora=d_gate, dim_mv_lora=d_mv, dim_ffn=4 * n_embd)
    ortho = rwkv7.RWKV7TimeMix._ortho_init
    rwkv7.RWKV7TimeMix._ortho_init = lambda self, x, scale: x
    try:
        with torch.device("meta"):
            model = rwkv7.RWKV7Model(cfg)
    finally:
        rwkv7.RWKV7TimeMix._ortho_init = ortho
    model = model.to_empty(device=device)
    g = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("ln0.weight", "ln1.weight", "ln2.weight", "ln_out.weight", "ln_x.weight")):
                p.fill_(1.0)
            elif name.endswith(".bias"):
                p.zero_()
            elif name.endswith("att.w0"):
                p.fill_(-5.0)   # slow decay: finite states over long runs
            else:
                p.normal_(0.0, 0.02, generator=g)
    return model.to(dtype).eval().requires_grad_(False)


def load_model(args):
    device, dtype = torch.device(args.device), DTYPES[args.dtype]
    if args.model:
        from rwkvserve.models import AutoModel
        return AutoModel.from_pretrained(args.model, device=args.device, dtype=dtype).eval().requires_grad_(False)
    return random_model(args.random, device, dtype)


def load_tokenizer():
    from rwkvserve.data.tokenizers import RWKVTokenizer, get_vocab_path
    tok = RWKVTokenizer(get_vocab_path())
    tok.eos_token_id = None   # throughput runs: nothing stops early
    return tok


OFF = {"fused_decode": False, "fused_block": False}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_engine(model, tok, batch, chunk, legacy, graph=False, graph_sizes=None, fused=None):
    from rwkvserve.engine.core import RWKVEngine
    kwargs = {}
    params = inspect.signature(RWKVEngine.__init__).parameters
    for option in ("fused_decode", "fused_block"):
        wanted = bool((fused or {}).get(option))
        if option in params:
            kwargs[option] = wanted
        elif wanted:
            raise SystemExit(f"--{option.replace('_', '-')} needs the new code")
    if "compact_state" in params:
        kwargs["compact_state"] = not legacy
    elif legacy:
        raise SystemExit("--legacy needs the new code (this rwkvserve has only the gather/scatter path)")
    if graph:
        if "cuda_graph" not in params:
            raise SystemExit("--cuda-graph needs the new code")
        kwargs.update(cuda_graph=True, cuda_graph_sizes=graph_sizes)
    return RWKVEngine(model, tok, max_batch_size=batch, max_prefill_tokens=max(chunk, 4096),
                      prefill_chunk_size=chunk, state_cache=None, **kwargs)


def prompt_ids(seed, n):
    rng = random.Random(seed)
    return [rng.randrange(300, 60000) for _ in range(n)]


async def _drain_prefill(engine):
    core = engine.scheduler_core
    while core.waiting_queue or core.prefilling_seqs or getattr(core, "pending_seqs", None):
        await engine.step()


def think_guards(tok, n):
    """Guards of n requests asked to think (rwkvserve.inference.think_guard), with the endings of the reader's chat
    service: replies end with a blank line or the end-of-document token."""
    from rwkvserve.inference.think_guard import ThinkGuard, ThinkTokens
    tokens = ThinkTokens(tok, stop=["\n\n"], stop_token_ids=[0])
    return [ThinkGuard(tokens) for _ in range(n)]


async def bench_decode(model, tok, batch, steps, warmup, legacy, prompt_len=16, graph=False, graph_sizes=None,
                       fused=None, think=False):
    t0 = time.perf_counter()
    engine = make_engine(model, tok, batch, 512, legacy, graph, graph_sizes, fused)
    capture_s = time.perf_counter() - t0
    guards = think_guards(tok, batch) if think else [None] * batch
    for i in range(batch):
        await engine.add_request(f"d{i}", prompt_ids(i, prompt_len),
                                 {"max_tokens": 1 << 30, "temperature": 0, "enforcer": guards[i]})
    await _drain_prefill(engine)
    for _ in range(warmup):
        await engine.step()
    device = engine.device
    sync(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        await engine.step()
    sync(device)
    dt = time.perf_counter() - t0
    assert len(engine.scheduler_core.running_seqs) == batch
    out = {"batch": batch, "tokens_per_s": batch * steps / dt, "ms_per_step": 1000 * dt / steps}
    if think:
        out["still_thinking"] = sum(g.closed_by is None for g in guards)
    graphs = getattr(engine.scheduler_core, "graphs", None)
    if graphs is not None:
        out["graph_replays"] = graphs.replays
        out["engine_build_s"] = capture_s
    return out


async def bench_prefill(model, tok, length, chunk, legacy, repeats=2, fused=None):
    engine = make_engine(model, tok, 1, chunk, legacy, fused=fused)
    best = None
    for r in range(repeats + 1):   # the first run warms up
        n = length if r else min(length, 2 * chunk)
        queue = await engine.add_request(f"p{r}", prompt_ids(100 + r, n), {"max_tokens": 1, "temperature": 0})
        sync(engine.device)
        t0 = time.perf_counter()
        while engine.scheduler_core.has_pending_work():
            await engine.step()
        sync(engine.device)
        dt = time.perf_counter() - t0
        assert not queue.empty()
        if r:
            best = dt if best is None else min(best, dt)
    return {"prompt_tokens": length, "chunk": chunk, "ms_to_first_token": 1000 * best,
            "prompt_tokens_per_s": length / best}


async def mixed_workload(model, tok, legacy, seed=0, steps=300, max_batch=16, chunk=64, graph=False,
                         graph_sizes=None, fused=None):
    """Greedy tokens of a workload with requests joining, finishing and being aborted at different steps."""
    rng = random.Random(seed)
    engine = make_engine(model, tok, max_batch, chunk, legacy, graph, graph_sizes, fused)
    queues, live, n = {}, [], 0
    for _ in range(steps):
        for _ in range(rng.choice([0, 0, 1, 2])):
            name = f"m{n}"
            n += 1
            queues[name] = await engine.add_request(
                name, prompt_ids(1000 + n, rng.randrange(1, 4 * chunk)),
                {"max_tokens": rng.randrange(1, 120), "temperature": 0})
            live.append(name)
        if live and rng.random() < 0.03:
            engine.abort_request(live.pop(rng.randrange(len(live))))
        await engine.step()
    while engine.scheduler_core.has_pending_work():
        await engine.step()
    out = {}
    for name, q in queues.items():
        toks = []
        while not q.empty():
            toks += q.get_nowait().token_ids
        out[name] = toks
    return out


def graph_bitwise_check(model, tok, sizes, fused):
    """One decode step per captured size, graph replay vs eager on identical random states: (size, logits equal,
    states equal) per size. Bit-for-bit equality is expected (same kernels, same shapes). The graphs are captured with the
    options ``fused``, the eager reference runs without them."""
    from rwkvserve.inference.scheduler_core import SchedulerCore, SequenceState
    if sizes == "all":
        sizes = list(range(1, 17))
    n = max(sizes)
    graph = SchedulerCore(model, tok, max_batch_size=n, cuda_graph=True, cuda_graph_sizes=sizes, **fused)
    eager = SchedulerCore(model, tok, max_batch_size=n, **OFF)
    out = []
    for size in graph.graphs.sizes:
        g = torch.Generator(device=model.emb.weight.device).manual_seed(size)
        for key, t in eager.state_pool.items():
            t.copy_(0.1 * torch.randn(t.shape, generator=g, device=t.device).to(t.dtype))
            graph.state_pool[key][:, :n].copy_(t)
        tokens = prompt_ids(size, size)
        seqs = [[SequenceState(seq_id=i, prompt_tokens=[1], last_token_id=t, slot_id=i) for i, t in enumerate(tokens)]
                for _ in range(2)]
        graph.running_seqs, eager.running_seqs = seqs
        with torch.no_grad():
            a = graph._decode_logits(seqs[0]).clone()
            b = eager._decode_logits(seqs[1])
        same_states = all(torch.equal(graph.state_pool[k][:, :size], eager.state_pool[k][:, :size])
                          for k in eager.state_pool)
        out.append((size, torch.equal(a, b), same_states, (a - b).abs().max().item()))
    graph.running_seqs, eager.running_seqs = [], []
    return out


def _set_fused(model, fused):
    from rwkvserve.models.rwkv7.model import RWKV7Block, RWKV7ChannelMix, RWKV7TimeMix
    for m in model.modules():
        if isinstance(m, (RWKV7TimeMix, RWKV7ChannelMix)):
            m.fused_decode = fused["fused_decode"]
        elif isinstance(m, RWKV7Block):
            m.fused_block = fused["fused_block"]


def decode_lockstep_check(model, tok, batch, steps, graph, graph_sizes, fused, seed=0):
    """Greedy decode of ``batch`` sequences for ``steps`` steps from identical random states, the candidate (with the
    options ``fused``, CUDA-graph replays if ``graph``) against the module code's eager decode, in lockstep: steps
    whose fp32 logits are bitwise equal, steps whose greedy tokens agree, and whether the final states are bitwise
    equal."""
    from rwkvserve.inference.scheduler_core import SchedulerCore, SequenceState
    n = max(batch, max(graph_sizes) if graph and graph_sizes and graph_sizes != "all" else batch)
    cand = SchedulerCore(model, tok, max_batch_size=n, cuda_graph=graph, cuda_graph_sizes=graph_sizes, **fused)
    ref = SchedulerCore(model, tok, max_batch_size=n, **OFF)
    g = torch.Generator(device=model.emb.weight.device).manual_seed(seed)
    for key, t in ref.state_pool.items():
        t.copy_(0.1 * torch.randn(t.shape, generator=g, device=t.device).to(t.dtype))
        cand.state_pool[key][:, :ref.pool_slots].copy_(t)
    tokens = prompt_ids(seed, batch)
    seqs = [[SequenceState(seq_id=i, prompt_tokens=[1], last_token_id=t, slot_id=i) for i, t in enumerate(tokens)]
            for _ in range(2)]
    cand.running_seqs, ref.running_seqs = seqs
    same_logits = same_tokens = 0
    first_diff = None
    for step in range(steps):
        _set_fused(model, fused)
        a = cand._decode_logits(seqs[0]).clone()
        _set_fused(model, OFF)
        b = ref._decode_logits(seqs[1])
        same_logits += torch.equal(a, b)
        ta, tb = a.argmax(-1).tolist(), b.argmax(-1).tolist()
        same_tokens += ta == tb
        if first_diff is None and not torch.equal(a, b):
            first_diff = (step, (a - b).abs().max().item())
        for s0, s1, x0, x1 in zip(seqs[0], seqs[1], ta, tb):
            s0.last_token_id, s1.last_token_id = x0, x1
    same_states = all(torch.equal(cand.state_pool[k][:, :batch], ref.state_pool[k][:, :batch]) for k in ref.state_pool)
    cand.running_seqs, ref.running_seqs = [], []
    _set_fused(model, dict.fromkeys(OFF))
    return {"batch": batch, "graph": graph, "steps": steps, "logits_equal_steps": same_logits,
            "token_equal_steps": same_tokens, "final_states_equal": same_states, "first_diff": first_diff,
            "graph_replays": cand.graphs.replays if cand.graphs is not None else 0}


def compare_tokens(new, old, label):
    same = sum(new[k] == old[k] for k in new)
    n_tok = sum(len(v) for v in new.values())
    print(f"check: {same}/{len(new)} requests identical ({n_tok} tokens) {label}")
    for k in new:
        if new[k] != old[k]:
            i = next((j for j, (a, b) in enumerate(zip(new[k], old[k])) if a != b), None)
            print(f"  {k}: first difference at token {i} (lengths {len(new[k])}, {len(old[k])})")
            break
    return {"identical": same, "requests": len(new), "tokens": n_tok}


# ------------------------------------------------------------------------------------------ multimodal serving
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")


def image_data_url(raw: bytes) -> str:
    """Data URL the API accepts (PNG / JPEG / WebP, at most 8 MiB): the original bytes when possible."""
    import base64
    import io
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as im:
        fmt = im.format
        if fmt not in ("PNG", "JPEG", "WEBP") or len(raw) > 8 * 1024 * 1024:
            buf = io.BytesIO()
            rgb = im.convert("RGB")
            if len(raw) > 8 * 1024 * 1024:
                rgb.save(buf, format="JPEG", quality=92)
                fmt = "JPEG"
            else:
                rgb.save(buf, format="PNG")
                fmt = "PNG"
            raw = buf.getvalue()
    mime = {"PNG": "png", "JPEG": "jpeg", "WEBP": "webp"}[fmt]
    return f"data:image/{mime};base64," + base64.b64encode(raw).decode("ascii")


def load_cases(args):
    """[(question, image bytes)] from --images: parquet file(s) (image column: bytes or {"bytes": ...}; question
    column: question / prompt / query, or --question) or a folder of images (questions from --questions or
    <folder>/questions.jsonl lines {"image": file name, "question": ...}, else --question)."""
    cases = []
    for path in [p for p in args.images.split(",") if p]:
        if path.endswith(".parquet"):
            import pyarrow.parquet as pq
            rows = pq.read_table(path).to_pylist()
            for r in rows:
                img = r[args.image_column]
                img = img["bytes"] if isinstance(img, dict) else img
                q = args.question or next((r[c] for c in ("question", "prompt", "query", "text")
                                           if isinstance(r.get(c), str) and r[c].strip()), None)
                cases.append((q or "Describe the image in one sentence.", img))
        else:
            qfile = args.questions or os.path.join(path, "questions.jsonl")
            questions = {}
            if os.path.isfile(qfile):
                with open(qfile, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            row = json.loads(line)
                            questions[os.path.basename(row["image"])] = row["question"]
            for name in sorted(os.listdir(path)):
                if name.lower().endswith(IMAGE_SUFFIXES):
                    with open(os.path.join(path, name), "rb") as f:
                        raw = f.read()
                    cases.append((args.question or questions.get(name) or "Describe the image in one sentence.", raw))
    if not cases:
        raise SystemExit(f"no images found in {args.images}")
    rng = random.Random(args.seed)
    rng.shuffle(cases)
    return cases[:args.requests]


def chat_bodies(cases, args, model_name):
    bodies = []
    for q, raw in cases:
        image = {"type": "image_url", "image_url": {"url": image_data_url(raw)}}
        text = {"type": "text", "text": q}
        content = [image, text] if args.image_first else [text, image]
        bodies.append({"model": model_name, "messages": [{"role": "user", "content": content}],
                       "temperature": 0, "max_tokens": args.max_tokens})
    return bodies


async def run_level(client, bodies, concurrency):
    """All requests with at most ``concurrency`` in flight (closed loop). Returns answers, latencies, wall time."""
    sem = asyncio.Semaphore(concurrency)
    answers, latencies, tokens = [None] * len(bodies), [0.0] * len(bodies), [0] * len(bodies)

    async def one(i, body):
        async with sem:
            t0 = time.perf_counter()
            r = await client.post("/v1/chat/completions", json=body)
            latencies[i] = time.perf_counter() - t0
            if r.status_code != 200:
                answers[i] = f"<HTTP {r.status_code}: {r.text[:200]}>"
                return
            data = r.json()
            answers[i] = data["choices"][0]["message"]["content"]
            tokens[i] = data["usage"]["completion_tokens"]

    t0 = time.perf_counter()
    await asyncio.gather(*[one(i, b) for i, b in enumerate(bodies)])
    return answers, latencies, tokens, time.perf_counter() - t0


def pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


async def bench_multimodal(args):
    import httpx
    levels = [int(x) for x in args.concurrency.split(",") if x]
    cases = load_cases(args)
    runner = None
    if args.url:
        client = httpx.AsyncClient(base_url=args.url, timeout=3600)
        model_name = args.model_name or (await client.get("/v1/models")).json()["data"][0]["id"]
        bodies = chat_bodies(cases, args, model_name)
        context = None
    else:
        os.environ["RWKVSERVE_READER_BATCH"] = "0" if args.no_batch_prefill else "1"
        os.environ["RWKVSERVE_READER_STREAM"] = "0" if args.no_prefill_stream else "1"
        from rwkvserve.api import api_server
        from rwkvserve.api.api_server import create_app
        from rwkvserve.api.model_manager import ModelConfig
        from rwkvserve.inference.cuda_graph import parse_sizes
        model_name = "reader"
        config = ModelConfig(name=model_name, path=args.reader, device=args.device, dtype=args.dtype,
                             max_batch_size=args.max_batch_size, cuda_graph=args.cuda_graph,
                             cuda_graph_sizes=parse_sizes(args.cuda_graph_sizes),
                             engine_kwargs={"fused_block": True} if args.fused_block else {})
        cache = {"cache_level": "prefix" if args.cache else "none", "max_cache_memory_gb": 4.0,
                 "cache_first_message": False}
        app = create_app(models=[config], cache_config=cache)
        runner = api_server.model_manager.get_loaded_model(model_name).chat_service.runner
        bodies = chat_bodies(cases, args, model_name)
        context = app.router.lifespan_context(app)
        await context.__aenter__()
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bench", timeout=3600)
    print(f"multimodal: {len(bodies)} requests, max_tokens {args.max_tokens}, "
          f"{'image first' if args.image_first else 'question first'}, "
          + (f"server {args.url}" if args.url else
             f"in-process, batch prefill {'off' if args.no_batch_prefill else 'on'}, prefill stream "
             f"{'off' if args.no_prefill_stream or args.device == 'cpu' else 'on'}, cuda graph "
             f"{'on' if args.cuda_graph else 'off'}, state cache {'on' if args.cache else 'off'}"))
    results = []
    try:
        if args.warmup_requests:
            warm = bodies[:args.warmup_requests]
            t0 = time.perf_counter()
            await run_level(client, warm, max(levels))
            print(f"warm-up: {len(warm)} requests at concurrency {max(levels)} in {time.perf_counter() - t0:.1f}s")
        first = None
        for c in levels:
            stats0 = dict(runner.batcher.stats) if runner is not None and runner.batch_prefill else None
            answers, lat, toks, wall = await run_level(client, bodies, c)
            r = {"concurrency": c, "requests": len(bodies), "wall_s": wall, "requests_per_s": len(bodies) / wall,
                 "latency_mean_s": sum(lat) / len(lat), "latency_p50_s": pct(lat, 0.5),
                 "latency_p90_s": pct(lat, 0.9), "latency_max_s": max(lat),
                 "output_tokens_per_s": sum(toks) / wall,
                 "errors": sum(a.startswith("<HTTP") for a in answers)}
            if stats0 is not None:
                s1 = runner.batcher.stats
                n_b = s1["batches"] - stats0["batches"]
                r["prefill_batches"] = n_b
                r["prefill_jobs_per_batch"] = (s1["jobs"] - stats0["jobs"]) / max(1, n_b)
                r["prefill_busy_s"] = s1["seconds"] - stats0["seconds"]
            if first is None:
                first = answers
            r["same_answers_as_first_level"] = sum(a == b for a, b in zip(answers, first))
            results.append(r)
            print(f"concurrency {c:3d}: {r['requests_per_s']:6.2f} req/s  wall {wall:7.2f}s  latency mean "
                  f"{r['latency_mean_s']:.2f}s p50 {r['latency_p50_s']:.2f}s p90 {r['latency_p90_s']:.2f}s  "
                  f"{r['output_tokens_per_s']:7.1f} out tok/s"
                  + (f"  prefill batches {r['prefill_batches']} (x{r['prefill_jobs_per_batch']:.1f}, busy "
                     f"{r['prefill_busy_s']:.1f}s)" if "prefill_batches" in r else "")
                  + f"  same answers {r['same_answers_as_first_level']}/{len(bodies)}"
                  + (f"  ERRORS {r['errors']}" if r["errors"] else ""))
        if args.show_answers:
            for (q, _), a in zip(cases, first):
                print(f"  {q[:60]!r} -> {a[:80]!r}")
    finally:
        await client.aclose()
        if context is not None:
            await context.__aexit__(None, None, None)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="official RWKV-7 .pth (or model directory)")
    src.add_argument("--random", choices=sorted(SIZES), help="random weights of this size")
    src.add_argument("--reader", help="multimodal serving: reader directory (python -m rwkvtune.vision.reader.export)")
    src.add_argument("--url", help="multimodal serving against a running server (e.g. http://127.0.0.1:8000)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=sorted(DTYPES))
    ap.add_argument("--batch-sizes", default="1,8,32,64,128")
    ap.add_argument("--prefill-lens", default="512,2048,8192")
    ap.add_argument("--chunk", type=int, default=512, help="prefill chunk size (serving default 512)")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--legacy", action="store_true", help="previous gather/scatter decode path (new code only)")
    ap.add_argument("--check", action="store_true",
                    help="compare compact vs legacy greedy tokens on a mixed workload on this device (with "
                         "--cuda-graph also graph vs eager)")
    ap.add_argument("--think", action="store_true",
                    help="decode requests asked to think: each has a guard that keeps its reply from ending inside "
                         "the block")
    ap.add_argument("--cuda-graph", action="store_true", help="CUDA-graph decode steps")
    ap.add_argument("--fused-decode", action="store_true",
                    help="fused element-wise decode ops (torch.compile, bit-identical); with --check: compared "
                         "against the unfused eager decode")
    ap.add_argument("--fused-block", action="store_true",
                    help="every block as one C++ call with fused kernels, in decode and prefill (bit-identical); with "
                         "--check: compared against the module code")
    ap.add_argument("--cuda-graph-sizes", default=None,
                    help="captured batch sizes (default ladder; padded, not bit-identical to eager) or 'all' (every "
                         "size up to the batch: bit-identical)")
    ap.add_argument("--check-decode", default=None,
                    help="batch sizes (e.g. 1,8,64): decode (with --fused-decode: fused ops; with --cuda-graph: graph "
                         "replays) vs the unfused eager decode in lockstep, logits bit for bit over --check-steps "
                         "greedy steps")
    ap.add_argument("--check-steps", type=int, default=300)
    ap.add_argument("--json", help="also write the results here")
    mm = ap.add_argument_group("multimodal serving (--reader / --url)")
    mm.add_argument("--images", help="parquet file(s) (comma-separated) or a folder of images")
    mm.add_argument("--questions", help="folder mode: jsonl lines {\"image\": name, \"question\": ...}")
    mm.add_argument("--question", help="the question for every image (default: from the data)")
    mm.add_argument("--image-column", default="image")
    mm.add_argument("--requests", type=int, default=64)
    mm.add_argument("--concurrency", default="1,4,16,64")
    mm.add_argument("--max-tokens", type=int, default=16)
    mm.add_argument("--max-batch-size", type=int, default=64, help="engine slots")
    mm.add_argument("--image-first", action="store_true", help="image before the question")
    mm.add_argument("--cache", action="store_true",
                    help="keep the State Cache on (off: every request prefills its image, also on repeats)")
    mm.add_argument("--no-batch-prefill", action="store_true", help="image prefills one at a time (previous code)")
    mm.add_argument("--no-prefill-stream", action="store_true", help="batched prefills on the default stream")
    mm.add_argument("--warmup-requests", type=int, default=None,
                    help="requests sent once before measuring (default: all of them, at the highest concurrency)")
    mm.add_argument("--model-name", help="--url: model name (default: the first of /v1/models)")
    mm.add_argument("--seed", type=int, default=0, help="request order")
    mm.add_argument("--show-answers", action="store_true")
    args = ap.parse_args()

    if args.reader or args.url:
        if not args.images:
            ap.error("--images is required with --reader / --url")
        if args.warmup_requests is None:
            args.warmup_requests = args.requests
        results = asyncio.run(bench_multimodal(args))
        if args.json:
            with open(args.json, "w") as f:
                json.dump({"args": vars(args), "multimodal": results}, f, indent=1)
        return

    import rwkvserve
    model, tok = load_model(args), load_tokenizer()
    print(f"rwkvserve: {os.path.dirname(rwkvserve.__file__)}")
    print(f"model: {args.model or 'random ' + args.random}  layers={model.config.n_layer} "
          f"n_embd={model.config.n_embd}  {args.dtype} on {args.device}"
          f"  path={'legacy (gather/scatter)' if args.legacy else 'default'}"
          f"{'  cuda graph' if args.cuda_graph else ''}{'  fused decode' if args.fused_decode else ''}"
          f"{'  fused block' if args.fused_block else ''}")
    if args.device.startswith("cuda"):
        print(f"gpu: {torch.cuda.get_device_name()}  torch {torch.__version__}")
    results = {"args": vars(args), "decode": [], "prefill": []}
    from rwkvserve.inference.cuda_graph import parse_sizes
    graph_sizes = parse_sizes(args.cuda_graph_sizes)
    fz = {"fused_decode": args.fused_decode, "fused_block": args.fused_block}

    with torch.no_grad():
        if args.check:
            tag = " (fused vs unfused eager)" if any(fz.values()) else ""
            new = asyncio.run(mixed_workload(model, tok, legacy=False))
            old = asyncio.run(mixed_workload(model, tok, legacy=True))
            results["check"] = compare_tokens(new, old, "compact vs legacy")
            if any(fz.values()):
                fused = asyncio.run(mixed_workload(model, tok, legacy=False, fused=fz))
                results["check_fused"] = compare_tokens(fused, new, "fused vs unfused eager")
            if args.cuda_graph:
                graph = asyncio.run(mixed_workload(model, tok, legacy=False, graph=True, graph_sizes=graph_sizes,
                                                   fused=fz))
                results["check_graph"] = compare_tokens(graph, new, "cuda graph (padded sizes) vs eager" + tag)
                exact = asyncio.run(mixed_workload(model, tok, legacy=False, graph=True,
                                                   graph_sizes=list(range(1, 17)), fused=fz))
                results["check_graph_exact"] = compare_tokens(exact, new,
                                                              "cuda graph (every size 1..16) vs eager" + tag)
                bits = graph_bitwise_check(model, tok, graph_sizes or [1, 2, 3, 4, 8, 16, 32, 64], fused=fz)
                for size, same_logits, same_states, diff in bits:
                    print(f"  graph size {size:3d}: logits {'bitwise equal' if same_logits else f'DIFFER (max {diff:.3g})'}"
                          f", states {'bitwise equal' if same_states else 'DIFFER'}")
                results["check_graph_bitwise"] = bits

        if args.check_decode:
            results["check_decode"] = []
            for b in [int(x) for x in args.check_decode.split(",") if x]:
                r = decode_lockstep_check(model, tok, b, args.check_steps, args.cuda_graph, graph_sizes, fz)
                results["check_decode"].append(r)
                print(f"check-decode batch {b:3d}{' cuda graph' if args.cuda_graph else ' eager'}"
                      f"{' fused' if any(fz.values()) else ''} vs eager: logits bitwise "
                      f"equal in {r['logits_equal_steps']}/{r['steps']} steps, tokens equal in "
                      f"{r['token_equal_steps']}/{r['steps']}, final states "
                      f"{'bitwise equal' if r['final_states_equal'] else 'DIFFER'}"
                      + (f", first difference at step {r['first_diff'][0]} (max {r['first_diff'][1]:.3g})"
                         if r["first_diff"] else "")
                      + (f" (graph replays {r['graph_replays']})" if args.cuda_graph else ""))
                gc.collect()
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()

        for b in [int(x) for x in args.batch_sizes.split(",") if x]:
            if args.device.startswith("cuda"):
                gc.collect()   # the previous engine (its state pool and CUDA graphs sit in a reference cycle)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            r = asyncio.run(bench_decode(model, tok, b, args.steps, args.warmup, args.legacy,
                                         graph=args.cuda_graph, graph_sizes=graph_sizes, fused=fz, think=args.think))
            if args.device.startswith("cuda"):
                r["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
            results["decode"].append(r)
            print(f"decode  batch {b:4d}: {r['tokens_per_s']:10.1f} tok/s  {r['ms_per_step']:8.2f} ms/step"
                  + (f"  peak {r['peak_mem_gb']:.1f} GB" if "peak_mem_gb" in r else "")
                  + (f"  (graph replays {r['graph_replays']}, engine built in {r['engine_build_s']:.1f}s)"
                     if "graph_replays" in r else "")
                  + (f"  ({r['still_thinking']} of {b} still thinking)" if args.think else ""))

        for n in [int(x) for x in args.prefill_lens.split(",") if x]:
            r = asyncio.run(bench_prefill(model, tok, n, args.chunk, args.legacy, fused=fz))
            results["prefill"].append(r)
            print(f"prefill {n:6d} tokens (chunk {args.chunk}): {r['ms_to_first_token']:9.1f} ms to first token"
                  f"  {r['prompt_tokens_per_s']:10.1f} tok/s")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
