"""Check data-parallel serving on real GPUs: answers identical to one GPU, throughput with 1 vs N GPUs.

  python benchmarks/dp_check.py --model /path/to/reader_dir --gpus 0,1
  python benchmarks/dp_check.py --model /path/to/rwkv7-g1m-1.5b.pth --gpus 0,1 --dtype bf16
  (a text model: a serving directory, or a bare official .pth, served with the bundled RWKV vocabulary)

Two phases, each through ModelManager.load_model (the objects ``rwkvserve --gpus`` serves; no HTTP server):
  1. data parallel on --gpus (one worker process per GPU);
  2. one GPU (the first of --gpus), in this process (``rwkvserve`` without --gpus).
Each phase: K fixed greedy requests one at a time (text models: varied prompts, a system prompt, a long prompt,
multi-turn; readers: one image question first / image first, two images, text only, a two-turn conversation whose
second turn reuses the first turn's image state, an image in a later turn), the first few again streamed, then a
closed-loop load of --requests distinct requests with --concurrency in flight (after a warm-up), then shutdown.

Checks (one PASS/FAIL line each; exit code 1 on any FAIL):
  exact     the K sequential answers (text, finish reason, usage) are identical. One request at a time, each runs
            alone in its engine on both sides: the same computation (same GPU model assumed). A difference is a
            data-parallel bug (or GPUs of different models).
  stream    streamed text = non-streamed text in each phase, and the data-parallel stream = the one-GPU stream.
  load      every load request of both phases answered (no error, nothing past --timeout).
  spread    every worker served at least 1/(2N) of the load.
  speedup   data-parallel requests/s >= --min-speedup x one GPU (default 0.75 x N).
  shutdown  the workers exited with code 0 and nothing of them is left running.
INFO lines: load-time answers equal to the one-GPU load answers (not a check: batches of different composition
round differently in bf16, so some greedy answers drift on any engine), throughput, latency, per-worker counts,
startup time.

--images DIR uses your images (png/jpg/webp, sorted) instead of synthetic ones; --trust-images lifts the API's
per-image size limits (8 MiB, 20 M pixels) in this process and in every worker (RWKVSERVE_DP_WORKER_INIT).
--init module:function runs a setup function here and in every worker (e.g. the tests' fake vision tower);
--device cpu is a dry run of this script on the CPU (tiny test models; no speedup check).
"""
import argparse
import asyncio
import base64
import gc
import io
import json
import multiprocessing
import os
import shutil
import statistics
import sys
import tempfile
import time

QUESTIONS = ["What is in this image?", "How many shapes are there?", "Describe the colours.",
             "What is in the top left corner?", "Read the text in the image.", "Which shape is the largest?"]
TOPICS = ["the water cycle", "binary search", "why the sky is blue", "a haiku about autumn", "the French revolution",
          "how vaccines work", "recursion in Python", "the rules of chess", "photosynthesis", "TCP vs UDP",
          "compound interest", "the Pythagorean theorem"]


# ---------------------------------------------------------------------------------------------- inputs
def trust_images(rank=None):
    """Lift rwkvserve's per-image request guards (a worker_init too: module settings do not reach workers)."""
    from rwkvserve.api import vision_chat
    vision_chat.MAX_IMAGE_BYTES = 1 << 30
    vision_chat.MAX_IMAGE_PIXELS = 1 << 40


def synthetic_images(n):
    """Deterministic PNGs: shapes and text on coloured backgrounds, several sizes."""
    import random
    from PIL import Image, ImageDraw
    sizes = [(448, 448), (640, 480), (480, 640), (800, 600), (512, 384), (1024, 768)]
    out = []
    for i in range(n):
        rng = random.Random(i)
        w, h = sizes[i % len(sizes)]
        image = Image.new("RGB", (w, h), tuple(rng.randrange(256) for _ in range(3)))
        draw = ImageDraw.Draw(image)
        for _ in range(rng.randrange(2, 7)):
            x0, y0 = rng.randrange(w - 60), rng.randrange(h - 60)
            box = [x0, y0, x0 + rng.randrange(30, w // 2), y0 + rng.randrange(30, h // 2)]
            colour = tuple(rng.randrange(256) for _ in range(3))
            (draw.ellipse if rng.random() < 0.5 else draw.rectangle)(box, fill=colour)
        draw.text((10, 10), f"Sample {i}: {rng.randrange(1000)}", fill=(0, 0, 0))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        out.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
    return out


def folder_images(folder, n):
    from PIL import Image
    kinds = {"PNG": "png", "JPEG": "jpeg", "WEBP": "webp"}
    out = []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            continue
        raw = open(os.path.join(folder, name), "rb").read()
        with Image.open(io.BytesIO(raw)) as im:
            fmt = im.format
            if fmt not in kinds:
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="PNG")
                raw, fmt = buf.getvalue(), "PNG"
        out.append(f"data:image/{kinds[fmt]};base64," + base64.b64encode(raw).decode("ascii"))
        if len(out) == n:
            break
    if not out:
        raise SystemExit(f"No png/jpg/webp images in {folder}")
    return out


def img(url):
    return {"type": "image_url", "image_url": {"url": url}}


def txt(text):
    return {"type": "text", "text": text}


def reader_conversations(images, k, tag=""):
    """k message lists covering the served formats; a two-turn conversation is two consecutive entries."""
    out = []
    i = 0
    while len(out) < k:
        a, b = images[i % len(images)], images[(i + 1) % len(images)]
        q = tag + QUESTIONS[i % len(QUESTIONS)]
        kind = i % 6
        if kind == 0:
            out.append([{"role": "user", "content": [txt(q), img(a)]}])
        elif kind == 1:
            out.append([{"role": "user", "content": [img(a), txt(q)]}])
        elif kind == 2:
            out.append([{"role": "user", "content": [txt(tag + "Compare the two images."), img(a), img(b)]}])
        elif kind == 3:
            out.append([{"role": "user", "content": tag + "Name three colours of the rainbow."}])
        elif kind == 4:
            turn1 = [{"role": "user", "content": [txt(q), img(a)]}]
            out.append(turn1)
            out.append(turn1 + [{"role": "assistant", "content": "I see several shapes."},
                                {"role": "user", "content": "Which one is closest to the centre?"}])
        else:
            out.append([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"},
                        {"role": "user", "content": [img(b), txt(q)]}])
        i += 1
    return out[:k]


def text_conversations(k, tag=""):
    out = []
    i = 0
    while len(out) < k:
        topic = TOPICS[i % len(TOPICS)]
        kind = i % 5
        if kind == 0:
            out.append([{"role": "user", "content": f"{tag}Explain {topic} briefly."}])
        elif kind == 1:
            out.append([{"role": "system", "content": "You are a concise assistant."},
                        {"role": "user", "content": f"{tag}Tell me about {topic}."}])
        elif kind == 2:   # longer than one prefill chunk
            out.append([{"role": "user", "content": f"{tag}Summarise this: " + f"Notes on {topic}. " * 300}])
        elif kind == 3:
            turn1 = [{"role": "user", "content": f"{tag}What is {topic}?"}]
            out.append(turn1)
            out.append(turn1 + [{"role": "assistant", "content": "It is an interesting subject."},
                                {"role": "user", "content": "Give one example."}])
        else:
            out.append([{"role": "user", "content": f"{tag}写一句关于{topic}的话。"}])
        i += 1
    return out[:k]


def text_model_dir(path, work):
    """A serving directory for a bare official .pth (the weights linked, the bundled RWKV vocabulary)."""
    if os.path.isdir(path):
        return path
    import rwkvserve
    os.symlink(os.path.abspath(path), os.path.join(work, "model.pth"))
    shutil.copy(os.path.join(os.path.dirname(rwkvserve.__file__), "data", "tokenizers", "vocab",
                             "rwkv_vocab_v20230424.txt"), work)
    return work


# ---------------------------------------------------------------------------------------------- requests
def body(model, messages, max_tokens, **kw):
    return {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens} | kw


async def ask(service, request_body, timeout):
    from rwkvserve.api.protocol import ChatCompletionRequest, ErrorResponse
    t0 = time.perf_counter()
    try:
        r = await asyncio.wait_for(service.create_chat_completion(ChatCompletionRequest(**request_body)), timeout)
    except Exception as error:   # noqa: B902 - reported
        return {"error": f"{type(error).__name__}: {error}", "seconds": time.perf_counter() - t0}
    if isinstance(r, ErrorResponse):
        return {"error": f"ErrorResponse: {r.message}", "seconds": time.perf_counter() - t0}
    c = r.choices[0]
    return {"content": c.message.content, "reasoning": c.message.reasoning_content, "finish": c.finish_reason,
            "usage": r.usage.model_dump(), "seconds": time.perf_counter() - t0}


async def ask_stream(service, request_body, timeout):
    from rwkvserve.api.protocol import ChatCompletionRequest, ErrorResponse

    async def go():
        r = await service.create_chat_completion(ChatCompletionRequest(**request_body, stream=True))
        if isinstance(r, ErrorResponse):
            return {"error": f"ErrorResponse: {r.message}"}
        text, finish, done = "", None, False
        async for event in r:
            data = event[len("data: "):].strip()
            if data == "[DONE]":
                done = True
                continue
            choice = json.loads(data)["choices"][0]
            text += choice["delta"].get("content") or ""
            finish = choice["finish_reason"] or finish
        return {"content": text, "finish": finish, "done": done}
    try:
        return await asyncio.wait_for(go(), timeout)
    except Exception as error:   # noqa: B902 - reported
        return {"error": f"{type(error).__name__}: {error}"}


async def run_load(service, bodies, concurrency, timeout):
    gate = asyncio.Semaphore(concurrency)

    async def one(b):
        async with gate:
            return await ask(service, b, timeout)
    t0 = time.perf_counter()
    results = await asyncio.gather(*[one(b) for b in bodies])
    return results, time.perf_counter() - t0


# ---------------------------------------------------------------------------------------------- phases
async def phase(label, config, args, fixed, warm, load):
    from rwkvserve.api.model_manager import ModelManager
    cache = {"cache_level": args.cache_level, "max_cache_memory_gb": args.max_cache_memory,
             "cache_first_message": True}
    print(f"\n=== {label} ===", flush=True)
    t0 = time.time()
    loaded = ModelManager(cache_config=cache).load_model(config)
    service = loaded.chat_service
    if loaded.is_data_parallel:
        await service.ensure_started()
    else:
        await service.start()
    out = {"startup_s": time.time() - t0}
    print(f"[{label}] ready in {out['startup_s']:.1f}s", flush=True)

    out["sequential"] = [await ask(service, b, args.timeout) for b in fixed]
    out["stream"] = [await ask_stream(service, b, args.timeout) for b in fixed[:args.stream]]
    await run_load(service, warm, args.concurrency, args.timeout)
    out["load"], out["load_s"] = await run_load(service, load, args.concurrency, args.timeout)

    engine = loaded.data_parallel_engine
    if engine is not None:
        out["stats"] = engine.get_stats()
        out["worker_stats"] = await engine.worker_stats()
        await service.shutdown()
        out["exitcodes"] = [p.exitcode for p in engine.workers]
        out["left"] = [p.pid for p in multiprocessing.active_children() if p in engine.workers]
    else:
        import torch
        service.engine.stop_background_loop()
        out["device"] = torch.cuda.get_device_name(torch.device(config.device)) \
            if str(config.device).startswith("cuda") else str(config.device)
        del loaded, service
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def summary(label, result, n_gpus):
    ok = [r for r in result["load"] if "error" not in r]
    secs = sorted(r["seconds"] for r in ok) or [0.0]
    tokens = sum(r["usage"]["completion_tokens"] for r in ok)
    rps, tps = len(ok) / result["load_s"], tokens / result["load_s"]
    p95 = secs[min(len(secs) - 1, int(0.95 * len(secs)))]
    print(f"INFO throughput {label}: {rps:.2f} req/s, {tps:.0f} completion tok/s over {result['load_s']:.1f}s "
          f"({len(ok)} requests, {n_gpus} GPU(s)); latency p50 {statistics.median(secs):.2f}s, p95 {p95:.2f}s; "
          f"startup {result['startup_s']:.1f}s")
    return rps, tps


def same(a, b):
    return "error" not in a and "error" not in b and \
        (a["content"], a.get("reasoning"), a["finish"], a.get("usage")) == \
        (b["content"], b.get("reasoning"), b["finish"], b.get("usage"))


def describe(a, b):
    if "error" in a or "error" in b:
        return f"DP: {a.get('error') or 'ok'}; 1 GPU: {b.get('error') or 'ok'}"
    x, y = a["content"] or "", b["content"] or ""
    i = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
    return (f"first difference at character {i}: DP {x[max(0, i - 20):i + 40]!r} vs 1 GPU {y[max(0, i - 20):i + 40]!r}"
            f"; finish {a['finish']}/{b['finish']}; usage {a['usage']}/{b['usage']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="reader checkpoint directory, text model directory or .pth")
    ap.add_argument("--gpus", default="0,1", help="CUDA ordinals for data parallelism (default 0,1)")
    ap.add_argument("--dtype", default=None, help="fp32/fp16/bf16 (default: as served)")
    ap.add_argument("--max-batch-size", type=int, default=32)
    ap.add_argument("--prefill-chunk-size", type=int, default=512)
    ap.add_argument("--cuda-graph", action="store_true", help="CUDA-graph decode (as serve --cuda-graph)")
    ap.add_argument("--cache-level", default="prefix", choices=["none", "exact", "prefix"])
    ap.add_argument("--max-cache-memory", type=float, default=4.0)
    ap.add_argument("--prompts", type=int, default=24, help="K fixed requests for the exactness check")
    ap.add_argument("--stream", type=int, default=6, help="how many of them to stream as well")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--requests", type=int, default=None, help="load requests (default 4 x concurrency)")
    ap.add_argument("--concurrency", type=int, default=None, help="in flight (default N x max batch size)")
    ap.add_argument("--min-speedup", type=float, default=None, help="default 0.75 x N")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per request")
    ap.add_argument("--images", default=None, help="folder of images (readers; default synthetic)")
    ap.add_argument("--trust-images", action="store_true", help="no per-image size limits (also in workers)")
    ap.add_argument("--skip-single", action="store_true", help="data-parallel phase only (no comparison)")
    ap.add_argument("--init", default=None, metavar="MODULE:FUNCTION", help="setup run here and in every worker")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu: dry run (tests)")
    args = ap.parse_args()

    gpus = [int(g) for g in args.gpus.split(",")]
    n = len(gpus)
    if n < 2:
        raise SystemExit("--gpus needs at least two ids")
    args.concurrency = args.concurrency or n * args.max_batch_size
    args.requests = args.requests or 4 * args.concurrency
    min_speedup = args.min_speedup if args.min_speedup is not None else 0.75 * n
    if args.trust_images:
        if args.init:
            raise SystemExit("--trust-images and --init: put trust_images into your init function")
        args.init = "dp_check:trust_images"   # importable in the workers: spawn passes sys.path
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if args.init:
        import importlib
        module, _, fn = args.init.partition(":")
        getattr(importlib.import_module(module), fn)(-1)
        os.environ["RWKVSERVE_DP_WORKER_INIT"] = args.init
    if args.device == "cpu":
        min_speedup = 0.0

    from rwkvserve.api.model_manager import ModelConfig
    from rwkvserve.inference.vision_reader import is_reader_checkpoint

    work = tempfile.mkdtemp(prefix="dp_check_")
    try:
        reader = is_reader_checkpoint(args.model)
        path = args.model if reader else text_model_dir(args.model, work)
        name = "reader" if reader else "text"
        if reader:
            images = folder_images(args.images, 64) if args.images else synthetic_images(12)
            fixed = reader_conversations(images, args.prompts)
            warm = reader_conversations(images, args.concurrency, tag="Warm-up. ")
            load = [reader_conversations(images[i % len(images):] + images[:i % len(images)], 1 + i % 6,
                                         tag=f"Request {i}. ")[-1] for i in range(args.requests)]
        else:
            fixed = text_conversations(args.prompts)
            warm = text_conversations(args.concurrency, tag="Warm-up. ")
            load = [text_conversations(1 + i % 5, tag=f"Request {i}. ")[-1] for i in range(args.requests)]
        fixed = [body(name, m, args.max_tokens) for m in fixed]
        warm = [body(name, m, args.max_tokens) for m in warm]
        load = [body(name, m, args.max_tokens) for m in load]
        common = dict(name=name, path=path, dtype=args.dtype, max_batch_size=args.max_batch_size,
                      prefill_chunk_size=args.prefill_chunk_size, cuda_graph=args.cuda_graph)
        print(f"model {args.model} ({'vision reader' if reader else 'text'}), GPUs {gpus}, {len(fixed)} fixed "
              f"requests, load {len(load)} requests x {args.concurrency} in flight, max_tokens {args.max_tokens}")

        one = f"cuda:{gpus[0]}" if args.device == "cuda" else "cpu"
        try:
            dp = asyncio.run(phase(f"data parallel, GPUs {gpus}", ModelConfig(device=args.device, gpu_ids=gpus,
                                                                              **common), args, fixed, warm, load))
            single = None
            if not args.skip_single:
                single = asyncio.run(phase(f"one GPU, {one}", ModelConfig(device=one, **common), args, fixed, warm,
                                           load))
        except RuntimeError as error:   # e.g. a worker that cannot load the model
            print(f"FAIL startup: {error}")
            return 1
    finally:
        shutil.rmtree(work, ignore_errors=True)

    failed = []

    def check(name, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
        if not ok:
            failed.append(name)

    print("\n=== results ===")
    errors = [(i, r["error"]) for i, r in enumerate(dp["sequential"]) if "error" in r]
    if single is not None:
        errors += [(i, r["error"]) for i, r in enumerate(single["sequential"]) if "error" in r]
        mismatch = [i for i, (a, b) in enumerate(zip(dp["sequential"], single["sequential"])) if not same(a, b)]
        detail = f"{len(fixed) - len(mismatch)}/{len(fixed)} sequential answers identical (DP vs {single['device']})"
        if mismatch:
            detail += "; " + "; ".join(f"request {i}: {describe(dp['sequential'][i], single['sequential'][i])}"
                                       for i in mismatch[:5])
        check("exact", not mismatch and not errors, detail + (f"; errors {errors[:3]}" if errors else ""))
    elif errors:
        check("exact", False, f"errors {errors[:3]}")

    stream_ok, notes = True, []
    for label, result in (("DP", dp), ("1 GPU", single)):
        if result is None:
            continue
        for i, s in enumerate(result["stream"]):
            r = result["sequential"][i]
            if "error" in s or not s.get("done") or "error" in r or (s["content"], s["finish"]) != \
                    ((r["content"] or ""), r["finish"]):
                stream_ok = False
                notes.append(f"{label} request {i}: {s.get('error') or 'stream differs from non-stream'}")
    if single is not None:
        for i, (a, b) in enumerate(zip(dp["stream"], single["stream"])):
            if a != b:
                stream_ok = False
                notes.append(f"request {i}: DP stream != 1-GPU stream")
    check("stream", stream_ok, f"{len(dp['stream'])} streamed requests per phase" + (
        "; " + "; ".join(notes[:5]) if notes else ""))

    load_errors = [r["error"] for res in (dp, single) if res for r in res["load"] if "error" in r]
    check("load", not load_errors, f"{len(load)} requests per phase, {len(load_errors)} errors" + (
        f"; e.g. {load_errors[0]}" if load_errors else ""))

    workers = dp["stats"]["workers"]
    counts = [w["requests"] for w in workers]
    total = sum(counts)
    check("spread", all(c >= total / (2 * n) for c in counts) and dp["stats"]["alive_workers"] == n,
          f"requests per worker {counts} (all phases), alive {dp['stats']['alive_workers']}/{n}")
    for rank, s in enumerate(dp["worker_stats"]):
        if s:
            print(f"INFO worker {rank} (GPU {gpus[rank]}): State Cache {s.get('state_cache', {}).get('hit_rate')}, "
                  f"image prefill {s.get('prefill_batcher', {})}")

    rps_dp, tps_dp = summary(f"DP x{n}", dp, n)
    if single is not None:
        rps_1, tps_1 = summary("1 GPU", single, 1)
        speedup = rps_dp / rps_1 if rps_1 else 0.0
        check("speedup", speedup >= min_speedup,
              f"{speedup:.2f}x requests/s ({tps_dp / max(tps_1, 1e-9):.2f}x tokens/s) with {n} GPUs, "
              f"need >= {min_speedup:.2f}x")
        agree = sum(same(a, b) for a, b in zip(dp["load"], single["load"]))
        print(f"INFO load answers equal to the one-GPU load answers: {agree}/{len(load)} (batch composition "
              f"differs: not a check)")

    check("shutdown", dp["exitcodes"] == [0] * n and not dp["left"],
          f"worker exit codes {dp['exitcodes']}, left running {dp['left']}")
    print("\nALL PASS" if not failed else f"\nFAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
