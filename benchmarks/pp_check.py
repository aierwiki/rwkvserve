"""Check pipeline (layer-split) parallel serving on real GPUs: answers bit-identical to one GPU, the layers really split,
per-GPU memory, throughput, shutdown.

  python benchmarks/pp_check.py --model /path/to/reader_dir --gpus 0,1
  python benchmarks/pp_check.py --model /path/to/rwkv7-g1m-1.5b.pth --gpus 0,1 --dtype bf16
  python benchmarks/pp_check.py --model /path/to/rwkv7-g1m-1.5b.pth --gpus 0,1 --dtype bf16 --cuda-graph
  python benchmarks/pp_check.py --model ... --gpus 0,1,2,3 --pp 2     (2 data-parallel workers x 2 stages)
  (a text model: a serving directory, or a bare official .pth, served with the bundled RWKV vocabulary)

Two phases, each through ModelManager.load_model (the objects ``rwkvserve`` serves; no HTTP server):
  1. pipeline: the model split over --pp GPUs (default: all of --gpus) in this process; with more GPUs than --pp, data
     parallel over groups of --pp GPUs (``rwkvserve --gpus ... --pp N``);
  2. one GPU (the first of --gpus), in this process (``rwkvserve`` without --gpus / --pp). --skip-single: none (a model
     that does not fit on one GPU; then nothing is compared).
Each phase: a tensor probe (RWKV logits and states of a fixed prompt; readers: the image prefill state of a fixed
image question), K fixed greedy requests one at a time (text: varied prompts, a system prompt, a prompt longer than
one prefill chunk, multi-turn; readers: one image question first / image first, two images, text only, a two-turn
conversation whose second turn starts from the first turn's cached image state, an image in a later turn), the first
few again streamed, then a closed-loop load (--requests requests, --concurrency in flight, after a warm-up), then
shutdown.

Checks (one PASS/FAIL line each; exit code 1 on any FAIL):
  probe     logits and every layer's state of the probe are bitwise equal (in-process pipeline only).
  exact     the K sequential answers (text, finish reason, usage) are identical. One request at a time, each runs
            alone in its engine on both sides: the same computation on GPUs of one model. Any difference is a bug.
  stream    streamed text = non-streamed text in each phase, and the pipeline's stream = the one-GPU stream.
  cache     the State Cache served the same number of hits in both phases during the sequential requests, and some
            (the multi-turn conversations): the per-layer states went back to their GPUs.
  split     every pipeline GPU holds at least one layer, and none more than 1/N + 0.15 of the parameter bytes (the
            embedding, a reader's tower and reader on the first, the head on the last); in-process pipeline only.
  load      every load request of both phases answered (no error, nothing past --timeout).
  ratio     pipeline requests/s >= --min-ratio x one GPU (default 0.5). A split model does the same work on two GPUs
            one after the other, plus two small copies per stage boundary per step, so about 1x is expected: this only
            catches pathological slowness (a host sync per layer, a serialised stream).
  shutdown  in-process (both phases): the engine loop ended, the reader's prefill thread exited, the model object was
            freed (weak reference; the holders are printed if not) and every GPU's memory went back to its level before
            loading (within 1 GiB); data parallel: the workers exited with code 0.
INFO lines: per-GPU memory (allocated after load, peak during the phase, parameter bytes), the layer split, throughput,
latency, load answers equal to the one-GPU load answers (not a check: batches of different composition round
differently in bf16), startup time.

--init module:function runs a setup function here and in data-parallel workers (e.g. the tests' fake vision tower);
--device cpu is a dry run of this script on the CPU (tiny test models; the stages are all the CPU, no memory figures).

Also on the box, the unit tests with two real GPUs:
  PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest -q tests/test_pipeline_parallel.py -k gpu
"""
import argparse
import asyncio
import gc
import multiprocessing
import os
import shutil
import sys
import tempfile
import threading
import time
import types
import weakref
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dp_check  # noqa: E402 - the request mix, the request helpers and the image inputs are shared


# ---------------------------------------------------------------------------------------------- probes and memory
def _cpu_state(state):
    return [{k: v.detach().to("cpu", copy=True) for k, v in layer.items()} for layer in state]


def text_probe(model):
    import torch
    ids = [(7 * i * i + 13 * i + 300) % 60000 + 300 for i in range(300)]   # longer than one WKV chunk
    with torch.no_grad():
        logits, state = model.forward_with_state(torch.tensor([ids], device=model.emb.weight.device), None)
        logits, state = model.forward_with_state(torch.tensor([[1234]], device=model.emb.weight.device), state)
    return {"logits": logits.float().cpu(), "state": _cpu_state(state)}


def reader_probe(runner, messages):
    from rwkvserve.api.protocol import ChatMessage
    rendered = runner.render([ChatMessage(**m) for m in messages])
    return {"state": _cpu_state(runner.prefill(rendered))}


def probes_equal(a, b):
    import torch
    if set(a) != set(b):
        return False, "different probes"
    if "logits" in a and not torch.equal(a["logits"], b["logits"]):
        diff = (a["logits"] - b["logits"]).abs().max().item()
        return False, f"logits differ (max |diff| {diff:.3g})"
    for i, (x, y) in enumerate(zip(a["state"], b["state"])):
        for k in x:
            if not torch.equal(x[k], y[k]):
                return False, f"layer {i} {k} differs (max |diff| {(x[k].float() - y[k].float()).abs().max().item():.3g})"
    return True, ("logits and " if "logits" in a else "image prefill: ") + f"{len(a['state'])} layer states bitwise equal"


def _bytes(*modules):
    seen, total = set(), 0
    for module in modules:
        if module is None or not hasattr(module, "parameters"):
            continue
        for t in list(module.parameters()) + list(module.buffers()):
            if id(t) not in seen:
                seen.add(id(t))
                total += t.numel() * t.element_size()
    return total


def stage_bytes(model, runner=None):
    """Parameter bytes each pipeline stage holds (the embedding and a reader's tower and reader with the first, ln_out
    and the head with the last), checked against the devices the tensors are actually on."""
    plan = model.pipeline
    extra = [runner.vr.reader, runner.vr.tower] if runner is not None else []
    out = []
    for s, (dev, a, b) in enumerate(plan.stages):
        parts = list(model.blocks[a:b]) + ([model.emb] + extra if s == 0 else []) \
            + ([model.ln_out, model.head] if s == plan.n_stages - 1 else [])
        for module in parts:
            for t in getattr(module, "parameters", lambda: [])():
                if t.device != dev:
                    raise RuntimeError(f"a parameter of stage {s} is on {t.device}, not {dev}")
        out.append(_bytes(*parts))
    return out


def holders(obj, depth=6):
    """What keeps ``obj`` alive: chains of referrers up to a module, a frame or ``depth`` steps (for the report)."""
    chains, seen = [], {id(obj)}

    def walk(o, chain):
        if len(chains) >= 5:
            return
        refs = [r for r in gc.get_referrers(o) if id(r) not in seen and r is not chain]
        for r in refs:
            seen.add(id(r))
            if isinstance(r, types.FrameType):
                chains.append(chain + [f"frame {r.f_code.co_name} ({r.f_code.co_filename}:{r.f_lineno}) locals "
                                       f"{[k for k, v in r.f_locals.items() if v is o]}"])
            elif isinstance(r, types.ModuleType):
                chains.append(chain + [f"module {r.__name__}"])
            elif len(chain) >= depth:
                chains.append(chain + [type(r).__qualname__])
            else:
                name = type(r).__qualname__
                if isinstance(r, dict):
                    name += f"{[k for k, v in r.items() if v is o][:3]}"
                walk(r, chain + [name])
    walk(obj, [type(obj).__qualname__])
    return [" <- ".join(c) for c in chains]


def gib(n):
    return f"{n / 2 ** 30:.2f} GiB"


def _cuda(device):
    return str(device).startswith("cuda")


def allocated(device):
    import torch
    return torch.cuda.memory_allocated(device) if _cuda(device) else 0


def peak(device):
    import torch
    return torch.cuda.max_memory_allocated(device) if _cuda(device) else 0


# ---------------------------------------------------------------------------------------------- phases
def inspect_loaded(loaded, probe_messages, config):
    """Layout, per-stage bytes and the probe of an in-process model. A function of its own: a local of the phase
    coroutine holding the runner kept the whole reader (and its GPU memory) alive after shutdown (12-19: the reader's
    shutdown check failed on the GPU box with 2 GiB left per GPU)."""
    import torch
    runner = getattr(loaded.chat_service, "runner", None)
    out = {"pipeline": loaded.pipeline.describe() if loaded.pipeline is not None else None}
    if loaded.pipeline is not None:
        out["stage_bytes"] = stage_bytes(loaded.model, runner)
    out["probe"] = reader_probe(runner, probe_messages) if runner is not None else text_probe(loaded.model)
    out["device"] = torch.cuda.get_device_name(torch.device(config.device)) if _cuda(config.device) else "cpu"
    return out


async def phase(label, config, args, fixed, warm, load, probe_messages, devices):
    import torch
    from rwkvserve.api.model_manager import ModelManager
    cache = {"cache_level": args.cache_level, "max_cache_memory_gb": args.max_cache_memory,
             "cache_first_message": True}
    print(f"\n=== {label} ===", flush=True)
    gc.collect()
    on_gpu = any(_cuda(d) for d in devices)
    if on_gpu:
        # 12-19: reset_peak_memory_stats does not initialise CUDA; on a device whose allocator is not set up yet it
        # raised "Invalid device argument" (2 x RTX 5090, torch 2.14), before the model was even loaded
        torch.cuda.init()
        torch.cuda.empty_cache()
        for d in devices:
            torch.cuda.reset_peak_memory_stats(d)
    baseline = {d: allocated(d) for d in devices}
    threads_before = set(threading.enumerate())
    t0 = time.time()
    loaded = ModelManager(cache_config=cache).load_model(config)
    service = loaded.chat_service
    if loaded.is_data_parallel:
        await service.ensure_started()
    else:
        await service.start()
    out = {"startup_s": time.time() - t0, "baseline": baseline}
    print(f"[{label}] ready in {out['startup_s']:.1f}s", flush=True)

    if not loaded.is_data_parallel:
        out["loaded_memory"] = {d: allocated(d) for d in devices}
        out.update(inspect_loaded(loaded, probe_messages, config))

    out["sequential"] = [await dp_check.ask(service, b, args.timeout) for b in fixed]
    if loaded.state_cache is not None:
        out["cache_hits"] = loaded.state_cache.get_stats().get("total_hits")
    out["stream"] = [await dp_check.ask_stream(service, b, args.timeout) for b in fixed[:args.stream]]
    await dp_check.run_load(service, warm, args.concurrency, args.timeout)
    out["load"], out["load_s"] = await dp_check.run_load(service, load, args.concurrency, args.timeout)

    engine = loaded.data_parallel_engine
    if engine is not None:
        out["stats"] = engine.get_stats()
        out["worker_stats"] = await engine.worker_stats()
        await loaded.shutdown()
        out["exitcodes"] = [p.exitcode for p in engine.workers]
        out["left"] = [p.pid for p in multiprocessing.active_children() if p in engine.workers]
        return out

    out["peak_memory"] = {d: peak(d) for d in devices}
    loop_task = service.engine._loop_task
    batcher = getattr(getattr(service, "runner", None), "_batcher", None)
    batcher_thread = getattr(batcher, "_thread", None)
    await loaded.shutdown()
    out["loop_done"] = loop_task is None or loop_task.done()
    out["batcher_alive"] = batcher_thread is not None and batcher_thread.is_alive()
    model_ref = weakref.ref(loaded.model)
    del loaded, service, loop_task, batcher, batcher_thread
    gc.collect()
    out["model_alive"] = model_ref() is not None
    if out["model_alive"]:
        out["holders"] = holders(model_ref())
    if on_gpu:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    out["after_memory"] = {d: allocated(d) for d in devices}
    out["threads_left"] = [t.name for t in set(threading.enumerate()) - threads_before if t.name == "reader-prefill"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="reader checkpoint directory, text model directory or .pth")
    ap.add_argument("--gpus", default="0,1", help="CUDA ordinals (default 0,1)")
    ap.add_argument("--pp", type=int, default=None, help="pipeline stages (default: all of --gpus)")
    ap.add_argument("--pp-layers", default=None, help="layers per stage, e.g. 12,12 (default: balanced)")
    ap.add_argument("--dtype", default=None, help="fp32/fp16/bf16 (default: as served)")
    ap.add_argument("--max-batch-size", type=int, default=32)
    ap.add_argument("--prefill-chunk-size", type=int, default=512)
    ap.add_argument("--cuda-graph", action="store_true", help="CUDA-graph decode in both phases (serve --cuda-graph)")
    ap.add_argument("--cuda-graph-sizes", default=None, help="as serve --cuda-graph-sizes")
    ap.add_argument("--cache-level", default="prefix", choices=["exact", "prefix"])
    ap.add_argument("--max-cache-memory", type=float, default=4.0)
    ap.add_argument("--prompts", type=int, default=24, help="K fixed requests for the exactness check")
    ap.add_argument("--stream", type=int, default=6, help="how many of them to stream as well")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--requests", type=int, default=None, help="load requests (default 4 x concurrency)")
    ap.add_argument("--concurrency", type=int, default=None, help="in flight (default max batch size x replicas)")
    ap.add_argument("--min-ratio", type=float, default=0.5, help="pipeline req/s >= this x one GPU")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per request")
    ap.add_argument("--images", default=None, help="folder of images (readers; default synthetic)")
    ap.add_argument("--trust-images", action="store_true", help="no per-image size limits")
    ap.add_argument("--skip-single", action="store_true", help="pipeline phase only (no comparison)")
    ap.add_argument("--init", default=None, metavar="MODULE:FUNCTION", help="setup run here and in DP workers")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu: dry run (tests)")
    args = ap.parse_args()

    import torch
    from rwkvserve.api.model_manager import ModelConfig
    from rwkvserve.cli.serve import parse_pp_layers
    from rwkvserve.inference.cuda_graph import parse_sizes
    from rwkvserve.inference.vision_reader import is_reader_checkpoint

    gpus = [int(g) for g in args.gpus.split(",")]
    pp = args.pp or len(gpus)
    if pp < 2 or len(gpus) % pp:
        raise SystemExit(f"--pp {pp}: needs at least 2 stages and divide the {len(gpus)} GPUs of --gpus")
    if args.device == "cuda" and torch.cuda.device_count() < max(gpus) + 1:
        raise SystemExit(f"--gpus {args.gpus}: this process sees {torch.cuda.device_count()} CUDA device(s)")
    replicas = len(gpus) // pp
    args.concurrency = args.concurrency or replicas * args.max_batch_size
    args.requests = args.requests or 4 * args.concurrency
    if args.trust_images:
        if args.init:
            raise SystemExit("--trust-images and --init: put trust_images into your init function")
        args.init = "dp_check:trust_images"   # importable in the workers: spawn passes sys.path
    if args.init:
        import importlib
        module, _, fn = args.init.partition(":")
        getattr(importlib.import_module(module), fn)(-1)
        os.environ["RWKVSERVE_DP_WORKER_INIT"] = args.init
    devices = [f"cuda:{g}" for g in gpus] if args.device == "cuda" else ["cpu"] * len(gpus)

    work = tempfile.mkdtemp(prefix="pp_check_")
    try:
        reader = is_reader_checkpoint(args.model)
        path = args.model if reader else dp_check.text_model_dir(args.model, work)
        name = "reader" if reader else "text"
        if reader:
            images = dp_check.folder_images(args.images, 64) if args.images else dp_check.synthetic_images(12)
            fixed = dp_check.reader_conversations(images, args.prompts)
            warm = dp_check.reader_conversations(images, args.concurrency, tag="Warm-up. ")
            load = [dp_check.reader_conversations(images[i % len(images):] + images[:i % len(images)], 1 + i % 6,
                                                  tag=f"Request {i}. ")[-1] for i in range(args.requests)]
        else:
            fixed = dp_check.text_conversations(args.prompts)
            warm = dp_check.text_conversations(args.concurrency, tag="Warm-up. ")
            load = [dp_check.text_conversations(1 + i % 5, tag=f"Request {i}. ")[-1] for i in range(args.requests)]
        probe_messages = fixed[0] if reader else None
        fixed = [dp_check.body(name, m, args.max_tokens) for m in fixed]
        warm = [dp_check.body(name, m, args.max_tokens) for m in warm]
        load = [dp_check.body(name, m, args.max_tokens) for m in load]
        common = dict(name=name, path=path, dtype=args.dtype, max_batch_size=args.max_batch_size,
                      prefill_chunk_size=args.prefill_chunk_size, cuda_graph=args.cuda_graph,
                      cuda_graph_sizes=parse_sizes(args.cuda_graph_sizes))
        layers = parse_pp_layers(args.pp_layers)
        if replicas == 1:
            pipe_config = ModelConfig(device=devices[0], pp_devices=devices, pp_layers=layers, **common)
            pipe_label = f"pipeline, {pp} stages on {', '.join(devices)}"
        else:
            pipe_config = ModelConfig(device=args.device, gpu_ids=gpus, pp_size=pp, pp_layers=layers, **common)
            pipe_label = f"data parallel x pipeline, {replicas} workers x {pp} stages on GPUs {gpus}"
        print(f"model {args.model} ({'vision reader' if reader else 'text'}), {len(fixed)} fixed requests, load "
              f"{len(load)} requests x {args.concurrency} in flight, max_tokens {args.max_tokens}"
              + (", CUDA graphs" if args.cuda_graph else ""))
        try:
            pipe = asyncio.run(phase(pipe_label, pipe_config, args, fixed, warm, load, probe_messages, devices))
            single = None
            if not args.skip_single:
                single = asyncio.run(phase(f"one GPU, {devices[0]}", ModelConfig(device=devices[0], **common), args,
                                           fixed, warm, load, probe_messages, devices))
        except RuntimeError as error:   # e.g. a worker that cannot load the model, an out-of-memory GPU
            traceback.print_exc()   # 12-19: "Invalid device argument" alone said nothing about where
            print(f"FAIL startup: {type(error).__name__}: {error}")
            return 1
    finally:
        shutil.rmtree(work, ignore_errors=True)

    failed = []

    def check(check_name, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'} {check_name}: {detail}")
        if not ok:
            failed.append(check_name)

    print("\n=== results ===")
    in_process = "probe" in pipe
    if in_process and single is not None:
        ok, detail = probes_equal(pipe["probe"], single["probe"])
        check("probe", ok, detail + f" ({pipe['device']} pipeline vs {single['device']})")

    errors = [(i, r["error"]) for res in (pipe, single) if res for i, r in enumerate(res["sequential"]) if "error" in r]
    if single is not None:
        mismatch = [i for i, (a, b) in enumerate(zip(pipe["sequential"], single["sequential"]))
                    if not dp_check.same(a, b)]
        detail = f"{len(fixed) - len(mismatch)}/{len(fixed)} sequential answers identical (pipeline vs one GPU)"
        if mismatch:
            detail += "; " + "; ".join(f"request {i}: {dp_check.describe(pipe['sequential'][i], single['sequential'][i])}"
                                       for i in mismatch[:5])
        check("exact", not mismatch and not errors, detail + (f"; errors {errors[:3]}" if errors else ""))
    elif errors:
        check("exact", False, f"errors {errors[:3]}")

    stream_ok, notes = True, []
    for label, result in (("pipeline", pipe), ("1 GPU", single)):
        if result is None:
            continue
        for i, s in enumerate(result["stream"]):
            r = result["sequential"][i]
            if "error" in s or not s.get("done") or "error" in r or \
                    (s["content"], s["finish"]) != ((r["content"] or ""), r["finish"]):
                stream_ok = False
                notes.append(f"{label} request {i}: {s.get('error') or 'stream differs from non-stream'}")
    if single is not None:
        for i, (a, b) in enumerate(zip(pipe["stream"], single["stream"])):
            if a != b:
                stream_ok = False
                notes.append(f"request {i}: pipeline stream != 1-GPU stream")
    check("stream", stream_ok, f"{len(pipe['stream'])} streamed requests per phase" + (
        "; " + "; ".join(notes[:5]) if notes else ""))

    if "cache_hits" in pipe:
        hits = pipe["cache_hits"]
        want = single.get("cache_hits") if single is not None else hits
        check("cache", bool(hits) and hits == want,
              f"State Cache hits during the sequential requests: pipeline {hits}, one GPU {want}")

    if in_process and pipe.get("pipeline"):
        plan = pipe["pipeline"]
        sizes = pipe["stage_bytes"]
        shares = [n / sum(sizes) for n in sizes]
        limit = 1 / len(sizes) + 0.15
        check("split", all(n >= 1 for n in plan["layers"]) and max(shares) <= limit,
              f"layers {plan['layers']} on {plan['devices']}; parameter bytes per stage "
              + ", ".join(f"{d} {gib(n)} ({share:.0%})" for d, n, share in zip(plan["devices"], sizes, shares))
              + f" (limit {limit:.0%} each)")

    for label, result in (("pipeline", pipe), ("1 GPU", single)):
        if result is None:
            continue
        if "peak_memory" in result and any(_cuda(d) for d in devices):
            print(f"INFO memory {label}: " + "; ".join(
                f"{d} loaded {gib(result['loaded_memory'][d] - result['baseline'][d])}, peak "
                f"{gib(result['peak_memory'][d])}" for d in devices))
        for rank, s in enumerate(result.get("worker_stats") or []):
            if s and s.get("gpu_memory"):
                print(f"INFO memory {label} worker {rank}: " + "; ".join(
                    f"{m['device']} {m['allocated_mib']:.0f} MiB (peak {m['peak_mib']:.0f})" for m in s["gpu_memory"]))

    load_errors = [r["error"] for res in (pipe, single) if res for r in res["load"] if "error" in r]
    check("load", not load_errors, f"{len(load)} requests per phase, {len(load_errors)} errors" + (
        f"; e.g. {load_errors[0]}" if load_errors else ""))

    rps_pipe, tps_pipe = dp_check.summary(f"pipeline ({len(gpus)} GPUs)", pipe, len(gpus))
    if args.device == "cpu":
        args.min_ratio = 0.0
    if single is not None:
        rps_1, tps_1 = dp_check.summary("1 GPU", single, 1)
        ratio = rps_pipe / rps_1 if rps_1 else 0.0
        check("ratio", ratio >= args.min_ratio,
              f"{ratio:.2f}x requests/s ({tps_pipe / max(tps_1, 1e-9):.2f}x tokens/s) of one GPU, "
              f"need >= {args.min_ratio:.2f}x")
        agree = sum(dp_check.same(a, b) for a, b in zip(pipe["load"], single["load"]))
        print(f"INFO load answers equal to the one-GPU load answers: {agree}/{len(load)} (batch composition "
              f"differs: not a check)")

    shutdown_ok, notes = True, []
    for label, result in (("pipeline", pipe), ("1 GPU", single)):
        if result is None:
            continue
        if "exitcodes" in result:
            shutdown_ok &= result["exitcodes"] == [0] * replicas and not result["left"]
            notes.append(f"{label}: worker exit codes {result['exitcodes']}, left running {result['left']}")
            continue
        used = list(dict.fromkeys(devices if label == "pipeline" else devices[:1]))
        loaded_bytes = {d: result["loaded_memory"][d] - result["baseline"][d] for d in used}
        leaked = {d: result["after_memory"][d] - result["baseline"][d] for d in used}
        if result["model_alive"]:
            print(f"INFO {label}: still holding the model after shutdown: " + " | ".join(result["holders"]))
        shutdown_ok &= result["loop_done"] and not result["batcher_alive"] and not result["threads_left"] \
            and not result["model_alive"] and all(v <= 2 ** 30 for v in leaked.values())
        notes.append(f"{label}: engine loop ended {result['loop_done']}, prefill thread alive "
                     f"{result['batcher_alive']}, model freed {not result['model_alive']}, memory left "
                     + ", ".join(f"{d} {gib(leaked[d])} (of {gib(loaded_bytes[d])})" for d in used))
    check("shutdown", shutdown_ok, "; ".join(notes))
    print("\nALL PASS" if not failed else f"\nFAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
