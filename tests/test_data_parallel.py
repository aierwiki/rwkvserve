"""Data-parallel serving (rwkvserve.engine.data_parallel), on CPU: two worker processes (device "cpu"), each loading the
model as the single-device server does, against the same model served in this process.

Text model: the tiny random RWKV-7 of the other tests (official .pth layout, loaded through AutoModel's no-config
fallback), EOS and invalid-UTF-8 tokens never greedy. Vision reader: test_vision_reader_serving's ``rand`` reader,
exported as a complete reader directory (fake tower in the workers through RWKVSERVE_DP_WORKER_INIT).

Checked here:
- greedy outputs of the workers = the in-process service's, request by request (sequential: the same computation)
  and under concurrency; n > 1, streaming, completions, LoRA adapters, a reasoning parser, explicit nulls
  (max_tokens: null must not become the default 100), vision reader requests (one image, image first, several
  images, text between images, text only, thinking mode, multi-turn with the image state reused, an image in a
  later turn), a reader's re-read settings in every worker;
- routing: least outstanding requests with round-robin ties; the next turn of a conversation on its worker (its
  history is not prefilled again, as in one process); affinity yields to load;
- failures: an exception in a worker is an error for that request only (also before the first stream chunk, also for
  a rejected stream: 400, not an empty 200); a worker that dies fails its in-flight requests, leaves the rotation and
  shows in the stats; a worker that fails to load fails the start with its error; a client that goes away aborts its
  request in the worker; shutdown fails in-flight requests and leaves no process, queue or thread behind; workers
  exit when the server process is killed; the engine starts when "fork" is the default start method (Linux).

Bugs of the previous engine each test below guards against are named in the test docstrings.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_data_parallel.py
"""
import asyncio
import json
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import pytest
import torch

import dp_helpers
from rwkvserve.api.model_manager import LoRAModuleSpec, ModelConfig, ModelManager
from rwkvserve.api.protocol import ChatCompletionRequest, CompletionRequest, ErrorResponse
from rwkvserve.engine.data_parallel import WORKER_INIT_ENV, DataParallelEngine, WorkerError, visible_device
from rwkvserve.inference.vision_reader import official_tokenizer
from rwkvserve.reasoning import ReasoningParserManager

from test_vision_reader_serving import (C, D_VIS, IMG_A, IMG_B, L, FakeTower, _valid, data_url, image_part,  # noqa: F401
                                        rand, text_part)

VOCAB = os.path.join(os.path.dirname(__file__), "..", "rwkvserve", "data", "tokenizers", "vocab",
                     "rwkv_vocab_v20230424.txt")
CACHE = {"cache_level": "prefix", "max_cache_memory_gb": 0.5, "cache_first_message": False}
GPUS = [0, 1]
IMG_C = data_url(40, 96, 12)
PROMPTS = [
    [{"role": "user", "content": "Hello there"}],
    [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Name a colour."}],
    [{"role": "user", "content": "A long question " + "with many words " * 120}],   # > one prefill chunk
    [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
     {"role": "user", "content": "How are you?"}],
    [{"role": "user", "content": "Ünïcödé 图片 ✓"}],
    [{"role": "user", "content": "Count to five."}],
]


# ---------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    """The workers use dp_helpers.THREADS CPU threads: the in-process references too (same CPU kernels)."""
    saved = torch.get_num_threads()
    torch.set_num_threads(dp_helpers.THREADS)
    yield
    torch.set_num_threads(saved)


@pytest.fixture(scope="module")
def aloop():
    """One event loop for the module (a DP engine and an in-process engine live on the loop they started on)."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(10)
    loop.close()


def run(loop, coro, timeout=120):
    """Run a coroutine on the module loop; a hang fails the test (TimeoutError) instead of the suite."""
    return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout)


def tiny_model_dir(path):
    from rwkvserve.models.configuration import RWKVConfig
    from rwkvserve.models.rwkv7.model import RWKV7Model
    torch.manual_seed(0)
    src = RWKV7Model(RWKVConfig(n_layer=3, n_embd=128, vocab_size=65536, head_size_a=64, dim_att_lora=32,
                                dim_gate_lora=32, dim_mv_lora=32, dim_ffn=512))
    g = torch.Generator().manual_seed(1)
    tok = official_tokenizer()
    with torch.no_grad():
        for n, p in src.named_parameters():
            if n.endswith(("ln0.weight", "ln1.weight", "ln2.weight", "ln_out.weight", "ln_x.weight")):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
            elif p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 if n == "emb.weight" else 0.3 / p.shape[-1] ** 0.5))
            else:
                p.add_(0.1 * torch.randn(p.shape, generator=g))
            if n.endswith(("att.receptance.weight", "att.key.weight", "att.value.weight", "att.output.weight")):
                p.mul_(6)
            elif n.endswith("att.w0"):
                p.copy_(-5 + 0.5 * torch.randn(p.shape, generator=g))
        # no EOS ("\n\n" = 261, 0) and no partial UTF-8 as greedy choices: outputs run to max_tokens, strings compare
        for i in [0, 261] + [i for i, b in tok.idx2token.items() if not _valid(b)]:
            src.head.weight[i] = 0
    path.mkdir(parents=True, exist_ok=True)
    torch.save(src.state_dict(), path / "model.pth")
    shutil.copy(VOCAB, path)
    return path


@pytest.fixture(scope="module")
def text_dir(tmp_path_factory):
    return tiny_model_dir(tmp_path_factory.mktemp("dp_text") / "model")


def text_config(text_dir, gpu_ids=None, **kw):
    return ModelConfig(name="tiny", path=str(text_dir), device="cpu", dtype="fp32", max_batch_size=4, gpu_ids=gpu_ids,
                       **kw)


def load(config, worker_init=None, **manager_kw):
    """ModelManager.load_model with RWKVSERVE_DP_WORKER_INIT set while the DP engine is built."""
    with pytest.MonkeyPatch.context() as mp:
        if worker_init:
            mp.setenv(WORKER_INIT_ENV, worker_init)
        return ModelManager(cache_config=CACHE, **manager_kw).load_model(config)


def stop(loop, *loaded):
    """Stop in-process engines' background loops (their tasks end before the module loop closes)."""
    async def stop_all():
        for model in loaded:
            engine = model.chat_service.engine
            engine.stop_background_loop()
            if engine._loop_task is not None:
                await engine._loop_task
    run(loop, stop_all())


@pytest.fixture(scope="module")
def text_ref(text_dir, aloop):
    loaded = load(text_config(text_dir))
    run(aloop, loaded.chat_service.start())
    yield loaded
    stop(aloop, loaded)


@pytest.fixture(scope="module")
def text_dp(text_dir, aloop):
    loaded = load(text_config(text_dir, GPUS), "dp_helpers:text_worker")
    run(aloop, loaded.chat_service.ensure_started())
    assert loaded.data_parallel_engine.is_running
    yield loaded
    run(aloop, loaded.data_parallel_engine.shutdown())


def request(messages, **kw):
    return ChatCompletionRequest(**({"model": "tiny", "messages": messages, "temperature": 0, "max_tokens": 24} | kw))


def chat(loop, loaded, messages, **kw):
    return run(loop, loaded.chat_service.create_chat_completion(request(messages, **kw)))


async def collect(service, req):
    """A streaming request's server-sent events (or its ErrorResponse)."""
    result = await service.create_chat_completion(req)
    if isinstance(result, ErrorResponse):
        return result
    return [chunk async for chunk in result]


def assembled(events):
    assert events[-1] == "data: [DONE]\n\n"
    chunks = [json.loads(e[len("data: "):]) for e in events[:-1]]
    return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks), chunks[-1]["choices"][0][
        "finish_reason"]


def answer(response):
    return [(c.message.content, c.message.reasoning_content, c.finish_reason) for c in response.choices], \
        response.usage.model_dump()


def served(engine):
    return [w["requests"] for w in engine.get_stats()["workers"]]


def worker_of(engine, fn):
    """Index of the worker that received the one request ``fn`` sends."""
    before = served(engine)
    fn()
    after = served(engine)
    changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    assert len(changed) == 1 and after[changed[0]] == before[changed[0]] + 1
    return changed[0]


# ---------------------------------------------------------------------------------------------- text: outputs
def test_outputs_equal_the_in_process_service(text_ref, text_dp, aloop):
    want = [answer(chat(aloop, text_ref, m)) for m in PROMPTS]
    got = [answer(chat(aloop, text_dp, m)) for m in PROMPTS]
    assert got == want
    assert len({w[0][0][0] for w in want}) == len(PROMPTS)   # not vacuous: every prompt answers differently
    assert all(w[0][0][2] == "length" and w[1]["completion_tokens"] == 24 for w in want)

    async def concurrently():
        return await asyncio.gather(*[text_dp.chat_service.create_chat_completion(request(m))
                                      for m in PROMPTS * 2])
    results = run(aloop, concurrently())
    assert [answer(r)[0] for r in results] == [w[0] for w in want] * 2
    assert all(n > 0 for n in served(text_dp.data_parallel_engine))

    two = request(PROMPTS[1], n=2)
    assert answer(run(aloop, text_dp.chat_service.create_chat_completion(two))) == \
        answer(run(aloop, text_ref.chat_service.create_chat_completion(two)))
    # the engine's keyword form (request fields as keywords): the same request
    raw = run(aloop, text_dp.data_parallel_engine.generate(model="tiny", messages=PROMPTS[0], temperature=0,
                                                           max_tokens=24))
    assert raw["choices"][0]["message"]["content"] == want[0][0][0][0]


def test_streaming_equals_non_streaming_and_ends(text_ref, text_dp, aloop):
    for messages in PROMPTS[:3]:
        want = chat(aloop, text_ref, messages).choices[0]
        events = run(aloop, collect(text_dp.chat_service, request(messages, stream=True)), timeout=60)
        assert assembled(events) == (want.message.content, want.finish_reason)
        ref_events = run(aloop, collect(text_ref.chat_service, request(messages, stream=True)))
        assert assembled(ref_events) == assembled(events)


def test_the_request_reaches_the_worker_unchanged(text_ref, text_dp, aloop):
    """Bug (previous engine): requests were sent as request.model_dump(exclude_none=True) and rebuilt in the worker,
    so an explicit "max_tokens": null (the chat service then generates up to 1024 tokens) came back as the field's
    default, 100. The request object now crosses to the worker as it is."""
    want = chat(aloop, text_ref, PROMPTS[0], max_tokens=None)
    got = chat(aloop, text_dp, PROMPTS[0], max_tokens=None)
    assert want.usage.completion_tokens == 1024
    assert answer(got) == answer(want)


def test_requests_with_tools_equal_the_in_process_service(text_ref, text_dp, aloop):
    """Tools, calls and results cross to the worker as they are: its service writes the prompt and opens a forced call
    (this model writes none: without the call guard its reply is the beginning of the call and text; with it, a call
    unless max_tokens cuts it)."""
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"properties": {"a": {"type": "string"}}}}}]
    called = PROMPTS[1] + [{"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "f"}}]},
                           {"role": "tool", "tool_call_id": "1", "content": [text_part("4")]}]
    cases = [(PROMPTS[1], {}), (PROMPTS[1], {"tool_choice": "required", "tool_guard": False}), (called, {}),
             (called, {"tool_format": "json"}), (PROMPTS[1], {"tool_choice": "required"})]
    want = [answer(chat(aloop, text_ref, m, tools=tools, **kw)) for m, kw in cases]
    assert [answer(chat(aloop, text_dp, m, tools=tools, **kw)) for m, kw in cases] == want
    assert len({w[1]["prompt_tokens"] for w in want}) == 4 and want[1][0][0][0].startswith("<tool_call>")
    assert want[4][0] != want[1][0]                     # the guard, on by default, works in the worker as well
    bad = chat(aloop, text_dp, PROMPTS[1], tools=tools, tool_choice="any")
    assert isinstance(bad, ErrorResponse) and "tool_choice" in bad.message


def test_completions_equal_the_in_process_service(text_ref, text_dp, aloop):
    """Bug (previous engine): a data-parallel model had no completion service: /v1/completions answered "model not
    found"."""
    req = CompletionRequest(model="tiny", prompt="The weather today", temperature=0, max_tokens=20)
    want = run(aloop, text_ref.completion_service.create_completion(req))
    got = run(aloop, text_dp.completion_service.create_completion(req))
    assert [c.text for c in got.choices] == [c.text for c in want.choices] and got.usage == want.usage
    stream = run(aloop, text_dp.completion_service.create_completion(req.model_copy(update={"stream": True})))
    events = run(aloop, _drain(stream))
    texts = [json.loads(e[6:])["choices"][0]["text"] for e in events if e.startswith("data: {")]
    assert "".join(texts) == want.choices[0].text and events[-1] == "data: [DONE]\n\n"


async def _drain(stream):
    return [chunk async for chunk in stream]


# ---------------------------------------------------------------------------------------------- text: routing
def test_least_outstanding_requests_round_robin_ties(text_dp, aloop):
    engine = text_dp.data_parallel_engine
    before = served(engine)

    async def concurrently(n, tag):   # all submitted before any finishes: 4 / 4
        return await asyncio.gather(*[text_dp.chat_service.create_chat_completion(
            request([{"role": "user", "content": f"{tag} {i}"}], max_tokens=4)) for i in range(n)])
    run(aloop, concurrently(8, "spread"))
    mid = served(engine)
    assert [b - a for a, b in zip(before, mid)] == [4, 4]
    for i in range(4):                # one at a time: every worker idle, the tie rotates
        chat(aloop, text_dp, [{"role": "user", "content": f"alone {i}"}], max_tokens=4)
    after = served(engine)
    assert [b - a for a, b in zip(mid, after)] == [2, 2]
    stats = engine.get_stats()
    assert stats["load_balance_strategy"] == "least_outstanding_requests+conversation_affinity"
    assert stats["pending_requests"] == 0 and all(w["in_flight"] == 0 for w in stats["workers"])


def test_a_conversation_stays_on_its_worker(text_dp, aloop):
    engine = text_dp.data_parallel_engine
    convs = [[{"role": "user", "content": f"Conversation {k} starts here."}] for k in range(2)]
    home = [worker_of(engine, lambda m=m: chat(aloop, text_dp, m, max_tokens=4)) for m in convs]
    assert home[0] != home[1]
    for turn in range(2):
        for k, m in enumerate(convs):
            m += [{"role": "assistant", "content": "Some reply."}, {"role": "user", "content": "Go on."}]
            if engine._next_worker == home[k]:   # not vacuous: round-robin alone would pick the other worker
                chat(aloop, text_dp, [{"role": "user", "content": f"Unrelated {turn} {k}"}], max_tokens=4)
            assert engine._next_worker != home[k]
            assert worker_of(engine, lambda m=m: chat(aloop, text_dp, m, max_tokens=4)) == home[k]


def test_affinity_yields_to_load_and_skips_dead_workers():
    engine = DataParallelEngine("unused", "m", [0, 1, 2], max_batch_size=16)   # not started: routing only
    assert engine.affinity_slack == 4
    engine._alive = [True, True, True]
    key = b"k" * 16
    engine._remember(key, 0)
    engine._load = [4, 0, 1]
    assert engine._select_worker([b"other", key]) == 0      # within the slack
    engine._load = [5, 0, 1]
    assert engine._select_worker([key]) == 1                # 5 > 0 + 4: the least loaded
    engine._load = [0, 3, 3]
    engine._alive[0] = False
    assert engine._select_worker([key]) in (1, 2)           # its worker is dead
    engine._alive = [False, False, False]
    with pytest.raises(WorkerError, match="No data-parallel worker is alive"):
        engine._select_worker()


def test_default_cache_config_and_visible_devices():
    """Bug (previous engine): DataParallelEngine(...) without cache_config raised AttributeError (it printed
    cache_config.get(...) of the None argument)."""
    engine = DataParallelEngine("unused", "m", [0, 1])
    assert engine.cache_config["cache_level"] == "prefix" and engine.get_stats()["state"] == "new"
    assert visible_device(1, "") == "1"
    assert [visible_device(i, "4,6") for i in (0, 1)] == ["4", "6"]   # ordinals of this process, like cuda:N
    with pytest.raises(ValueError, match="not visible"):
        visible_device(2, "4,6")


def test_workers_start_with_their_cuda_visible_devices(monkeypatch):
    """A worker's GPU restriction is in the environment it is spawned with, not only set by its first line: an import
    made while unpickling its arguments could otherwise initialise CUDA on every GPU first."""
    from rwkvserve.engine.data_parallel import _spawn_env
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    p = ctx.Process(target=dp_helpers.report_cuda_env, args=(writer,))
    with _spawn_env(visible_device(1)):
        p.start()
    writer.close()
    assert reader.recv() == ("6", 0) and os.environ["CUDA_VISIBLE_DEVICES"] == "4,6"
    p.join(30)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with _spawn_env(None):
        assert "CUDA_VISIBLE_DEVICES" not in os.environ
    with _spawn_env("3"):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_worker_threads_default_and_overrides(monkeypatch):
    """Precedence of the per-worker CPU thread count: the option, RWKVSERVE_DP_WORKER_THREADS, the user's
    OMP_NUM_THREADS (None: inherited), else min(4, usable cores // workers); and a process spawned in _spawn_env starts
    PyTorch with that many threads."""
    from rwkvserve.engine import data_parallel as dp
    from rwkvserve.engine.data_parallel import _spawn_env, resolve_worker_threads
    monkeypatch.setattr(dp, "usable_cores", lambda: 28)
    assert resolve_worker_threads(2, environ={}) == 4
    assert resolve_worker_threads(8, environ={}) == 3
    assert resolve_worker_threads(64, environ={}) == 1
    assert resolve_worker_threads(2, environ={"OMP_NUM_THREADS": "14"}) is None
    assert resolve_worker_threads(2, environ={"OMP_NUM_THREADS": "14", dp.WORKER_THREADS_ENV: "2"}) == 2
    assert resolve_worker_threads(2, 6, environ={"OMP_NUM_THREADS": "14", dp.WORKER_THREADS_ENV: "2"}) == 6
    for bad in (0, "x"):
        with pytest.raises(ValueError, match="positive integer"):
            resolve_worker_threads(2, bad, environ={})

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    p = ctx.Process(target=dp_helpers.report_threads, args=(writer,))
    with _spawn_env(None, 3):
        p.start()
    writer.close()
    assert reader.recv() == ("3", 3) and "OMP_NUM_THREADS" not in os.environ
    p.join(30)


@pytest.mark.parametrize("omp", [None, "3"])
def test_workers_do_not_start_one_thread_per_core(text_dir, aloop, monkeypatch, omp):
    """Bug (2026-12-19, 2 x RTX 5090, 28 cores): every spawned worker's PyTorch started 28 intra-op threads, the two
    workers oversubscribed the CPU, their kernel-launching loops starved and data parallelism ran at 0.42x one GPU
    (1.5x with 4 threads per worker, outputs unchanged). A worker now runs min(4, cores // workers) threads, or the
    OMP_NUM_THREADS the user set."""
    from rwkvserve.engine import data_parallel as dp
    monkeypatch.delenv(WORKER_INIT_ENV, raising=False)    # no test hook in the workers: they set no thread count
    monkeypatch.delenv(dp.WORKER_THREADS_ENV, raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    natural = _spawned_threads()   # what a worker's PyTorch picks by itself (28 on the 28-core box; 4 on a Mac)
    if omp is None:
        want = max(1, min(dp.MAX_DEFAULT_WORKER_THREADS, dp.usable_cores() // 2))
        if want == natural:   # not vacuous: a core count whose default differs from PyTorch's own choice
            monkeypatch.setattr(dp, "usable_cores", lambda: 2 if natural != 1 else 4)
            want = 1 if natural != 1 else 2
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", omp)
        want = int(omp)
    assert want != natural
    engine = DataParallelEngine(str(text_dir), "tiny", GPUS, dtype="fp32", device="cpu",
                                cache_config={"cache_level": "none"})
    assert run(aloop, engine.start()), engine.last_error
    try:
        assert [info["threads"] for info in engine.worker_info] == [want, want]
        assert [s["threads"] for s in run(aloop, engine.worker_stats())] == [want, want]
        assert engine.get_stats()["worker_threads"] == (want if omp is None else None)
    finally:
        run(aloop, engine.shutdown())


def _spawned_threads():
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    p = ctx.Process(target=dp_helpers.report_threads, args=(writer,))
    p.start()
    writer.close()
    threads = reader.recv()[1]
    p.join(30)
    return threads


def test_cli_single_gpu_id_is_that_device():
    """Bug (previous CLI): --gpus 3 (one id) was ignored: the model went to the default GPU."""
    from rwkvserve.cli.serve import apply_gpu_ids
    config = ModelConfig(name="m", path="p", device="cuda")
    apply_gpu_ids(config, [3])
    assert (config.device, config.is_data_parallel) == ("cuda:3", False)
    apply_gpu_ids(config, [0, 1])
    assert config.gpu_ids == [0, 1] and config.is_data_parallel


# ---------------------------------------------------------------------------------------------- text: failures
def test_an_exception_in_a_worker_fails_that_request_only(text_dp, aloop):
    """Bug (previous engine): a streaming request that raised in the worker was answered with a message the parent
    filed under non-streaming requests and dropped: the client waited forever."""
    with pytest.raises(WorkerError, match="injected failure in worker"):
        chat(aloop, text_dp, [{"role": "user", "content": "RAISE please"}])
    with pytest.raises(WorkerError, match="injected failure in worker"):
        run(aloop, collect(text_dp.chat_service, request([{"role": "user", "content": "RAISE"}], stream=True)),
            timeout=30)
    assert chat(aloop, text_dp, PROMPTS[0]).choices[0].finish_reason == "length"
    stats = text_dp.data_parallel_engine.get_stats()
    assert stats["alive_workers"] == 2 and stats["pending_requests"] == 0


def test_a_rejected_stream_is_an_error_response(text_ref, text_dp, aloop):
    """Bug (previous engine): a streaming request the worker's service rejected (ErrorResponse, HTTP 400 on one
    device) came back as an empty stream (HTTP 200, no events)."""
    req = request(PROMPTS[0], stream=True, temperature=3.0)
    want = run(aloop, collect(text_ref.chat_service, req))
    got = run(aloop, collect(text_dp.chat_service, req))
    assert isinstance(want, ErrorResponse) and got == want


def test_a_client_that_goes_away_aborts_its_request(text_dp, aloop):
    """Bug (previous engine): a closed stream or a cancelled request kept generating in its worker (up to
    max_tokens) and held a batch slot."""
    engine = text_dp.data_parallel_engine

    async def leave_early():
        stream = await text_dp.chat_service.create_chat_completion(request(PROMPTS[0], stream=True, max_tokens=10 ** 6))
        events = [await stream.__anext__() for _ in range(3)]
        await stream.aclose()
        task = asyncio.ensure_future(text_dp.chat_service.create_chat_completion(request(PROMPTS[1],
                                                                                         max_tokens=10 ** 6)))
        await asyncio.sleep(0.5)
        task.cancel()
        return events

    assert len(run(aloop, leave_early())) == 3
    deadline = time.time() + 20
    while True:
        stats = run(aloop, engine.worker_stats())
        if all(s["tasks"] == 0 and s["engine_sequences"] == 0 and s["free_slots"] == 4 for s in stats):
            break
        assert time.time() < deadline, stats
        time.sleep(0.2)
    assert engine.get_stats()["pending_requests"] == 0


def test_a_dead_worker_fails_its_requests_and_leaves_the_rotation(text_dir, aloop):
    """Bug (previous engine): nothing watched the workers; the requests of a worker that died (OOM kill, a crash in
    a kernel) waited forever, and new requests kept going to it."""
    loaded = load(text_config(text_dir, GPUS), "dp_helpers:text_worker")
    engine = loaded.data_parallel_engine
    assert run(aloop, engine.start())
    try:
        conv = [{"role": "user", "content": "A long answer, please."}]

        async def scenario():
            stream = await loaded.chat_service.create_chat_completion(request(conv, stream=True, max_tokens=10 ** 6))
            await stream.__anext__()
            # the next turn of that conversation goes to the same worker, which then dies
            kill = conv + [{"role": "assistant", "content": "Sure."}, {"role": "user", "content": "KILL"}]
            with pytest.raises(WorkerError, match="exited with code 3"):
                await loaded.chat_service.create_chat_completion(request(kill))
            with pytest.raises(WorkerError, match="exited with code 3"):
                async for _ in stream:
                    pass
        run(aloop, scenario(), timeout=60)
        stats = engine.get_stats()
        dead = [w for w in stats["workers"] if not w["alive"]]
        assert stats["alive_workers"] == 1 and len(dead) == 1 and dead[0]["exitcode"] == 3
        assert stats["pending_requests"] == 0 and dead[0]["in_flight"] == 0
        for messages in PROMPTS[:4]:   # the survivor serves everything
            assert chat(aloop, loaded, messages).choices[0].finish_reason == "length"
        assert served(engine)[dead[0]["rank"]] == dead[0]["requests"]
    finally:
        run(aloop, engine.shutdown())
    assert not any(p.is_alive() for p in engine.workers)


class Late:
    """A worker process whose exit code is there only ``seconds`` after it could be. On Linux a process that holds a
    CUDA context does that: its pipes are closed, its sentinel is ready, and it can be reaped only when the context is
    released (30 to 80 ms later on an L4, 2026-12-23)."""

    def __init__(self, process, seconds):
        self._process, self._seconds, self._since = process, seconds, None

    @property
    def exitcode(self):
        code = self._process.exitcode
        if code is not None and self._since is None:
            self._since = time.monotonic()
        return code if code is not None and time.monotonic() - self._since >= self._seconds else None

    def __getattr__(self, name):
        return getattr(self._process, name)


async def kill_the_worker_of(loaded, conv):
    """A stream on a worker and a request that kills it: (the stream, the request as a task, the rank of the worker),
    as soon as the engine has found the worker's pipe closed."""
    engine, create = loaded.data_parallel_engine, loaded.chat_service.create_chat_completion
    stream = await create(request(conv, stream=True, max_tokens=10 ** 6))
    await stream.__anext__()
    kill = conv + [{"role": "assistant", "content": "Sure."}, {"role": "user", "content": "KILL"}]
    killed = asyncio.ensure_future(create(request(kill)))
    while engine.get_stats()["alive_workers"] == 2:
        await asyncio.sleep(0.005)
    (dead,) = [w["rank"] for w in engine.get_stats()["workers"] if not w["alive"]]
    return stream, killed, dead


def test_a_dead_worker_whose_exit_code_comes_late(text_dir, aloop):
    """Bug (2026-12-23, on an L4, where the test above failed every time): the engine asked for the exit code of a
    worker as soon as its pipe was found closed (it waited for the sentinel first, which is ready by then). The process
    could not be reaped yet, so the requests failed without the code and the stats never had it.

    Here the code is there 2.5 s late. Meanwhile the worker gets no request, the other one's answers are read, and what
    the dead worker was doing waits for the code."""
    loaded = load(text_config(text_dir, GPUS), "dp_helpers:text_worker")
    engine = loaded.data_parallel_engine
    assert run(aloop, engine.start())
    engine.workers = [Late(p, 2.5) for p in engine.workers]
    try:
        conv = [{"role": "user", "content": "A long answer, please."}]

        async def scenario():
            stream, killed, dead = await kill_the_worker_of(loaded, conv)
            # the next turn of its conversation: the other worker's, answered before the exit code is there
            turn = conv + [{"role": "assistant", "content": "Sure."}, {"role": "user", "content": "And now?"}]
            answer = await loaded.chat_service.create_chat_completion(request(turn))
            assert answer.choices[0].finish_reason == "length"
            assert engine.get_stats()["workers"][dead]["exitcode"] is None and not killed.done()
            with pytest.raises(WorkerError, match="exited with code 3"):
                await killed
            with pytest.raises(WorkerError, match="exited with code 3"):
                async for _ in stream:
                    pass
            return dead
        dead = run(aloop, scenario(), timeout=60)
        stats = engine.get_stats()
        assert stats["alive_workers"] == 1 and stats["pending_requests"] == 0
        assert stats["workers"][dead]["exitcode"] == 3 and stats["workers"][dead]["in_flight"] == 0
        assert served(engine)[dead] == stats["workers"][dead]["requests"]   # nothing went to it since
    finally:
        run(aloop, engine.shutdown())
    assert not any(p.is_alive() for p in engine.workers)


def test_a_dead_worker_whose_exit_code_does_not_come(text_dir, aloop):
    """Its requests wait for the exit code for ``exit_code_wait`` seconds and no longer; the stats have the code when
    it is there."""
    loaded = load(text_config(text_dir, GPUS), "dp_helpers:text_worker")
    engine = loaded.data_parallel_engine
    assert run(aloop, engine.start())
    engine.exit_code_wait = 0.2
    engine.workers = [Late(p, 3.0) for p in engine.workers]
    try:
        async def scenario():
            stream, killed, dead = await kill_the_worker_of(loaded, [{"role": "user", "content": "A long answer, please."}])
            with pytest.raises(WorkerError, match=r"PID \d+\) exited before answering"):
                await killed
            with pytest.raises(WorkerError, match=r"PID \d+\) exited before answering"):
                async for _ in stream:
                    pass
            assert engine.get_stats()["workers"][dead]["exitcode"] is None
            return dead
        dead = run(aloop, scenario(), timeout=60)
        assert engine.get_stats()["pending_requests"] == 0
        deadline = time.time() + 20
        while engine.get_stats()["workers"][dead]["exitcode"] is None:
            assert time.time() < deadline
            time.sleep(0.05)
        assert engine.get_stats()["workers"][dead]["exitcode"] == 3
    finally:
        run(aloop, engine.shutdown())


def test_a_worker_that_exits_while_it_loads_fails_the_start(text_dir, aloop):
    loaded = load(text_config(text_dir, GPUS), "dp_helpers:exit_rank_1")
    engine = loaded.data_parallel_engine
    assert not run(aloop, engine.start())
    assert "worker 1" in engine.last_error and "exited with code 5 while loading the model" in engine.last_error
    assert not any(p.is_alive() for p in engine.workers)


def test_a_worker_that_fails_to_load_fails_the_start(text_dir, aloop):
    """Bug (previous engine): a worker whose model failed to load still set its ready event, so the server reported
    every worker ready and requests sent to that worker never returned."""
    loaded = load(text_config(text_dir, GPUS), "dp_helpers:fail_rank_1")
    engine = loaded.data_parallel_engine
    with pytest.raises(RuntimeError, match="injected startup failure"):
        run(aloop, loaded.chat_service.ensure_started())
    assert "worker 1" in engine.last_error and engine.get_stats()["state"] == "closed"
    assert not any(p.is_alive() for p in engine.workers)
    with pytest.raises(WorkerError, match="not running"):
        run(aloop, engine.generate(request(PROMPTS[0])))


def test_starts_under_the_fork_default_and_shuts_down_cleanly(text_dir, aloop):
    """Bug (previous engine): the response queue came from the default multiprocessing context, "fork" on Linux,
    and was passed to spawned workers: Process.start raised "A SemLock created in a fork context is being shared with
    a process in a spawn context", so data parallelism never started on Linux. Also: shutdown left in-flight requests
    waiting forever, the workers were not daemons (a server that exited without shutdown waited for them) and the
    queues were never closed."""
    original = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method("fork", force=True)
    try:
        engine = DataParallelEngine(str(text_dir), "tiny", GPUS, dtype="fp32", max_batch_size=4, device="cpu",
                                    cache_config=CACHE, worker_init="dp_helpers:text_worker")
        assert run(aloop, engine.start()), engine.last_error
    finally:
        multiprocessing.set_start_method(original, force=True)
    assert all(p.daemon for p in engine.workers)

    async def scenario():
        long = asyncio.ensure_future(engine.generate(request(PROMPTS[0], max_tokens=10 ** 6)))
        stream = engine.generate_stream(request(PROMPTS[1], max_tokens=10 ** 6))
        await stream.__anext__()
        await asyncio.sleep(0.3)
        t0 = time.time()
        await engine.shutdown()
        took = time.time() - t0
        with pytest.raises(WorkerError, match="shutting down"):
            await long
        with pytest.raises(WorkerError, match="shutting down"):
            async for _ in stream:
                pass
        await engine.shutdown()   # idempotent
        with pytest.raises(WorkerError, match="not running"):
            await engine.generate(request(PROMPTS[0]))
        return took
    took = run(aloop, scenario(), timeout=60)
    assert took < 10, "workers should exit on the shutdown message, not be terminated after the timeout"
    assert [p.exitcode for p in engine.workers] == [0, 0]
    assert not set(multiprocessing.active_children()) & set(engine.workers)
    assert all(q._closed for q in engine.request_queues) and not engine._reader.is_alive()


def test_workers_exit_when_the_server_process_is_killed(text_dir, tmp_path):
    """A server killed outright (SIGKILL, OOM) must not leave workers holding their GPUs: they watch the parent."""
    script = tmp_path / "server.py"
    script.write_text(f"""
import asyncio
from rwkvserve.engine.data_parallel import DataParallelEngine

async def main():
    engine = DataParallelEngine({str(text_dir)!r}, "tiny", [0, 1], dtype="fp32", device="cpu",
                                cache_config={{"cache_level": "none"}}, worker_init="dp_helpers:text_worker",
                                startup_timeout=60)
    assert await engine.start(), engine.last_error
    print("PIDS", *[p.pid for p in engine.workers], flush=True)
    await asyncio.sleep(600)

if __name__ == "__main__":
    asyncio.run(main())
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(__file__)] + sys.path))
    proc = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                            text=True)
    try:
        line = ""
        deadline = time.time() + 120
        while not line.startswith("PIDS"):
            assert time.time() < deadline and proc.poll() is None, "the server did not start"
            line = proc.stdout.readline()
        pids = [int(p) for p in line.split()[1:]]
        assert len(pids) == 2 and all(_exists(p) for p in pids)
    finally:
        proc.send_signal(signal.SIGKILL)
        proc.wait(10)
    deadline = time.time() + 20
    while any(_exists(p) for p in pids):
        assert time.time() < deadline, "workers outlived the killed server"
        time.sleep(0.2)


def _exists(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


# ---------------------------------------------------------------------------------------------- text: LoRA
def test_lora_adapters_are_merged_in_every_worker(text_dir, tmp_path, aloop):
    """Bug (previous engine): --enable-lora with --gpus served the base model: the adapters were never loaded and
    the adapter names fell back to the default model."""
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8, "target_modules": ["att.key"]}))
    g = torch.Generator().manual_seed(7)
    torch.save({f"blocks.{i}.att.key.{ab}": torch.randn(*shape, generator=g) * 0.3
                for i in range(3) for ab, shape in (("lora_A", (4, 128)), ("lora_B", (128, 4)))},
               adapter / "lora_weights.pth")
    lora = dict(enable_lora=True, lora_modules=[LoRAModuleSpec(name="tuned", path=str(adapter))])
    manager = ModelManager(cache_config=CACHE)
    ref = manager.load_model(text_config(text_dir, **lora))
    run(aloop, ref.chat_service.start())
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(WORKER_INIT_ENV, "dp_helpers:text_worker")
        dp_manager = ModelManager(cache_config=CACHE)
        dp = dp_manager.load_model(text_config(text_dir, GPUS, **lora))
    try:
        assert dp_manager.get_model("tuned") is dp and dp_manager.default_model == "tuned"
        assert run(aloop, dp.data_parallel_engine.start())
        want = [answer(chat(aloop, ref, m)) for m in PROMPTS[:3]]
        assert [answer(chat(aloop, dp, m)) for m in PROMPTS[:3]] == want
        base = ModelManager(cache_config={"cache_level": "none"}).load_model(text_config(text_dir))
        run(aloop, base.chat_service.start())
        assert answer(chat(aloop, base, PROMPTS[0])) != want[0]   # the adapter changes the answer
        stop(aloop, ref, base)
    finally:
        run(aloop, dp.data_parallel_engine.shutdown())


# ---------------------------------------------------------------------------------------------- vision reader
@pytest.fixture(scope="module")
def reader_dir(rand, tmp_path_factory):
    """A complete reader directory (rwkvtune.vision.reader.export layout) of the reader tests' ``rand`` model."""
    from safetensors.torch import save_file
    from rwkvtune.vision.reader import export

    path = tmp_path_factory.mktemp("dp_reader")
    sd = {k: v.contiguous() for k, v in rand.reader.state_dict().items()}
    (path / "text_model").mkdir()
    torch.save(rand.rwkv.state_dict(), path / "text_model" / "model.pth")
    save_file(sd, str(path / "reader.safetensors"))
    (path / "config.json").write_text(json.dumps({
        "model_type": "rwkv7_vision_reader", "format_version": export.FORMAT_VERSION,
        "text_model": "text_model/model.pth", "vision_tower": "vision_tower", "reader": "reader.safetensors",
        "recipe": rand.recipe.to_dict(), "reader_config": export.reader_config(sd, L, C, D_VIS),
        "state_layers": list(rand.reader.state_layers)}))
    return path


def reader_config(reader_dir, gpu_ids=None):
    return ModelConfig(name="reader", path=str(reader_dir), device="cpu", dtype="fp32", max_batch_size=8,
                       gpu_ids=gpu_ids)


def think_parser():
    return ReasoningParserManager.get_parser("deepseek_r1")


@pytest.fixture(scope="module")
def reader_ref(reader_dir, aloop):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("rwkvtune.vision.reader.tower.Tower", lambda *a, **k: FakeTower())
        loaded = ModelManager(cache_config=CACHE, reasoning_parser=think_parser()).load_model(reader_config(reader_dir))
    run(aloop, loaded.chat_service.start())
    yield loaded
    stop(aloop, loaded)


@pytest.fixture(scope="module")
def reader_api(reader_dir):
    """The API server with the reader on two workers (create_app: the lifespan starts and stops the engine)."""
    from fastapi.testclient import TestClient
    from rwkvserve.api.api_server import create_app
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(WORKER_INIT_ENV, "dp_helpers:reader_worker")
        app = create_app(models=[reader_config(reader_dir, GPUS)], cache_config=CACHE, reasoning_parser=think_parser())
    with TestClient(app) as client:
        from rwkvserve.api import api_server
        yield client, app, api_server.model_manager.get_loaded_model("reader")
    assert not any(p.is_alive() for p in api_server.model_manager.get_loaded_model("reader")
                   .data_parallel_engine.workers)


def user(*parts):
    return {"role": "user", "content": list(parts)}


TURN1 = [user(text_part("How many boxes?"), image_part(IMG_B))]
READER_CASES = {
    "one image, question first": [user(text_part("What is shown?"), image_part(IMG_A))],
    "image first": [user(image_part(IMG_B), text_part("Describe it."))],
    "two images": [user(text_part("Compare them."), image_part(IMG_A), image_part(IMG_C))],
    "text between images": [user(text_part("First:"), image_part(IMG_B), text_part("Second:"), image_part(IMG_C))],
    "text only": [{"role": "user", "content": "Name three colours."}],
    "multi-turn, turn 1": TURN1,
    "multi-turn, turn 2 (cached image state)": TURN1 + [{"role": "assistant", "content": "Two boxes."},
                                                        {"role": "user", "content": "And the colours?"}],
    "image in a later turn": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
                              user(image_part(IMG_C), text_part("And this?"))],
}
THINK = {"chat_template_kwargs": {"enable_thinking": True}}
# Request fields per case: "image first" read once (the layout before 12-21). With the same-message re-read (on by
# default) the random reader's greedy answer to it equals that of "multi-turn, turn 1" (the same image read last, with
# a question), and the not-vacuous checks need every answer distinct; "image in a later turn" (an image-first message
# too) keeps the default, so the re-read layout is still compared across workers / stages.
READER_FIELDS = {"image first": {"reread": False}}


def reader_body(messages, **kw):
    return {"model": "reader", "messages": messages, "temperature": 0, "max_tokens": 12} | kw


def reader_answer(body):
    return [(c["message"]["content"], c["message"].get("reasoning_content"), c["finish_reason"])
            for c in body["choices"]], body["usage"]


def ref_answer(loop, loaded, body):
    response = run(loop, loaded.chat_service.create_chat_completion(ChatCompletionRequest(**body)))
    assert not isinstance(response, ErrorResponse), response
    return reader_answer(response.model_dump())


def test_reader_outputs_equal_the_in_process_service(reader_ref, reader_api, aloop):
    """Vision reader checkpoints on several GPUs (previously refused): every worker loads the reader as one device
    does and answers every kind of request with the in-process service's greedy output; the reasoning parser and the
    request's extra fields (chat_template_kwargs) reach the workers; the second turn of a conversation runs on the
    worker that read its image and starts from its cached state (the history is not prefilled again, as in one
    process; the follow-up re-read, on by default, reads the image once more with the new question in both; the
    same-message re-read, on by default, in "image in a later turn")."""
    client, app, loaded = reader_api
    bodies = [reader_body(m, **READER_FIELDS.get(k, {})) for k, m in READER_CASES.items()] + \
        [reader_body(READER_CASES["two images"], **THINK)]
    want = [ref_answer(aloop, reader_ref, b) for b in bodies]
    got = []
    for b in bodies:
        response = client.post("/v1/chat/completions", json=b)
        assert response.status_code == 200, response.text
        got.append(reader_answer(response.json()))
    assert got == want
    assert len({w[0][0][:2] for w in want}) == len(bodies)                  # not vacuous
    assert want[-1][0][0][0] is None and want[-1][0][0][1]                  # thinking: all reasoning, never closed

    ref_jobs = reader_ref.chat_service.runner.batcher.stats["jobs"]
    stats = client.portal.call(loaded.data_parallel_engine.worker_stats)
    assert sum(s["prefill_batcher"]["jobs"] for s in stats if "prefill_batcher" in s) == ref_jobs
    assert all(w["requests"] > 0 for w in client.get("/dp/stats").json()["data_parallel_engines"]["reader"]["workers"])

    # concurrently (image prefills batched per worker, decoding batched): the same greedy answers
    async def post_all():
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=120) as c:
            return await asyncio.gather(*[c.post("/v1/chat/completions", json=b) for b in bodies + bodies])
    responses = client.portal.call(post_all)
    assert [r.status_code for r in responses] == [200] * (2 * len(bodies))
    assert [reader_answer(r.json())[0] for r in responses] == [w[0] for w in want] * 2


def test_reader_streaming_and_errors_through_the_api(reader_ref, reader_api, aloop):
    client, _, _ = reader_api
    body = reader_body(READER_CASES["image first"], max_tokens=16, stream=True)
    want = assembled(run(aloop, collect(reader_ref.chat_service, ChatCompletionRequest(**body))))
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        assert response.status_code == 200
        events = [line + "\n\n" for line in response.iter_lines() if line.startswith("data: ")]
    assert assembled(events) == want and want[0]

    bad = [user(text_part("What?"), image_part("data:image/png;base64,AAAA"))]
    for stream in (False, True):   # one device: 400 with the service's message; so here (not a 200 empty stream)
        response = client.post("/v1/chat/completions", json=reader_body(bad, stream=stream))
        assert response.status_code == 400 and "Invalid inline image" in response.json()["message"]
    response = client.post("/v1/chat/completions", json=reader_body(READER_CASES["text only"], stream=True,
                                                                    temperature=3.0))
    assert response.status_code == 400

    health = client.get("/health").json()
    assert health["status"] == "ok" and health["data_parallel_models"] == ["reader"]
    stats = client.get("/dp/stats").json()["data_parallel_engines"]["reader"]
    assert stats["alive_workers"] == 2 and stats["pending_requests"] == 0


def test_reader_reread_settings_reach_every_worker(rand, reader_dir, reader_api, aloop):
    """A vision reader's re-read settings (ModelConfig.reader_reread / reader_reread_followup, 2026-12-21) are the
    chat service's in every worker: the defaults (follow-up re-read "auto", same-message re-read on), and others
    given to the model config (both off); a request's own fields still override them in the worker. So is the format of
    function calls (ModelConfig.tool_format)."""
    from rwkvserve.api.protocol import ChatMessage
    from rwkvserve.inference.vision_reader import ReaderRunner

    client, _, loaded = reader_api
    stats = client.portal.call(loaded.data_parallel_engine.worker_stats)
    assert [s["reader_reread"] for s in stats] == [{"reread": True, "reread_followup": "auto"}] * 2

    config = reader_config(reader_dir, GPUS)
    config.reader_reread, config.reader_reread_followup, config.tool_format, config.reader_ask_again = False, "off", "json", 0
    dp = load(config, "dp_helpers:reader_worker")
    try:
        run(aloop, dp.chat_service.ensure_started())
        stats = run(aloop, dp.data_parallel_engine.worker_stats())
        assert [s["reader_reread"] for s in stats] == [{"reread": False, "reread_followup": "off"}] * 2
        runner = ReaderRunner(rand)   # the same reader: the prompt each request must have been rendered to
        conv = READER_CASES["image first"] + [{"role": "assistant", "content": "Shapes."},
                                              {"role": "user", "content": "What colour are they?"}]
        got, want = [], []
        for fields, kw in (({}, {}),
                           ({"reread": True}, {"reread": True}),
                           ({"reread_followup": "last"}, {"reread_followup": "last"})):
            response = run(aloop, dp.chat_service.create_chat_completion(
                ChatCompletionRequest(**reader_body(conv, max_tokens=4, **fields))))
            assert not isinstance(response, ErrorResponse), response
            got.append(response.usage.prompt_tokens)
            want.append(runner.render([ChatMessage(**m) for m in conv], **kw).positions)
        assert got == want and len(set(want)) == 3
        late = [{"role": "user", "content": "What colour are they?"}, {"role": "assistant", "content": "Send me the picture."},
                {"role": "user", "content": [READER_CASES["image first"][0]["content"][0]]}]   # the question said again
        got = [run(aloop, dp.chat_service.create_chat_completion(ChatCompletionRequest(
            **reader_body(late, max_tokens=4, **fields)))).usage.prompt_tokens for fields in ({}, {"ask_again": 0}, {"ask_again": 64})]
        assert got[0] == got[1] < got[2]
        response = run(aloop, dp.chat_service.create_chat_completion(
            ChatCompletionRequest(**reader_body(conv, reread_followup="both"))))
        assert isinstance(response, ErrorResponse) and "reread_followup" in response.message
        response = run(aloop, dp.chat_service.create_chat_completion(ChatCompletionRequest(**reader_body(
            conv, max_tokens=4, tool_choice="required", tools=[{"type": "function", "function": {"name": "f"}}]))))
        assert response.choices[0].message.content.startswith("```json")   # no call: its beginning and text
    finally:
        run(aloop, dp.data_parallel_engine.shutdown())
