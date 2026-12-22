"""Worker-side hooks for the data-parallel tests (``worker_init`` / RWKVSERVE_DP_WORKER_INIT "dp_helpers:<name>").

They run in each spawned worker before it loads the model (the tests directory is on the worker's sys.path: spawn
passes the parent's). Nothing here runs in the test process unless a test calls it.
"""
import os

THREADS = 2   # the test process uses the same count for its in-process references (same CPU kernels)


def _threads():
    import torch
    torch.set_num_threads(THREADS)


def text_worker(rank):
    """CPU threads, and failure injection on marker prompts (the last message's text):
    RAISE -> the request raises in the worker's chat service; KILL -> the worker process dies (exit code 3)."""
    _threads()
    from rwkvserve.api.async_serving_chat import AsyncChatCompletionService

    original = AsyncChatCompletionService._prepare_prompt

    async def prepare(self, request):
        text = request.messages[-1].content if isinstance(request.messages[-1].content, str) else ""
        if "KILL" in text:
            os._exit(3)
        if "RAISE" in text:
            raise RuntimeError(f"injected failure in worker {rank}")
        return await original(self, request)

    AsyncChatCompletionService._prepare_prompt = prepare


def exit_rank_1(rank):
    _threads()
    if rank == 1:
        os._exit(5)


def fail_rank_1(rank):
    _threads()
    if rank == 1:
        raise RuntimeError("injected startup failure")


def reader_worker(rank):
    """CPU threads, the fake vision tower of the reader tests, ImagePositionsWarning as an error (as in conftest)."""
    import warnings
    _threads()
    import rwkvtune.vision.reader.tower as tower
    from rwkvserve.inference.vision_reader import ImagePositionsWarning
    from test_vision_reader_serving import FakeTower

    tower.Tower = lambda *args, **kwargs: FakeTower()
    warnings.simplefilter("error", ImagePositionsWarning)


def report_cuda_env(conn):
    """Child target: the CUDA_VISIBLE_DEVICES the interpreter started with (os.environ is read at startup)."""
    import sys
    conn.send((os.environ.get("CUDA_VISIBLE_DEVICES"), sys.flags.ignore_environment))


def report_threads(conn):
    """Child target: OMP_NUM_THREADS as the interpreter started, and the size of PyTorch's intra-op pool."""
    import torch
    conn.send((os.environ.get("OMP_NUM_THREADS"), torch.get_num_threads()))
