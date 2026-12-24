"""
RWKV7 WKV operator loader - unified entry point.

Responsibilities:
- Load the appropriate WKV operator based on device type (CPU/CUDA)
- Manage operator cache to avoid redundant compilation
- Provide a unified interface for upstream callers
- Manage standard training and infinite-context (infctx) operators

Kernel builds are named per package and head size (``rwkvserve_wkv7s_h64``, ``rwkvserve_wind_backstepping_h64``,
...): the name is both the torch extension (build directory, .so) and the TORCH_LIBRARY namespace, passed to the
sources as -DRWKV_OP_NS. Other packages that JIT-build the official kernels (rwkvtune, RWKV-LM) register
``wkv7s_custom`` / ``wind_backstepping``; a second registration of a namespace aborts the process, so the
distinct names are what lets them, and several head sizes, share one process.
"""

import os
import sys
import time
import threading
from contextlib import contextmanager
from typing import Any, Callable, Optional
from pathlib import Path


# Global cache
_cpu_operators = {}
_cuda_operator_train = {}
_cuda_operator_inference = {}
_cuda_operator_infctx = None
_load_lock = threading.Lock()

# ============================================================================
# Compiler flags (NVIDIA nvcc or AMD ROCm hipcc)
# ============================================================================

def _is_hip() -> bool:
    """True on ROCm builds of PyTorch, where AMD GPUs appear as device "cuda"."""
    import torch
    return bool(getattr(torch.version, "hip", None))


def _kernel_cflags(defines) -> list:
    """Flags for the official RWKV-7 kernels.

    On ROCm, torch.utils.cpp_extension hipifies the .cu sources and compiles them
    with hipcc, which rejects nvcc-only options such as --use_fast_math and -Xptxas.
    """
    if _is_hip():
        return list(defines) + ['-O3', '-ffast-math']
    return ['-res-usage'] + list(defines) + [
        '--use_fast_math', '-O3', '-Xptxas -O3', '--extra-device-vectorization']


def _elementwise_cflags(defines) -> list:
    """Flags for the fused element-wise kernels (block_cuda.cu). No fast-math: they are memory-bound and must round
    exactly as PyTorch's eager bf16 ops (fp32 denormals kept, no a*b+c contraction across a bf16 rounding)."""
    if _is_hip():
        return list(defines) + ['-O3']
    return ['-res-usage'] + list(defines) + ['-O3', '-Xptxas -O3', '--extra-device-vectorization']


def _infctx_cuda_cflags() -> list:
    # -std and the C++ ABI are left to torch.utils.cpp_extension: recent PyTorch
    # requires C++20 and sets its own ABI flag, so forcing -std=c++17 or
    # -D_GLIBCXX_USE_CXX11_ABI=0 breaks the build.
    # So is the GPU architecture, as for the other kernels: PyTorch builds for the cards it sees. A list of architectures
    # given here began with compute_70, which CUDA 13 no longer has: the kernel was not built, and training went on with
    # the PyTorch recurrence after one line of output.
    if _is_hip():
        return ['-O3', '-ffast-math']
    return ['-O3', '--use_fast_math']


def op_namespace(kind: str, head_size: int) -> str:
    """Extension name = TORCH_LIBRARY namespace of one kernel build (``torch.ops.<name>``)."""
    return f"rwkvserve_{kind}_h{int(head_size)}"


def _build_op_library(name: str, sources, cuda_defines, cxx_defines=(), cuda_flags=None) -> None:
    """JIT-build (or load the cached build of) a TORCH_LIBRARY extension registering namespace ``name``.
    cuda_flags: the function that adds the compiler flags to the defines (default: the WKV kernels' flags)."""
    from torch.utils.cpp_extension import load
    from .cuda_compiler import cuda_compiler
    define = f'-DRWKV_OP_NS={name}'
    with cuda_compiler(_get_cache_dir()):
        load(name=name, sources=list(sources), is_python_module=False, verbose=False,
             extra_cflags=['-O3', define] + list(cxx_defines),
             extra_cuda_cflags=(cuda_flags or _kernel_cflags)([define] + list(cuda_defines)))


def _get_rank():
    """Get the current process rank."""
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except Exception:
        pass
    try:
        return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    except Exception:
        return 0
    return 0

def _get_world_size():
    """Get the total number of processes."""
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
    except Exception:
        pass
    try:
        return int(os.environ.get("WORLD_SIZE", "1"))
    except Exception:
        return 1
    return 1

# 2026-12-19: no collective here. The loaders used to build on rank 0, call a global dist.barrier(), then build on the
# other ranks: a deadlock whenever ranks reach their first WKV call at different times (pipeline parallelism, or a
# rank-0-only evaluation inside a torchrun job; found in rwkvtune's copy on 2 x RTX 5090). The interprocess build lock
# alone serialises the builds: whichever process gets it first compiles, the others then load the cached build.


def _get_cache_dir():
    """Get PyTorch extension cache directory."""
    import torch.utils.cpp_extension as cpp_ext
    cache_dir = os.environ.get('TORCH_EXTENSIONS_DIR')
    if cache_dir is None:
        cache_dir = os.path.join(os.path.expanduser('~'), '.cache', 'torch_extensions')
    return Path(cache_dir)


@contextmanager
def _interprocess_build_lock(module_name: str):
    cache_dir = _get_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir / f".{module_name}.lock"
    f = open(lock_path, "a+")
    try:
        try:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        except Exception:
            pass
        yield
    finally:
        try:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            f.close()
        except Exception:
            pass

def _check_cache_exists(module_name: str) -> bool:
    """Check if CUDA operator compilation cache exists."""
    try:
        import torch
        cache_dir = _get_cache_dir()

        python_version = f"py{sys.version_info.major}{sys.version_info.minor}"
        cuda_version = torch.version.cuda.replace('.', '') if torch.version.cuda else 'cpu'

        candidates = [
            cache_dir / module_name,
            cache_dir / f"{python_version}_cu{cuda_version}" / module_name,
        ]

        for module_cache_dir in candidates:
            if module_cache_dir.exists():
                so_files = list(module_cache_dir.rglob('*.so')) + list(module_cache_dir.rglob('*.pyd'))
                if len(so_files) > 0:
                    return True

        return False
    except Exception:
        return False

def _should_print_compile_info() -> bool:
    """Only print compile info on rank 0 or single-GPU mode."""
    return _get_rank() == 0


# ============================================================================
# CPU operator
# ============================================================================

def load_cpu_operator(head_size: int = 64) -> Callable:
    """
    Load the CPU WKV operator (official implementation).

    Args:
        head_size: Attention head size.

    Returns:
        CPU operator function.
    """
    global _cpu_operators

    if head_size in _cpu_operators:
        return _cpu_operators[head_size]

    from .wkv_cpu import RUN_CPU_RWKV7

    print(f"Loading portable PyTorch RWKV7 recurrence (head_size={head_size})")

    def _cpu_operator_wrapper(r, w, k, v, a, b, state=None, return_state=False, inplace=False):
        """inplace: write the final state into ``state`` (and return it) instead of a new tensor."""
        output, final_state = RUN_CPU_RWKV7(r, w, k, v, a, b, head_size, state=state)
        output = output.to(r.dtype)      # computed in fp32, given back as the kernels do: the next layer has r's dtype
        if inplace and state is not None:
            state.copy_(final_state)
            final_state = state
        if return_state:
            return output, final_state
        else:
            return output

    _cpu_operators[head_size] = _cpu_operator_wrapper

    return _cpu_operator_wrapper


# ============================================================================
# CUDA operators
# ============================================================================

def load_cuda_operator_train(head_size: int = 64) -> Callable:
    """
    Load the CUDA WKV operator (training version).

    Features:
    - Supports backpropagation
    - Uses Wind Backstepping algorithm
    - Auto JIT compilation
    - Distributed training support (multi-GPU)
    - Automatic cache detection

    Args:
        head_size: Attention head size.

    Returns:
        CUDA training operator function.
    """
    global _cuda_operator_train

    if head_size in _cuda_operator_train:
        return _cuda_operator_train[head_size]

    with _load_lock:
        if head_size in _cuda_operator_train:
            return _cuda_operator_train[head_size]

        import torch
        from typing import cast

        rank = _get_rank()
        world_size = _get_world_size()

        local_cuda_dir = os.path.join(os.path.dirname(__file__), 'cuda')
        module_name = op_namespace("wind_backstepping", head_size)
        sources = [os.path.join(local_cuda_dir, 'wkv7_cuda.cu'), os.path.join(local_cuda_dir, 'wkv7_op.cpp')]

        cache_exists = _check_cache_exists(module_name)

        if rank == 0:
            if cache_exists:
                print(f"Loading RWKV7 CUDA training operator (cached, head_size={head_size})")
            else:
                print(f"First-time RWKV7 CUDA training operator compilation (head_size={head_size})")
                print("  Compiling CUDA kernel... (subsequent loads will use cache)")
        elif not cache_exists:
            print(f"[Rank {rank}/{world_size}] Waiting for the CUDA operator build lock (another process may be compiling)...")

        CHUNK_LEN = 16

        defines = [f'-D_C_={head_size}', f'-D_CHUNK_LEN_={CHUNK_LEN}']

        try:
            with _interprocess_build_lock(module_name):
                start_time = time.time()
                _build_op_library(module_name, sources, defines)
                load_time = time.time() - start_time
            print(f"Training operator loaded ({load_time:.2f}s)" if rank == 0 else f"[Rank {rank}] Training operator loaded")
        except Exception as e:   # as the inference operator below: a server without a compiler answers, only slowly
            print(f"Warning: CUDA operator compilation failed: {e}")
            print("  Falling back to pure PyTorch implementation (slower)")
            _cuda_operator_train[head_size] = load_cpu_operator(head_size)
            return _cuda_operator_train[head_size]

        train_ops = getattr(torch.ops, module_name)
        op_forward, op_backward = train_ops.forward, train_ops.backward

        class WindBackstepping(torch.autograd.Function):
            @staticmethod
            def forward(ctx, w, q, k, v, z, b):
                B, T, H, C = w.shape
                assert T % CHUNK_LEN == 0, f"Sequence length {T} must be a multiple of {CHUNK_LEN}"

                w, q, k, v, z, b = [i.to(torch.bfloat16) if i.dtype != torch.bfloat16 else i
                                    for i in [w, q, k, v, z, b]]

                assert all(i.is_contiguous() for i in [w, q, k, v, z, b])

                y = torch.empty_like(v)
                s = torch.empty(B, H, T//CHUNK_LEN, C, C, dtype=torch.float32, device=w.device)
                sa = torch.empty(B, T, H, C, dtype=torch.float32, device=w.device)
                op_forward(w, q, k, v, z, b, y, s, sa)
                ctx.save_for_backward(w, q, k, v, z, b, s, sa)
                return y

            @staticmethod
            def backward(ctx, *grad_outputs):
                (dy,) = grad_outputs
                assert dy.dtype == torch.bfloat16
                # Autograd may pass a non-contiguous grad (e.g. from y.sum()); the kernel needs contiguous memory.
                dy = dy.contiguous()
                w, q, k, v, z, b, s, sa = ctx.saved_tensors
                dw, dq, dk, dv, dz, db = [torch.empty_like(x) for x in [w, q, k, v, z, b]]
                op_backward(w, q, k, v, z, b, dy, s, sa, dw, dq, dk, dv, dz, db)
                return dw, dq, dk, dv, dz, db

        def RUN_CUDA_RWKV7g(q, w, k, v, a, b):
            B, T, HC = q.shape
            # The kernel requires T % CHUNK_LEN(16) == 0. Pad to a multiple with an
            # identity chunk (w=-20 -> decay=exp(-exp(-20))~1, q/k/v/a/b=0 -> no
            # write) so arbitrary-length GPT-mode forwards work; outputs are sliced
            # back to T. Training inputs already divisible by 16 are unaffected.
            pad = (-T) % 16
            if pad:
                q = torch.cat([q, q.new_zeros(B, pad, HC)], dim=1)
                w = torch.cat([w, w.new_full((B, pad, HC), -20.0)], dim=1)
                k = torch.cat([k, k.new_zeros(B, pad, HC)], dim=1)
                v = torch.cat([v, v.new_zeros(B, pad, HC)], dim=1)
                a = torch.cat([a, a.new_zeros(B, pad, HC)], dim=1)
                b = torch.cat([b, b.new_zeros(B, pad, HC)], dim=1)
            q = q.to(torch.bfloat16) if q.dtype != torch.bfloat16 else q
            w = w.to(torch.bfloat16) if w.dtype != torch.bfloat16 else w
            k = k.to(torch.bfloat16) if k.dtype != torch.bfloat16 else k
            v = v.to(torch.bfloat16) if v.dtype != torch.bfloat16 else v
            a = a.to(torch.bfloat16) if a.dtype != torch.bfloat16 else a
            b = b.to(torch.bfloat16) if b.dtype != torch.bfloat16 else b
            q, w, k, v, a, b = [i.view(B, T + pad, HC//head_size, head_size) for i in [q, w, k, v, a, b]]
            if torch.is_grad_enabled() and any(i.requires_grad for i in (q, w, k, v, a, b)):
                y_chunk = WindBackstepping.apply(w, q, k, v, a, b)
            else:   # the states for backward (40 KB a token at C = 2048) are not kept
                y_chunk, none = torch.empty_like(v), v.new_empty(0, dtype=torch.float32)
                with torch.no_grad():
                    op_forward(w, q, k, v, a, b, y_chunk, none, none)
            y_tensor = cast(torch.Tensor, y_chunk)
            return torch.reshape(y_tensor, (B, T + pad, HC))[:, :T, :].contiguous()

        _cuda_operator_train[head_size] = RUN_CUDA_RWKV7g

        if rank == 0:
            print("RWKV7 CUDA training operator ready")

        return _cuda_operator_train[head_size]


def _inference_runner(kernels, head_size: int) -> Callable:
    """The stateful (RNN-mode) WKV call around the wkv7s kernels ``{dtype: kernel}``; each kernel has the
    official signature (B, T, C, H, state, r, w, k, v, a, b, y) and updates ``state`` in place."""
    import torch

    def RUN_CUDA_RWKV7S(r, w, k, v, a, b, state=None, return_state=False, inplace=False):
        """r..b: [B, T, C] or [T, C]; state: [B, H, N, N] (fp32). Returns y (and the final state).

        The kernel updates the state buffer it gets. inplace=False (default): it gets a private
        copy, so caller-owned tensors (state caches, other requests' slots) are never modified and
        CPU/CUDA mutation semantics agree. inplace=True: the final state is written into ``state``
        itself (no copy when it is a contiguous fp32 tensor on the device), which is returned.
        """
        if state is None:
            raise ValueError("wkv7s requires a state argument")
        # The kernel indexes raw pointers, assuming contiguous [B, T, C] inputs and a
        # contiguous [B, H, N, N] state. Slices such as x[:, :n] would be misread.
        r, w, k, v, a, b = [t.contiguous() for t in (r, w, k, v, a, b)]
        if r.ndim == 2:
            (T, C), B = r.shape, 1
        elif r.ndim == 3:
            B, T, C = r.shape
        else:
            raise RuntimeError(f"Unexpected input shape: {r.shape}, expected [T, C] or [B, T, C]")
        kernel = kernels.get(r.dtype)
        if kernel is None:
            raise RuntimeError(f"Unsupported dtype for wkv7s operator: {r.dtype}")
        direct = (inplace and state.dtype == torch.float32 and state.is_contiguous()
                  and state.device == r.device)
        work = state if direct else state.to(device=r.device, dtype=torch.float32,
                                             memory_format=torch.contiguous_format, copy=True)
        if work.numel() != B * C * head_size:
            raise RuntimeError(f"State of shape {tuple(state.shape)} does not fit B={B}, C={C}, "
                               f"head_size={head_size}")
        y = torch.empty_like(r)
        if torch.is_grad_enabled():   # forward-only op (no autograd kernel)
            with torch.no_grad():
                kernel(B, T, C, C // head_size, work, r, w, k, v, a, b, y)
        else:
            kernel(B, T, C, C // head_size, work, r, w, k, v, a, b, y)
        if inplace and not direct:
            state.copy_(work)
            work = state
        if return_state:
            return y, work
        return y

    return RUN_CUDA_RWKV7S


def load_cuda_operator_inference(head_size: int = 64) -> Callable:
    """
    Load the CUDA WKV operator (inference version with state support).

    Features:
    - Supports state passing (RNN-mode inference)
    - Forward-only
    - Optimized for inference
    - Distributed support (multi-GPU)
    - Automatic cache detection

    Args:
        head_size: Attention head size.

    Returns:
        CUDA inference operator function.
    """
    global _cuda_operator_inference

    if head_size in _cuda_operator_inference:
        return _cuda_operator_inference[head_size]

    with _load_lock:
        if head_size in _cuda_operator_inference:
            return _cuda_operator_inference[head_size]

        import torch

        rank = _get_rank()
        world_size = _get_world_size()

        local_cuda_dir = os.path.join(os.path.dirname(__file__), 'cuda')
        module_name = op_namespace("wkv7s", head_size)
        sources = [os.path.join(local_cuda_dir, 'wkv7s_op.cpp'), os.path.join(local_cuda_dir, 'wkv7s.cu')]

        cache_exists = _check_cache_exists(module_name)

        if rank == 0:
            if cache_exists:
                print(f"Loading RWKV7s CUDA inference operator (cached, head_size={head_size})")
            else:
                print(f"First-time RWKV7s CUDA inference operator compilation (head_size={head_size})")
                print("  Compiling CUDA kernel...")
        elif not cache_exists:
            print(f"[Rank {rank}/{world_size}] Waiting for the inference operator build lock (another process may be compiling)...")

        defines = [f'-D_N_={head_size}']

        try:
            if rank == 0:
                with _interprocess_build_lock(module_name):
                    start_time = time.time()
                    _build_op_library(module_name, sources, defines)
                    load_time = time.time() - start_time
                    print(f"Inference operator loaded ({load_time:.2f}s)")


            if rank > 0:
                with _interprocess_build_lock(module_name):
                    _build_op_library(module_name, sources, defines)
                print(f"[Rank {rank}] Inference operator loaded")

        except Exception as e:
            print(f"Warning: CUDA operator compilation failed: {e}")
            print("  Falling back to pure PyTorch implementation (slower)")
            _cuda_operator_inference[head_size] = load_cpu_operator(head_size)
            return _cuda_operator_inference[head_size]

        inf_ops = getattr(torch.ops, module_name)
        kernels = {torch.float16: inf_ops.forward_fp16.default, torch.bfloat16: inf_ops.forward_bf16.default,
                   torch.float32: inf_ops.forward_fp32.default}

        RUN_CUDA_RWKV7S = _inference_runner(kernels, head_size)

        _cuda_operator_inference[head_size] = RUN_CUDA_RWKV7S

        if rank == 0:
            print("RWKV7s CUDA inference operator ready (with state support)")

        return _cuda_operator_inference[head_size]


_cuda_operator_block = []   # [torch.ops namespace, or None if it did not build]


def load_cuda_operator_block():
    """A whole block in one call (``cuda/block_op.cpp``, used by ``rwkv7.fused_block``): the ``torch.ops`` namespace, or None
    (with a warning) where it cannot be built."""
    with _load_lock:
        if not _cuda_operator_block:
            import torch
            name = op_namespace('block', 64)
            folder = os.path.join(os.path.dirname(__file__), 'cuda')
            cached, start = _check_cache_exists(name), time.time()
            if not cached and _should_print_compile_info():
                print("First-time compilation of the fused RWKV7 block", flush=True)
            try:
                with _interprocess_build_lock(name):
                    _build_op_library(name, [os.path.join(folder, 'block_op.cpp'), os.path.join(folder, 'block_cuda.cu')], (),
                                      cxx_defines=[f"-DRWKV_NS_WKV7S={op_namespace('wkv7s', 64)}",
                                                   f"-DRWKV_NS_WKV7={op_namespace('wind_backstepping', 64)}"],
                                      cuda_flags=_elementwise_cflags)
                _cuda_operator_block.append(getattr(torch.ops, name))
                if _should_print_compile_info():
                    print(f"Fused RWKV7 block loaded ({time.time() - start:.2f}s)", flush=True)
            except Exception as e:
                print(f"Warning: the fused RWKV7 block did not build, running without it: {e}")
                _cuda_operator_block.append(None)
        return _cuda_operator_block[0]


# ============================================================================
# Unified loading interface
# ============================================================================

def default_device() -> str:
    """The device of an operator that is loaded before there are tensors to look at: RWKV_DEVICE, else a GPU if there is
    one."""
    chosen = os.environ.get("RWKV_DEVICE", "auto")
    if chosen != "auto":
        return chosen
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_wkv_operator(device: Optional[str] = None, for_inference: bool = False, head_size: int = 64) -> Callable:
    """
    Load WKV operator (unified entry point).

    Args:
        device: 'cpu', 'cuda' or 'npu' (default: see ``default_device``)
        for_inference: Whether for inference (only matters for CUDA)
        head_size: Attention head size

    Returns:
        WKV operator function.
    """
    device = device or default_device()
    if device in ('cpu', 'npu'):
        # This PyTorch recurrence allocates its output and state on the input device.
        return load_cpu_operator(head_size)
    elif device == 'cuda':
        if for_inference:
            return load_cuda_operator_inference(head_size)
        else:
            return load_cuda_operator_train(head_size)
    else:
        raise ValueError(f"Unsupported device type: {device}. Expected cpu, cuda, or npu.")


def resolve_wkv_operator(device_type: str, for_inference: bool, head_size: int = 64) -> Callable:
    """The operator ``rwkv7_wkv`` uses for tensors on ``device_type``, which alone selects it: a process may run models on
    several devices (RWKV_DEVICE used to decide it for all of them). Callers on a hot path resolve it once and keep it."""
    # "cpu": the PyTorch recurrence, on any other device
    return load_wkv_operator("cuda" if device_type == "cuda" else "cpu", for_inference, head_size)


# ============================================================================
# Convenience interface (backward compatible)
# ============================================================================

def rwkv7_wkv(q, w, k, v, a, b, head_size=64, state=None, return_state=False, inplace=False):
    """
    RWKV7 WKV operation convenience interface.

    Automatically selects the appropriate operator based on input tensor device.

    Args:
        q, w, k, v, a, b: Input tensors [B, T, C]
        head_size: Attention head size
        state: Input state (optional, for inference)
        return_state: Whether to return state
        inplace: write the final state into ``state`` instead of a new tensor (inference only)

    Returns:
        Output tensor [B, T, C]
        state: Final state (only when return_state=True)
    """
    for_inference = (state is not None) or return_state

    operator = resolve_wkv_operator(q.device.type, for_inference, head_size)

    if for_inference:
        return operator(q, w, k, v, a, b, state=state, return_state=return_state, inplace=inplace)
    else:
        return operator(q, w, k, v, a, b)


# ============================================================================
# Infinite context (infctx) operator
# ============================================================================

def load_cuda_operator_infctx():
    """
    Load the CUDA WKV operator (infinite-context training version).

    Features:
    - Supports infinite-length context training
    - Uses segmented state passing
    - Auto JIT compilation
    - Distributed training support (multi-GPU)
    - Automatic cache detection

    Returns:
        CUDA infctx operator module.
    """
    import torch
    global _cuda_operator_infctx

    if _cuda_operator_infctx is not None:
        return _cuda_operator_infctx

    with _load_lock:
        if _cuda_operator_infctx is not None:
            return _cuda_operator_infctx

        from torch.utils.cpp_extension import load
        from .cuda_compiler import cuda_compiler

        rank = _get_rank()
        world_size = _get_world_size()

        cuda_dir = Path(__file__).parent / 'cuda'
        module_name = 'rwkvserve_wkv7_infctx'

        cache_exists = _check_cache_exists(module_name)

        if rank == 0:
            if cache_exists:
                print("Loading RWKV7 infinite-context CUDA operator (cached)")
            else:
                print("First-time RWKV7 infinite-context CUDA operator compilation")
                print("  Compiling CUDA kernel...")
        elif not cache_exists:
            print(f"[Rank {rank}/{world_size}] Waiting for the infctx operator build lock (another process may be compiling)...")

        try:
            if rank == 0:
                with _interprocess_build_lock(module_name), cuda_compiler(_get_cache_dir()):
                    start_time = time.time()
                    _cuda_operator_infctx = load(
                        name=module_name,
                        sources=[
                            str(cuda_dir / 'wkv7_infctx_op.cpp'),
                            str(cuda_dir / 'wkv7_infctx_cuda.cu'),
                        ],
                        extra_cflags=['-O3'],
                        extra_cuda_cflags=_infctx_cuda_cflags(),
                        verbose=False
                    )
                    load_time = time.time() - start_time
                    print(f"Infinite-context operator loaded ({load_time:.2f}s)")


            if rank > 0:
                with _interprocess_build_lock(module_name), cuda_compiler(_get_cache_dir()):
                    _cuda_operator_infctx = load(
                        name=module_name,
                        sources=[
                            str(cuda_dir / 'wkv7_infctx_op.cpp'),
                            str(cuda_dir / 'wkv7_infctx_cuda.cu'),
                        ],
                        extra_cflags=['-O3'],
                        extra_cuda_cflags=_infctx_cuda_cflags(),
                        verbose=False
                    )
                print(f"[Rank {rank}] Infinite-context operator loaded")

            return _cuda_operator_infctx

        except Exception as e:
            if rank == 0:
                print(f"Warning: Failed to load wkv7_infctx_op: {e}")
                print("  Falling back to pure PyTorch implementation (slower)")
            _cuda_operator_infctx = None
            return None
