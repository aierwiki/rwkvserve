"""The WKV operator loaders must not call a collective (2026-12-19).

They used to build on rank 0, call a global torch.distributed.barrier(), then build on the other ranks. Ranks that reach
their first WKV call at different times then deadlock: pipeline parallelism (found in rwkvtune's copy of this loader
on 2 x RTX 5090: stage 0 at the barrier, stage 1 waiting for stage 0's activations), or a rank-0-only evaluation inside
a torchrun job. The interprocess build lock alone serialises the builds."""
import torch

from rwkvserve.models.rwkv7.operators import wkv_loader


def test_a_non_zero_rank_loads_the_training_operator_without_a_collective(tmp_path, monkeypatch):
    monkeypatch.setenv('TORCH_EXTENSIONS_DIR', str(tmp_path))
    monkeypatch.setenv('RANK', '2')
    monkeypatch.setenv('WORLD_SIZE', '4')
    hs = 40
    name = wkv_loader.op_namespace('wind_backstepping', hs)
    builds = []
    monkeypatch.setattr(wkv_loader, '_build_op_library', lambda n, sources, defines: builds.append(n))

    def no_collective(*a, **k):
        raise AssertionError('the operator loader must not call a collective')

    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.distributed, 'barrier', no_collective)
    lib = torch.library.Library(name, 'DEF')      # what the build would register
    lib.define('forward(Tensor x) -> Tensor')
    lib.define('backward(Tensor x) -> Tensor')
    try:
        op = wkv_loader.load_cuda_operator_train(hs)
        assert callable(op)
        assert builds == [name]                   # built (loaded) once, by this rank itself, under the lock
        assert (tmp_path / f'.{name}.lock').exists()
    finally:
        wkv_loader._cuda_operator_train.pop(hs, None)
        del lib
