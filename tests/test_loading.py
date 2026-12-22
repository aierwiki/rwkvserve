"""Loading a model: the parameters are the tensors of the file, bit for bit, whichever way it is read, and nothing of the
model depends on the file afterwards. CPU; the last test needs a GPU."""
import os
import random

import pytest
import torch

from rwkvserve.data.tokenizers import rwkv_tokenizer
from rwkvserve.inference.pipeline import InferencePipeline
from rwkvserve.models import auto_model
from rwkvserve.models.auto_model import AutoModel, read_pth
from rwkvserve.models.configuration import RWKVConfig
from rwkvserve.models.rwkv7.model import RWKV7Model

CONFIG = dict(n_layer=2, n_embd=64, vocab_size=96, head_size_a=32)
FORMATS = ['pth', 'safetensors']
KINDS = FORMATS + ['official']
DTYPES = {'fp32': torch.float32, 'bf16': torch.bfloat16}
OPTIONS = [{}]


@pytest.fixture
def model():
    torch.manual_seed(3)
    m = RWKV7Model(RWKVConfig(**CONFIG))
    with torch.no_grad():
        for p in m.parameters():
            p.normal_()
    return m


def directory(path, model, fmt, state=None):
    model.config.save_pretrained(str(path))
    state = {k: v.clone() for k, v in (model.state_dict() if state is None else state).items()}
    if fmt == 'pth':
        torch.save(state, path / 'model.pth')
    else:
        from safetensors.torch import save_file
        save_file(state, str(path / 'model.safetensors'))
    return path


def store(path, model, kind, state):
    """Write ``state`` as weights of the model: a directory in one of FORMATS, or an official file by itself. Returns what
    to load."""
    if kind in FORMATS:
        return str(directory(path, model, kind, state))
    torch.save(state, path / 'rwkv.pth')
    return str(path / 'rwkv.pth')


def same(model, state, dtype):
    own = model.state_dict()
    return own.keys() == state.keys() and all(torch.equal(own[k], v.to(dtype)) and own[k].dtype == dtype
                                              for k, v in state.items())


def zero(path):
    """Write zeros over a file, in place."""
    n = os.path.getsize(path)
    with open(path, 'r+b') as f:
        f.write(bytes(n))


@pytest.mark.parametrize('fmt', FORMATS)
@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('options', OPTIONS)
def test_a_directory(tmp_path, model, fmt, dtype, options):
    want = model.state_dict()
    path = directory(tmp_path, model, fmt)
    m = AutoModel.from_pretrained(str(path), dtype=dtype, **options)
    zero(path / f'model.{fmt}')   # the parameters are the model's own
    assert same(m, want, DTYPES[dtype])
    assert all(p.requires_grad and p.is_contiguous() for p in m.parameters())


@pytest.mark.parametrize('dtype', DTYPES)
def test_an_official_file(tmp_path, model, dtype):
    torch.save(model.state_dict(), tmp_path / 'rwkv.pth')
    m = AutoModel.from_pretrained(str(tmp_path / 'rwkv.pth'), dtype=dtype)
    zero(tmp_path / 'rwkv.pth')
    assert same(m, model.state_dict(), DTYPES[dtype])


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('options', OPTIONS)
def test_a_missing_tensor_is_an_error_that_names_it(tmp_path, model, kind, options):
    """It used to keep its random initial value, and nothing said so. The caller may name what is to start from there."""
    gone = 'blocks.1.att.w0'
    path = store(tmp_path, model, kind, {k: v for k, v in model.state_dict().items() if k != gone})
    for allowed in ({}, {'allow_missing': ('head.', 'blocks.1.ffn.')}, {'strict': True}):
        with pytest.raises(ValueError, match=gone):
            AutoModel.from_pretrained(path, **allowed, **options)
    want = {**model.state_dict(), gone: RWKV7Model(RWKVConfig(**CONFIG)).blocks[1].att.w0.data}
    for allowed in ((gone,), 'blocks.1.att.'):
        assert same(AutoModel.from_pretrained(path, allow_missing=allowed, **options), want, torch.float32)


@pytest.mark.parametrize('options', OPTIONS)
def test_names_with_a_prefix(tmp_path, model, options):
    """As a module around the model saves them: not one tensor was loaded, and nothing said so."""
    path = store(tmp_path, model, 'pth', {f'model.{k}': v for k, v in model.state_dict().items()})
    with pytest.raises(ValueError, match=r"model's tensors: emb\.weight.* and \d+ more\..* tensors: model\.emb\.weight"):
        AutoModel.from_pretrained(path, **options)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('options', OPTIONS)
def test_tensors_that_are_not_the_models(tmp_path, model, kind, options):
    path = store(tmp_path, model, kind, {**model.state_dict(), 'blocks.1.att.more': torch.zeros(2)})
    with pytest.raises(ValueError, match='blocks.1.att.more'):
        AutoModel.from_pretrained(path, strict=True, **options)
    assert same(AutoModel.from_pretrained(path, strict=False, **options), model.state_dict(), torch.float32)


def test_the_models_own_loader_is_strict_unless_told_otherwise(model):
    state, gone, other = model.state_dict(), 'blocks.0.ln0.bias', RWKV7Model(model.config)
    part = {k: v for k, v in state.items() if k != gone}
    for wrong, name in ((part, gone), ({**state, 'more': torch.zeros(1)}, 'more')):
        with pytest.raises(RuntimeError, match=name):
            other.load_state_dict(wrong)
    assert other.load_state_dict(part, strict=False).missing_keys == [gone]


def test_a_new_embedding_by_itself_leaves_the_first_layer_norm_on(model):
    """Only whole weights without ``ln0`` have a normalized embedding. A part of them that had one (what an adapter saves
    besides LoRA, say) switched the first LayerNorm off."""
    state = model.state_dict()
    model.load_state_dict({'emb.weight': state['emb.weight'].clone()}, strict=False)
    assert not model.blocks[0].skip_ln0 and same(model, state, torch.float32)


def test_text_inference_from_a_file_that_lacks_a_tensor(tmp_path):
    state = RWKV7Model(RWKVConfig(**{**CONFIG, 'head_size_a': 64})).state_dict()
    torch.save({k: v for k, v in state.items() if k != 'ln_out.weight'}, tmp_path / 'rwkv.pth')
    with pytest.raises(ValueError, match='ln_out.weight'):
        InferencePipeline(str(tmp_path / 'rwkv.pth'), device='cpu', precision='fp32')


@pytest.mark.parametrize('options', OPTIONS)
def test_the_other_ways_weights_are_stored(tmp_path, model, options):
    """What RWKV7Model.load_state_dict sorts out: an embedding stored normalized (no ``ln0``), a flat ``r_k``, the ``v``
    parameters of the first layer that official files have and no model uses."""
    state = model.state_dict()
    normalized = {k: v for k, v in state.items() if '.ln0.' not in k}
    flat = {k: v.flatten() if k.endswith('.r_k') else v for k, v in state.items()}
    more = {**state, **{f'blocks.0.att.v{i}': torch.zeros(2, 2) for i in range(3)}}
    for i, (kind, stored, skips) in enumerate((('pth', normalized, True), ('pth', flat, False), ('pth', more, False),
                                               ('official', normalized, True), ('official', more, False))):
        folder = tmp_path / str(i)
        folder.mkdir()
        m = AutoModel.from_pretrained(store(folder, model, kind, stored), strict=True, **options)
        assert m.blocks[0].skip_ln0 is skips and m._emb_preprocessed is skips
        assert same(m, normalized if skips else state, torch.float32)   # no first LayerNorm that is not used


@pytest.mark.parametrize('fmt', FORMATS)
def test_a_model_with_a_normalized_embedding_is_saved_as_one(tmp_path, model, fmt):
    """It kept the first LayerNorm it does not use, and saved its tensors: read back, it applied that LayerNorm."""
    state = model.state_dict()
    normalized = {k: v for k, v in state.items() if '.ln0.' not in k}
    a = RWKV7Model(model.config).eval()
    a.load_state_dict(normalized)
    assert same(a, normalized, torch.float32) and not any('ln0' in name for name, _ in a.named_parameters())
    AutoModel.save_pretrained(a, str(tmp_path), save_format=fmt)
    b = AutoModel.from_pretrained(str(tmp_path)).eval()
    x = torch.arange(16).view(1, 16)
    with torch.no_grad():
        assert b.blocks[0].skip_ln0 and same(b, normalized, torch.float32) and torch.equal(a(x), b(x))
        b.load_state_dict(state)   # whole weights that have the LayerNorm bring it back
        assert not b.blocks[0].skip_ln0 and same(b, state, torch.float32) and not torch.equal(a(x), b(x))


@pytest.mark.parametrize('options', OPTIONS)
def test_a_tensor_of_another_shape_is_an_error(tmp_path, model, options):
    state = model.state_dict()
    state['head.weight'] = state['head.weight'][:-1].clone()
    model.config.save_pretrained(str(tmp_path))
    torch.save(state, tmp_path / 'model.pth')
    with pytest.raises(RuntimeError, match='head.weight'):
        AutoModel.from_pretrained(str(tmp_path), **options)


@pytest.mark.parametrize('zipped', [True, False])
def test_reading_mapped_and_copied(tmp_path, model, zipped):
    torch.save(model.state_dict(), tmp_path / 'm.pth', _use_new_zipfile_serialization=zipped)
    a, b = (read_pth(str(tmp_path / 'm.pth'), mapped=mapped, weights_only=True) for mapped in (True, False))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_a_complete_directory_is_loaded_without_making_random_values(tmp_path, model):
    path = str(directory(tmp_path, model, 'pth'))
    before = torch.get_rng_state()
    AutoModel.from_pretrained(path)
    assert torch.equal(torch.get_rng_state(), before)


def test_the_tokenizer_takes_the_longest_match_and_tokens_can_be_added():
    vocab = os.path.join(os.path.dirname(rwkv_tokenizer.__file__), 'vocab', 'rwkv_vocab_v20230424.txt')
    tok = rwkv_tokenizer.TRIE_TOKENIZER(vocab)

    def longest(src):
        out, i = [], 0
        while i < len(src):
            n = next(n for n in range(min(len(src) - i, 128), 0, -1) if src[i:i + n] in tok.token2idx)
            out.append(tok.token2idx[src[i:i + n]])
            i += n
        return out
    rng = random.Random(5)
    words = list(tok.token2idx)
    texts = [b''.join(rng.choice(words) for _ in range(40)) for _ in range(40)] + [bytes(range(256))]
    assert all(tok.encodeBytes(s) == longest(s) for s in texts)
    node = tok.root
    for ch in b'<|':
        node = node.to[ch]
    leaf = next(w for w in words if tok.root.find_longest(w)[1].to is rwkv_tokenizer.NO_CHILD)
    for i, new in enumerate((b'<|im_start|>', leaf + b'\x00<new>')):   # below a node with children, below one without
        tok.token2idx[new] = 70000 + i
        tok.root.add(new, val=(new, 70000 + i))
        assert tok.encodeBytes(b'a' + new + b'a') == longest(b'a' + new + b'a') and 70000 + i in tok.encodeBytes(new)
    assert all(tok.encodeBytes(s) == longest(s) for s in texts)


def test_only_an_nvidia_gpu_gets_weights_from_the_pages_of_the_file(monkeypatch):
    monkeypatch.setattr(torch.version, 'hip', None)
    assert [auto_model._straight_to(d) for d in ('cuda', torch.device('cuda', 1), 'cpu', None, 'mps', 'npu:0')] == [
        True, True, False, False, False, False]
    monkeypatch.setattr(torch.version, 'hip', '6.4')
    assert not auto_model._straight_to('cuda')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
@pytest.mark.parametrize('fmt', ['official'] + FORMATS)
@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('options', OPTIONS)
def test_onto_a_gpu(tmp_path, model, fmt, dtype, options):
    if fmt == 'official':
        path = tmp_path / 'rwkv.pth'
        torch.save(model.state_dict(), path)
    else:
        path = directory(tmp_path, model, fmt)
    m = AutoModel.from_pretrained(str(path), device='cuda', dtype=dtype, **options)
    assert all(p.is_cuda for p in m.parameters())
    assert same(m.cpu(), model.state_dict(), DTYPES[dtype])


@pytest.mark.parametrize('normalized', [False, True])
def test_the_decoder_of_the_older_vision_path_is_the_model_it_copies(normalized):
    """It took the tensors with the plain loader of a module, which knows nothing of an embedding that is normalized
    already: the decoder applied the first LayerNorm to it."""
    import types
    Trained = pytest.importorskip('rwkvtune.models.rwkv7.model').RWKV7Model
    from rwkvtune.models.configuration import RWKVConfig as TrainedConfig
    from rwkvserve.inference.vision import VisionRunner
    torch.manual_seed(5)
    source = Trained(TrainedConfig(**CONFIG)).eval()
    with torch.no_grad():
        for p in source.parameters():
            p.normal_(std=0.2)
    if normalized:
        state = {k: v for k, v in source.state_dict().items() if '.ln0.' not in k}
        source = Trained(source.config).eval()
        source.load_state_dict(state)
    runner = VisionRunner(types.SimpleNamespace(rwkv=source), None, None, {}, torch.device('cpu'), [])
    x = torch.arange(16).view(1, 16)
    with torch.no_grad():
        assert runner.decoder.blocks[0].skip_ln0 is normalized
        assert torch.allclose(runner.decoder(x), source(x), atol=1e-5)
