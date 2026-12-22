"""Merging a LoRA adapter into the model that is served: every tensor of the adapter is used, or nothing is merged and an
error names what cannot be (CPU).

Before 2026-12-23 what did not fit was passed over, with a line that counted what was merged, and the model that was served
was the base model or something between it and the trained one:
- ``target_modules`` missing from the settings of the adapter (a trainer that was given none wrote null): no LoRA merged;
- names with a prefix, or as HuggingFace PEFT writes them: nothing merged;
- a LoRA for a layer the model does not have, a matrix without its partner, another tensor that is not the model's: left out;
- a rank other than the one in the settings: merged with the scaling of the settings."""
import json

import pytest
import torch

from rwkvserve.models.configuration import RWKVConfig
from rwkvserve.models.rwkv7.model import RWKV7Model
from rwkvserve.peft import load_and_merge_lora

LAYERS = ['blocks.0.att.key', 'blocks.1.att.receptance', 'blocks.1.ffn.value']
SAVED = ['blocks.0.ln1.weight', 'blocks.1.ln2.bias', 'ln_out.weight']


def model(dtype=torch.float32):
    torch.manual_seed(0)
    m = RWKV7Model(RWKVConfig(n_layer=2, n_embd=64, vocab_size=32, head_size_a=32))
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(std=0.1)
    return m.to(dtype).eval()


def adapter(base, r=4):
    """The tensors of an adapter as rwkvtune writes them, and the weights of the base model with them merged."""
    g = torch.Generator().manual_seed(1)
    own = base.state_dict()
    state, want = {}, {k: v.clone() for k, v in own.items()}
    for layer in LAYERS:
        weight = own[f'{layer}.weight']
        a, b = torch.randn(r, weight.shape[1], generator=g), torch.randn(weight.shape[0], r, generator=g) * 0.1
        state[f'{layer}.lora_A'], state[f'{layer}.lora_B'] = a, b
        want[f'{layer}.weight'] = weight + ((b.to(weight) @ a.to(weight)) * 2.0)
    for name in SAVED:
        state[name] = torch.randn(own[name].shape, generator=g)
        want[name] = state[name].to(own[name])
    return state, want


def folder(path, state, **settings):
    path.mkdir(exist_ok=True)
    torch.save(state, path / 'adapter_model.bin')
    (path / 'adapter_config.json').write_text(json.dumps({
        'r': 4, 'lora_alpha': 8, 'target_modules': ['key', 'receptance', 'value'], 'modules_to_save': ['ln', 'time'], **settings}))
    return str(path)


def same(m, want):
    own = m.state_dict()
    return own.keys() == want.keys() and all(torch.equal(own[k], want[k]) and own[k].dtype == want[k].dtype for k in want)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('settings', [{}, {'target_modules': None}, {'target_modules': ['att.key']}])
def test_every_tensor_of_an_adapter_is_merged(tmp_path, settings, dtype):
    """Where the LoRA goes is read off the file: with ``target_modules`` null in the settings none was merged, with a
    list that names a part of the layers only that part."""
    m = model(dtype)
    state, want = adapter(m)
    merged, config = load_and_merge_lora(m, folder(tmp_path, state, **settings))
    assert merged is m and same(m, want) and (config.r, config.scaling) == (4, 2.0)


def test_names_as_huggingface_peft_writes_them(tmp_path):
    m = model()
    state, want = adapter(m)
    theirs = {f'base_model.model.{k}' + ('.weight' if 'lora_' in k else ''): v for k, v in state.items()}
    load_and_merge_lora(m, folder(tmp_path, theirs))
    assert 'base_model.model.blocks.0.att.key.lora_A.weight' in theirs and same(m, want)


def without(state, name):
    return {k: v for k, v in state.items() if k != name}


@pytest.mark.parametrize('wrong, named', [
    (lambda s: {f'model.{k}': v for k, v in s.items()}, r'9 of its 9 tensors .*model\.blocks\.0\.att\.key\.lora_A'),
    (lambda s: {**s, 'blocks.7.att.key.lora_A': s['blocks.0.att.key.lora_A'], 'blocks.7.att.key.lora_B': s['blocks.0.att.key.lora_B']},
     r'2 of its 11 tensors .*blocks\.7\.att\.key\.lora_A, blocks\.7\.att\.key\.lora_B'),
    (lambda s: without(s, 'blocks.0.att.key.lora_B'), r'1 of its 8 tensors .*blocks\.0\.att\.key\.lora_A'),
    (lambda s: {**s, 'blocks.0.ln1.lora_A': s['blocks.0.att.key.lora_A'], 'blocks.0.ln1.lora_B': s['blocks.0.att.key.lora_B']},
     r'blocks\.0\.ln1\.lora_A'),                                                                    # not a linear layer
    (lambda s: {**s, 'blocks.0.att.key.lora_A': s['blocks.0.att.key.lora_A'][:, :-1]}, r'blocks\.0\.att\.key\.lora_A'),
    (lambda s: {**s, 'blocks.0.att.key.lora_B': s['blocks.0.att.key.lora_B'][:, :-1]}, r'blocks\.0\.att\.key\.lora_B'),
    (lambda s: {**s, 'blocks.0.ln9.weight': torch.ones(64)}, r'1 of its 10 tensors .*blocks\.0\.ln9\.weight'),
    (lambda s: {**s, 'ln_out.weight': torch.ones(3)}, r'ln_out\.weight'),
    (lambda s: {k: (v[:2] if k.endswith('lora_A') else v[:, :2] if k.endswith('lora_B') else v) for k, v in s.items()},
     r'rank \[2\], its settings say r=4'),
])
def test_an_adapter_that_does_not_fit_is_an_error_and_nothing_is_merged(tmp_path, wrong, named):
    m = model()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    state, _ = adapter(m)
    with pytest.raises(ValueError, match=named):
        load_and_merge_lora(m, folder(tmp_path, wrong(state)))
    assert same(m, before)


def test_an_adapter_of_lora_matrices_only_says_what_it_may_lack(tmp_path, capsys):
    """rwkvtune wrote such adapters before 2026-12-23, whatever was trained along with the LoRA."""
    m = model()
    state, want = adapter(m)
    load_and_merge_lora(m, folder(tmp_path, {k: v for k, v in state.items() if 'lora_' in k}))
    assert 'LoRA matrices only' in capsys.readouterr().out
    assert same(m, {**want, **{k: model().state_dict()[k] for k in SAVED}})
    load_and_merge_lora(model(), folder(tmp_path, state))
    assert 'LoRA matrices only' not in capsys.readouterr().out


def test_tensors_saved_with_an_adapter_leave_the_first_layer_norm_on(tmp_path):
    """They may be the embedding and LayerNorms other than the first: the model's own ``load_state_dict`` reads an embedding
    that is normalized already off such names, and stopped using the first LayerNorm."""
    m = model()
    x = torch.arange(12).view(1, 12)
    state = {k: v.clone() for k, v in m.state_dict().items() if k in ('emb.weight', 'blocks.0.ln1.weight', 'blocks.0.ln1.bias')}
    with torch.no_grad():
        before = m(x)
        load_and_merge_lora(m, folder(tmp_path, state))
        assert not m.blocks[0].skip_ln0 and isinstance(m.blocks[0].ln0, torch.nn.LayerNorm) and torch.equal(m(x), before)
