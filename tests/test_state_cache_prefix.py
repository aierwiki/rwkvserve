"""``StateCache.store_prefix``: the state after the beginning of a prompt, kept without logits (2026-12-24), CPU, tiny RWKV-7.

A caller that prefills a prompt in parts knows where the part that later prompts repeat ends (the vision reader's chat: a
question that re-reads earlier images). Such an entry serves every prompt that starts with it and goes on; a prompt that
is exactly it needs the logits after its last token and runs from a shorter entry, or from the start."""
import pytest
import torch

from rwkvserve.inference.state_cache import CacheConfig, CacheLevel, StateCache

from test_vision_reader_serving import load_official, official_state_dict

TOKENS = [5, 9, 13, 21, 34, 55, 89]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return load_official(official_state_dict(0), tmp_path_factory.mktemp("prefix"), "prefix")


def cache_of(model, level=CacheLevel.PREFIX, **kw):
    return StateCache(model, CacheConfig(cache_level=level, max_cache_memory_gb=0.5, cache_first_message=False, **kw))


def run(model, tokens, state=None):
    with torch.no_grad():
        logits, state = model.forward_with_state(torch.tensor([tokens]), state)
    return logits[0, -1].float(), [{k: v[0] if v.shape[0] == 1 else v for k, v in layer.items()} for layer in state], state


def same(a, b):
    return all(torch.equal(x[k], y[k]) for x, y in zip(a, b) for k in x)


def test_a_prompt_goes_on_from_a_stored_prefix(model):
    cache = cache_of(model)
    whole, _, _ = run(model, TOKENS)
    _, _, state = run(model, TOKENS[:4])
    cache.store_prefix(TOKENS[:4], state)
    n, cached, output = cache.lookup(TOKENS)
    assert n == 4 and same(cached, state) and output is None and cached[0].keys() == state[0].keys()
    assert torch.allclose(run(model, TOKENS[4:], cached)[0], whole, atol=1e-5)
    # a copy: the caller may go on with its own state
    for layer in state:
        for v in layer.values():
            v.zero_()
    assert not same(cache.lookup(TOKENS)[1], state)
    stats = cache.stats.to_dict()
    assert stats["checkpoints"]["prefix"] == stats["entry_count"] == 1 and stats["prefix_hits"] == 2


def test_a_prompt_that_is_the_prefix_does_not_use_it(model):
    cache = cache_of(model)
    logits2, _, state2 = run(model, TOKENS[:2])
    logits4, _, state4 = run(model, TOKENS[:4])
    cache.store_prefix(TOKENS[:4], state4)
    assert cache.lookup(TOKENS[:4]) == (0, None, None)      # it has no logits for the next token
    cache.create_checkpoints(TOKENS[:2], [], state2, logits2)
    n, cached, output = cache.lookup(TOKENS[:4])            # the longest one before it
    assert n == 2 and same(cached, state2) and torch.equal(output, logits2)
    # the engine's entry for the whole prompt takes its place, and is not replaced by one without logits
    cache.create_checkpoints(TOKENS[:4], [], state4, logits4)
    cache.store_prefix(TOKENS[:4], state2)
    n, cached, output = cache.lookup(TOKENS[:4])
    assert n == 4 and same(cached, state4) and torch.equal(output, logits4)
    assert len(cache.index) == 2


@pytest.mark.parametrize("level", [CacheLevel.NONE, CacheLevel.EXACT])
def test_nothing_is_stored_where_prefixes_are_not_looked_up(model, level):
    cache = cache_of(model, level)
    cache.store_prefix(TOKENS[:4], run(model, TOKENS[:4])[2])
    assert len(cache.index) == 0 and cache.lookup(TOKENS)[0] == 0


def test_eviction_counts_it(model):
    cache = cache_of(model, max_cache_entries=2)
    for n in (2, 3, 4, 5):
        cache.store_prefix(TOKENS[:n], run(model, TOKENS[:n])[2])
    cache._maybe_evict()
    assert len(cache.index) == 2 == cache.stats.prefix_entries and cache.lookup(TOKENS)[0] == 5
    assert cache.index.total_memory_bytes == sum(e.memory_bytes for e in cache.index.get_all_entries())
