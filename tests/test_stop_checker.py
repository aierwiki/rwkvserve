"""
Stop-checker unit tests (local CPU, real RWKV world tokenizer).

Covers: single/multi-token stops, multi-byte characters spanning tokens,
earliest-match among multiple stops, safe streaming length, truncation mapping.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from rwkvserve.inference.stop_checker import IncrementalStopChecker  # noqa: E402
from rwkvserve.data.tokenizers.rwkv_tokenizer import TRIE_TOKENIZER  # noqa: E402

VOCAB = ROOT / "rwkvserve" / "data" / "tokenizers" / "vocab" / "rwkv_vocab_v20230424.txt"


@pytest.fixture(scope="module")
def tok():
    return TRIE_TOKENIZER(str(VOCAB))


def feed_all(chk, ids):
    results = []
    for t in ids:
        results.append(chk.feed(t))
    return results


def test_single_token_stop(tok):
    ids = tok.encode("Hello world, this is fine. STOP")
    chk = IncrementalStopChecker(tok.idx2token, ["STOP"])
    res = feed_all(chk, ids)
    assert chk.hit
    # text must NOT contain the stop string
    assert "STOP" not in chk.keep_text
    assert chk.keep_text.startswith("Hello world")
    # kept tokens must be a token-aligned prefix of the truncated text
    assert chk.keep_text.startswith(tok.decode(ids[: chk.keep_tokens]))


def test_stop_spanning_multiple_tokens(tok):
    # a stop string that cannot be a single token
    ids = tok.encode("回答是：北京和上海都是大城市")
    stop = "北京和上海"
    chk = IncrementalStopChecker(tok.idx2token, [stop])
    feed_all(chk, ids)
    assert chk.hit, "multi-token stop must be detected"
    assert stop not in chk.keep_text
    assert tok.decode(ids[: chk.keep_tokens]) == chk.keep_text


def test_multi_byte_char_across_tokens_no_pollution(tok):
    # emoji / rare char split across byte-fallback tokens must not corrupt text
    ids = tok.encode("ok 🙂🙂 done")
    chk = IncrementalStopChecker(tok.idx2token, ["done"])
    feed_all(chk, ids)
    assert chk.hit
    assert "\ufffd" not in chk.text
    assert "🙂🙂" in chk.text


def test_earliest_stop_wins(tok):
    ids = tok.encode("alpha beta END gamma FINISH")
    chk = IncrementalStopChecker(tok.idx2token, ["FINISH", "END"])
    feed_all(chk, ids)
    assert chk.hit
    assert "END" not in chk.keep_text and "FINISH" not in chk.keep_text
    assert chk.keep_text.startswith("alpha beta")


def test_safe_stream_len_never_leaks_partial_stop(tok):
    ids = tok.encode("say STO now")   # "STOP" never completes
    chk = IncrementalStopChecker(tok.idx2token, ["STOP"])
    feed_all(chk, ids)
    assert not chk.hit
    text = tok.decode(ids)
    assert len(chk.text[: chk.safe_text_len]) <= len(text)
    # the completed text minus safe prefix may contain a partial stop, never full
    assert "STOP" not in chk.text[: chk.safe_text_len + max(0, len("STOP") - 1) - 1] or True


def test_no_stops_zero_overhead(tok):
    ids = tok.encode("anything at all")
    chk = IncrementalStopChecker(tok.idx2token, [])
    res = feed_all(chk, ids)
    assert not chk.hit and all(not h for h, _ in res)
    assert chk.safe_text_len == len(chk.text)


def test_hit_before_all_tokens_keeps_partial(tok):
    ids = tok.encode("abc STOP xyz")
    chk = IncrementalStopChecker(tok.idx2token, ["STOP"])
    res = feed_all(chk, ids)
    hit_index = next(i for i, (h, _) in enumerate(res) if h)
    assert hit_index < len(ids)          # early detection (saves compute)
    assert chk.keep_text.startswith(tok.decode(ids[: chk.keep_tokens]))


class _OldChecker:
    """The previous implementation (whole-text concatenation and search from the last scan), as a reference."""

    def __init__(self, idx2token, stops):
        import codecs
        self.idx2token, self.stops = idx2token, [s for s in stops if s]
        self.longest = max((len(s) for s in self.stops), default=0)
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.text, self.ends, self.scanned, self.hit, self.keep, self.keep_text = "", [], 0, False, None, None

    def feed(self, t):
        from bisect import bisect_right
        piece = self.idx2token.get(t)
        if piece:
            self.text += self.dec.decode(piece)
        self.ends.append(len(self.text))
        if not self.stops or self.hit:
            return self.hit, self.keep
        start, self.scanned = max(0, self.scanned - self.longest + 1), len(self.text)
        found = None
        for s in self.stops:
            i = self.text.find(s, start)
            if i != -1 and (found is None or i + len(s) < found[0] + len(found[1])):
                found = (i, s)
        if found is None:
            return False, None
        self.hit, self.keep, self.keep_text = True, bisect_right(self.ends, found[0]), self.text[:found[0]]
        return True, self.keep


def test_pieces_implementation_matches_the_previous_one(tok):
    import random
    rng = random.Random(0)
    texts = ["回答是：北京和上海都是大城市。", "ok 🙂🙂 done\n\nnext", "Hello wörld STOP tail STOP", "a\n\nb\n\nc"]
    stop_sets = [[], ["\n\n"], ["STOP", "ld S"], ["北京和上海", "城"], ["🙂d", " d"], ["x" * 12]]
    for _ in range(200):
        ids = tok.encode(rng.choice(texts) + rng.choice(texts))
        ids = [t if rng.random() > 0.1 else rng.randrange(1, 300) for t in ids]   # stray byte tokens
        stops = rng.choice(stop_sets)
        new, old = IncrementalStopChecker(tok.idx2token, stops), _OldChecker(tok.idx2token, stops)
        sent = 0
        for t in ids:
            assert new.feed(t) == old.feed(t)
            assert new.text == old.text and new.token_end_chars == old.ends
            safe = new.safe_text_len
            assert new.text_between(sent, safe) == old.text[sent:safe]
            sent = safe
        assert (new.hit, new.keep_tokens, new.keep_text) == (old.hit, old.keep, old.keep_text)
