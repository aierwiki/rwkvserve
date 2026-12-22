"""A reply asked to think always gets an answer (rwkvserve.inference.think_guard, 2026-12-22), CPU.

- ThinkTokens: the ids that end a turn, for single-token and multi-token stop strings, a token table of any size;
- ThinkGuard on made-up logits: a greedy reply is the unguarded one up to its ending, and to its end when it closes its
  block itself; an ending inside the block becomes the tag, then the answer; the budget; a tag the model has begun;
- mask_rows: a batch of replies is masked as its rows are one by one, with the device operations of one;
- the chat service: any service whose prompt opens the block gets a guard per sequence, others none; the request field.
The API end to end, streaming included: tests/test_vision_reader_serving.py (thinking mode).

Run: PYTHONPATH=. python -m pytest tests/test_think_guard.py
"""
import random
from types import SimpleNamespace

import pytest
import torch

from rwkvserve.api.async_serving_chat import AsyncChatCompletionService, PreparedPrompt
from rwkvserve.inference.think_guard import ThinkGuard, ThinkTokens


class Tok:
    """A small tokenizer with a byte table; the tag takes three tokens, as in the RWKV vocabulary."""
    eos_token_id = 0
    pieces = ["", "a", "b", " ", "\n", "\n\n", "\n\n\n", "x\n\n", "</", "think", ">", "#", "END", "# ", "<", "END."]

    def __init__(self):
        self.idx2token = {i: p.encode() for i, p in enumerate(self.pieces)}

    def encode(self, text):
        out = []
        while text:
            i = max((i for i, p in enumerate(self.pieces) if p and text.startswith(p)), key=lambda i: len(self.pieces[i]))
            out.append(i)
            text = text[len(self.pieces[i]):]
        return out

    def text(self, ids):
        return "".join(self.pieces[i] for i in ids)


TOK = Tok()
A, B, NL, NN, SLASH, THINK, GT = (TOK.pieces.index(p) for p in ("a", "b", "\n", "\n\n", "</", "think", ">"))
TAG = [SLASH, THINK, GT]


def tokens(stop=("\n\n",), ids=(0,)):
    return ThinkTokens(TOK, stop, ids)


def decode(logits_of, guard=None, n=40, stop=b"\n\n"):
    """Greedy decoding as the engine does it: logits_of(tokens so far) -> [V]; ends on token 0 or the stop string."""
    out = []
    while len(out) < n:
        row = logits_of(out)
        if guard is not None:
            row = guard.mask_logits(row)
        token = int(row.argmax())
        if guard is not None:
            assert guard.update(token) is False
        out.append(token)
        if token == 0 or stop in b"".join(TOK.idx2token[t] for t in out):
            break
    return out


def script(*ids):
    """A model that says ids one after the other, with a little noise on the other tokens."""
    def logits_of(out):
        g = torch.Generator().manual_seed(len(out))
        row = torch.rand(len(TOK.pieces), generator=g)
        row[ids[len(out)] if len(out) < len(ids) else 0] = 5.0
        return row
    return logits_of


def test_endings():
    t = tokens()
    names = lambda tail: {TOK.pieces[i] for i in t.endings(tail, "cpu").tolist()}   # noqa: E731
    whole = {"", "\n\n", "\n\n\n", "x\n\n"}
    assert names(b"a") == names(b"") == whole and names(b"a\n") == whole | {"\n"}
    assert t.close == TAG and t.endings(b"b", "cpu") is t.endings(b"a", "cpu")
    bare = {TOK.pieces[i] for i in t.endings(b"a", "cpu", bare=True).tolist()}
    assert bare == {"", "\n\n", "\n\n\n"}        # "x\n\n" says something before it ends the turn
    t = tokens(stop=["#END", ""], ids=[0, None])   # a stop string over two tokens; None: a tokenizer without eos
    names = lambda tail: {TOK.pieces[i] for i in t.endings(tail, "cpu").tolist()}   # noqa: E731
    assert names(b"a") == {""} and names(b"a#") == {"", "END", "END."}


def test_a_reply_that_closes_its_block_is_unchanged():
    ids = [A, NL, B, *TAG, B, A, NN]
    guard = ThinkGuard(tokens())
    assert decode(script(*ids), guard) == decode(script(*ids)) == ids
    assert guard.closed_by == "model" and guard.thinking_tokens == 3
    row = torch.rand(len(TOK.pieces))
    assert guard.mask_logits(row) is row   # nothing is touched once the answer has begun


@pytest.mark.parametrize("ending", [NN, 0, TOK.pieces.index("x\n\n")])
def test_an_ending_inside_the_block_becomes_the_tag(ending):
    guard = ThinkGuard(tokens())
    got = decode(script(A, B, ending, THINK, GT, A, NN), guard)   # after the tag the script goes on: "a", the end
    assert got == [A, B, *TAG, A, NN]
    assert guard.closed_by == "guard" and guard.thinking_tokens == 2


def test_an_ending_over_two_tokens():
    guard = ThinkGuard(tokens())
    assert decode(script(A, NL, NL, B, B, B, 0), guard) == [A, NL, *TAG, B, 0]


def test_the_answer_is_never_empty():
    """A model that has said it all in the block and would stop right after the tag goes on with its next best token;
    white space is no answer, whoever closed the block. After the first word the turn ends when the model ends it."""
    def says(rest):   # after the tag: rest, each step's first choice; B is always the second one
        def logits_of(out):
            row = torch.zeros(len(TOK.pieces))
            row[B] = 1.0
            k = next((k + 3 for k in range(len(out)) if out[k:k + 3] == TAG), None)
            row[NN if k is None and len(out) == 1 else A if k is None else rest[min(len(out) - k, len(rest) - 1)]] = 5.0
            return row
        return logits_of
    for rest, want in (([NN], [B, NN]), ([0], [B, 0]), ([NL, NN, NN], [NL, B, NN]), ([NL, NL, 0], [NL, B, 0]),
                       ([A, NN], [A, NN])):
        guard = ThinkGuard(tokens())
        assert decode(says(rest), guard) == [A, *TAG, *want] and guard.closed_by == "guard", rest
    guard = ThinkGuard(tokens())
    assert decode(script(A, *TAG, NN, NN), guard)[:4] == [A, *TAG] and guard.closed_by == "model" and guard.answered


def test_the_beginning_of_a_stop_string_is_no_answer():
    guard = ThinkGuard(tokens(stop=["#END"]))
    HASH, END = TOK.pieces.index("#"), TOK.pieces.index("END")
    for token in (A, *TAG, HASH):
        guard.mask_logits(torch.zeros(len(TOK.pieces)))
        guard.update(token)
    assert guard.closed_by == "model" and not guard.answered
    row = guard.mask_logits(torch.zeros(len(TOK.pieces)))
    assert row[END] == float("-inf") and row[0] == float("-inf") and row[A] == 0
    guard.update(A)                            # "#a": now it is one
    assert guard.answered


def test_unguarded_up_to_the_ending_on_random_models():
    """Random logits per step: the guarded greedy reply is the plain one up to the plain one's ending or tag."""
    rng, closed = random.Random(0), {"model": 0, "guard": 0}
    for seed in range(300):
        boost = rng.choice([0.0, 0.5])

        def logits_of(out, seed=seed):
            g = torch.Generator().manual_seed(1000 * seed + len(out))
            row = torch.randn(len(TOK.pieces), generator=g)
            for want, after in zip(TAG[1:], TAG):     # the tag, once begun, is mostly finished
                if out and out[-1] == after:
                    row[want] += 6
            row[SLASH] += boost
            return row
        plain, guard = decode(logits_of), ThinkGuard(tokens())
        got = decode(logits_of, guard)
        text = TOK.text(plain)
        if "</think>" in text:
            assert guard.closed_by == "model"
            if text.split("</think>", 1)[1].strip():
                assert got == plain
            else:                # it would have ended without an answer: the same up to that ending
                assert got[:len(plain) - 1] == plain[:-1] and TOK.text(got).split("</think>", 1)[1].strip()
                closed["empty"] = closed.get("empty", 0) + 1
        elif text.endswith("\n\n") or "\n\n" in text or plain[-1] == 0:
            k = len(plain) - 1
            assert got[:k] == plain[:k] and got[k:k + 3] == TAG and guard.closed_by == "guard"
        closed[guard.closed_by or "guard"] += 1
    assert min(closed.values()) > 5


def test_budget():
    think = script(*[A] * 30)
    for budget in (0, 1, 7):
        guard = ThinkGuard(tokens(), budget)
        got = decode(think, guard, n=12)
        assert got[:budget + 3] == [A] * budget + TAG and got[budget + 3] == A
        assert guard.closed_by == "budget" and guard.thinking_tokens == budget
    guard = ThinkGuard(tokens(), 3)            # the model has just begun the tag when the budget runs out
    assert decode(script(A, A, SLASH, B, B, B, 0), guard) == [A, A, *TAG, B, 0]
    guard = ThinkGuard(tokens(), 20)           # not reached: the reply of no budget
    assert decode(script(A, *TAG, B, 0), guard) == [A, *TAG, B, 0] and guard.closed_by == "model"


@pytest.mark.parametrize("stops", [("\n\n",), ("\n\n", "#END")])
def test_a_batch_is_masked_as_its_rows_are(stops):
    """mask_rows against mask_logits on random replies in one batch: thinking, with a stop string or the tag begun, out
    of budget, in the tag, closed, answered, and rows without a guard; same logits bit for bit, same guards after."""
    t, plain_rows, seen = tokens(stops), 0, set()
    for seed in range(60):
        rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
        n = rng.randint(1, 9)
        budgets = [rng.choice([None, None, 0, 3]) for _ in range(n)]
        rows = sorted(rng.sample(range(n), rng.choice([n, rng.randint(1, n)])))
        one, many = ([ThinkGuard(t, b) for b in budgets] for _ in range(2))
        for step in range(12):
            logits = torch.randn(n, len(TOK.pieces), generator=g)
            logits[:, TAG] += rng.choice([0.0, 2.0])
            want, got = logits.clone(), logits.clone()
            for i in rows:
                want[i] = one[i].mask_logits(want[i])
            ThinkGuard.mask_rows([many[i] for i in rows], got, rows)
            assert torch.equal(got, want)
            plain_rows += n - len(rows)
            for i in rows:
                token = int(want[i].argmax())
                one[i].update(token), many[i].update(token)
                assert (one[i].closed_by, one[i].answered, one[i]._forced, one[i]._tail, one[i].thinking_tokens) == \
                       (many[i].closed_by, many[i].answered, many[i]._forced, many[i]._tail, many[i].thinking_tokens)
                seen.add((one[i].closed_by, one[i].answered))
    assert plain_rows and seen >= {(None, False), ("model", True), ("guard", True), ("budget", True), ("guard", False)}


def test_a_batch_of_thinking_replies_costs_what_one_does():
    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            Count.n += 1
            return func(*args, **(kwargs or {}))
    t, cost = tokens(), []
    for n in (1, 32):
        guards, logits = [ThinkGuard(t) for _ in range(n)], torch.rand(n, len(TOK.pieces))
        ThinkGuard.mask_rows(guards, logits.clone(), range(n))   # the ids are made once
        Count.n = 0
        with Count():
            ThinkGuard.mask_rows(guards, logits, list(range(n)))
        cost.append(Count.n)
    assert cost[0] == cost[1] < 12


def test_a_slash_of_its_own_is_not_forced_on():
    """"</" in the thinking (HTML, say) that the model chose itself is followed by what the model says."""
    guard = ThinkGuard(tokens())
    ids = [SLASH, B, GT, A, *TAG, B, NN]
    assert decode(script(*ids), guard) == ids and guard.closed_by == "model"


def test_sampling_can_never_end_inside_the_block():
    torch.manual_seed(0)
    for _ in range(50):
        guard, out = ThinkGuard(tokens()), []
        while guard.closed_by is None and len(out) < 200:
            row = torch.zeros(len(TOK.pieces))
            row[NN] = 3.0
            token = int(torch.multinomial(guard.mask_logits(row).softmax(-1), 1))
            guard.update(token)
            out.append(token)
        assert "\n\n" not in TOK.text(out) and 0 not in out and TOK.text(out).endswith("</think>")


def test_the_engine_masks_by_class():
    """Enforcers with mask_rows get all of their rows in one call, others one row at a time; finished ones none."""
    from rwkvserve.engine.core import RWKVEngine

    class Row:
        def mask_logits(self, logits):
            return logits + 1

    class Rows:
        calls = []

        @staticmethod
        def mask_rows(enforcers, logits, rows):
            Rows.calls.append((len(enforcers), list(rows)))
            logits[rows] -= 1
    seq = lambda e, done=False: SimpleNamespace(enforcer=e, enforcer_finished=done)   # noqa: E731
    logits = torch.zeros(6, 3)
    RWKVEngine._mask_logits([seq(Rows()), seq(None), seq(Row()), seq(Rows()), seq(Rows(), True), seq(Row())], logits)
    assert logits[:, 0].tolist() == [-1, 0, 1, -1, 0, 1] and Rows.calls == [(2, [0, 3])]


class Service(AsyncChatCompletionService):
    def __init__(self, tokenizer=TOK):
        self.tokenizer, self._think_tokens = tokenizer, {}


def request(**kw):
    return SimpleNamespace(model_extra=kw.pop("model_extra", None), extra_body=kw.pop("extra_body", None), **kw)


def test_the_service_guards_what_opens_the_block():
    """Any service: its own stops, its tokenizer's end of text; nothing for a prompt without an open block."""
    s = Service()
    direct = PreparedPrompt(prompt=[A], prompt_tokens=1, extra_stop=["#END"])
    assert s._think_guard(request(), direct) is None
    opened = PreparedPrompt(prompt=[A], prompt_tokens=1, extra_stop=["#END"], stop_token_ids=[B], reasoning_prefix="<think>")
    make = s._think_guard(request(), opened)
    one, two = make(), make()
    assert one is not two and one.tokens is two.tokens and one.budget is None
    assert one.tokens.always == {0, B} and set(one.tokens.after) == {b"#", b"#E", b"#EN"}
    assert s._think_guard(request(), opened)().tokens is one.tokens   # computed once
    assert s._think_guard(request(model_extra={"thinking_budget": 5}), opened)().budget == 5
    assert s._think_guard(request(extra_body={"thinking_budget": 0}), opened)().budget == 0
    assert s._think_guard(request(model_extra={"thinking_budget": None}), opened)().budget is None
    for bad in (-1, "5", 1.5, True):
        with pytest.raises(ValueError, match="thinking_budget"):
            s._think_guard(request(model_extra={"thinking_budget": bad}), opened)
    assert Service(SimpleNamespace(eos_token_id=0))._think_guard(request(), opened) is None   # no byte table


def test_the_rwkv_vocabulary():
    from rwkvtune.vision.reader.train import official_tokenizer
    tok = official_tokenizer()
    t = ThinkTokens(tok, ["\n\n"], [0])
    assert b"".join(tok.idx2token[i] for i in t.close) == b"</think>" and len(t.close) == 3
    assert {0, 261} <= t.always and all(i == 0 or b"\n\n" in tok.idx2token[i] for i in t.always)
    assert all(tok.idx2token[i].startswith(b"\n") for i in t.after[b"\n"]) and 11 in t.after[b"\n"]
