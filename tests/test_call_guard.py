"""Every function call of a reply can be run (rwkvserve.inference.call_guard, 2026-12-25), CPU.

- The grammar on whole calls: what is a call of the offered functions in any layout, and what is not;
- fuzz: a model that says anything (random logits) writes, once a call has begun, calls that parse, name an offered
  function, have its required arguments and no others, values of their types, and nothing after the end mark is touched;
- a call that is right already comes out token by token as the model wrote it, text outside of calls too;
- a model that wants a function nobody offered is let go on, unless it has to call one;
- where the guard begins: the mark, the beginning of a reply that stands in the prompt, after a think block;
- mask_rows is mask_logits row by row; Guards asks a ThinkGuard and a CallGuard one after the other.
The chat services with it: tests/test_tool_calls.py.

Run: PYTHONPATH=. python -m pytest tests/test_call_guard.py
"""
import json
import random
import re

import pytest
import torch

from rwkvserve.api.tools import prepare_tools
from rwkvserve.inference.call_guard import TEXT, CallGuard, CallSet, CallTokens, Guards, functions_of
from rwkvserve.inference.think_guard import ThinkGuard, ThinkTokens
from rwkvserve.inference.vision_reader import official_tokenizer

TOK = official_tokenizer()
TOKENS = CallTokens(TOK, [0, None])
V = 65536
OPEN, CLOSE = "<tool_call>", "</tool_call>"


def tool(name, required=None, defs=None, **properties):
    schema = {"type": "object", "properties": properties}
    if required is not None:
        schema["required"] = required
    if defs:
        schema["$defs"] = defs
    return {"type": "function", "function": {"name": name, "parameters": schema}}


TEXTS, WHOLE, REAL = {"type": "string"}, {"type": "integer"}, {"type": "number"}
TOOLS = [
    tool("click", ["px", "py"], px=WHOLE, py=WHOLE, button={"type": "string", "enum": ["left", "right", "middle"]}),
    tool("click_text", ["text"], text=TEXTS, exact={"type": "boolean"}),
    tool("写入", ["路径", "lines"], **{"路径": TEXTS, "lines": {"type": "array", "items": TEXTS}}),
    tool("plan", ["steps"], steps={"type": "array", "items": {"$ref": "#/$defs/step"}}, note={"type": ["string", "null"]},
         defs={"step": {"type": "object", "properties": {"do": TEXTS, "after": {"anyOf": [{"$ref": "#/$defs/step"}, {"type": "null"}]}},
                        "required": ["do"]}}),
    tool("screenshot"),
    tool("run", ["env"], env={"type": "object"}, code={"enum": [0, 1, "all"]}, at=REAL, extra={}),
]
OFFERED = prepare_tools([], TOOLS, "auto").functions
SCHEMA = {f["name"]: f for f in OFFERED}


def calls(offered=OFFERED, end=CLOSE):
    return CallSet(TOKENS, offered, end)


SET = calls()


def fits(value, schema, defs):
    """A small check of a value against a schema of these tests."""
    if "$ref" in schema:
        schema = defs[schema["$ref"].rsplit("/", 1)[-1]]
    if "anyOf" in schema:
        return any(fits(value, s, defs) for s in schema["anyOf"])
    if "enum" in schema:
        return value in schema["enum"] or isinstance(value, (int, float)) and any(isinstance(o, int) for o in schema["enum"])
    kinds = {"string": str, "integer": (int, float, str), "number": (int, float, str), "boolean": bool, "null": type(None),
             "array": list, "object": dict}
    types = schema.get("type", list(kinds))
    types = [types] if isinstance(types, str) else types
    if not any(isinstance(value, kinds[t]) and (t == "boolean" or not isinstance(value, bool)) for t in types):
        return False
    if isinstance(value, list) and "items" in schema:
        return all(fits(v, schema["items"], defs) for v in value)
    if isinstance(value, dict) and "properties" in schema:
        return right(value, schema["properties"], schema.get("required", []), defs)
    return True


def right(arguments, properties, required, defs):
    return set(required) <= set(arguments) <= set(properties) and all(
        fits(v, properties[k], defs) for k, v in arguments.items())


def right_call(call):
    f = SCHEMA[call["name"]]
    arguments = call.get("arguments", {})
    return set(call) <= {"name", "arguments"} and right(
        arguments, f["arguments"], f.get("required", list(f["arguments"])), f.get("$defs", {}))


def accepted(text, offered=SET):
    """Whether the grammar takes the whole text between the marks."""
    state = offered.grammar.begin()
    for b in text.encode():
        state = offered.grammar.step(state, b)
        if state is None:
            return False
    return state[-1] == ("tail", 0)


GOOD = [
    '{"name":"click","arguments":{"px":512,"py":88}}',
    '\n{"name": "click", "arguments": {"py": 88, "button": "left", "px": 0}}\n',
    '{\n  "name": "click",\n  "arguments": {\n    "px": -1.5e+3,\n    "py": "1,024"\n  }\n}',
    '{"name":"写入","arguments":{"路径":"/tmp/a \\"b\\" \\u4e2d.txt","lines":["一","","\\n"]}}',
    '{"name":"写入","arguments":{"lines":[],"路径":""}}',
    '{"name":"plan","arguments":{"steps":[{"do":"a","after":{"do":"b","after":null}}],"note":null}}',
    '{"name":"screenshot","arguments":{}}', '{"name":"screenshot"}',
    '{"name":"run","arguments":{"env":{"PATH":"/bin","n":[1,{"a":null}]},"code":"all","extra":[true,false,0.5]}}',
    '[{"name":"screenshot"}, {"name":"click_text","arguments":{"text":"OK","exact":true}}]',
]
BAD = [
    '{"name":"clicks","arguments":{}}', '{"name":"click","arguments":{"x":5,"py":1}}', '{"name":"click","arguments":{"px":5}}',
    '{"name":"click","arguments":{"px":5,"px":6,"py":1}}', '{"name":"click","arguments":{"px":05,"py":1}}',
    '{"name":"click","arguments":{"px":5,"py":1,"button":"up"}}', '{"name":"click","arguments":{"px":5,"py":true}}',
    '{"name":"click"}', '{"px":5,"py":1}', '{"name":"click_text","arguments":{"text":5}}', '{"name":"click_text","arguments":{"text":"a\nb"}}',
    '{"name":"click_text","arguments":{"text":"a"},}', '{"name":"click_text","arguments":{"text":"a",}}', '{"name":"click_text","arguments":"a"}',
    '{"name":"写入","arguments":{"路径":"a","lines":["a",]}}', '{"name":"plan","arguments":{"steps":[{"after":null}]}}',
    '{"name":"run","arguments":{"env":{},"code":"one"}}', '{\n\n"name":"screenshot"}', '[]', '[{"name":"screenshot"},]', '{"name":"screenshot"}}',
]


@pytest.mark.parametrize("text", GOOD)
def test_a_right_call_is_taken_in_any_layout(text):
    value = json.loads(text)
    assert all(right_call(c) for c in (value if isinstance(value, list) else [value]))   # the check of the fuzz agrees
    assert accepted(text)


@pytest.mark.parametrize("text", BAD)
def test_a_wrong_call_is_not(text):
    assert not accepted(text)


def write(guard, logits_of, n=600, stop=(0,)):
    out = []
    while len(out) < n:
        row = guard.mask_logits(logits_of(out))
        token = int(row.argmax())
        assert guard.update(token) is False
        out.append(token)
        if token in stop:
            break
    return out


def says(text, noise=0.0, seed=0):
    """A model that writes a text, or something else where another token has more noise."""
    ids, g = TOK.encode(text) + [0], torch.Generator().manual_seed(seed)

    def logits_of(out):
        row = torch.rand(V, generator=g) * noise
        row[ids[len(out)] if len(out) < len(ids) else 0] += 1
        return row
    return logits_of


def babble(seed):
    """A model that knows nothing but likes to come to an end: random logits, a little more for what closes things."""
    g = torch.Generator().manual_seed(seed)
    likes = torch.zeros(V)
    for t, piece in TOK.idx2token.items():
        if len(piece) < 3 and any(b in b'"}],:' for b in piece):
            likes[t] = 0.9
    return lambda out: torch.rand(V, generator=g) + likes


def whole(ids):
    return b"".join(TOK.idx2token.get(t, b"") for t in ids).decode("utf-8", "replace")


@pytest.mark.parametrize("seed", range(60))
def test_whatever_the_model_says_the_call_can_be_run(seed):
    text = whole(write(CallGuard(SET, OPEN, begun=f"{OPEN}\n{{", must=True), babble(seed)))
    body = "{" + text.split(CLOSE)[0].split("\0")[0]
    value = json.loads(body)                             # whole JSON, and strict: no line break inside a string
    assert right_call(value), value


def test_the_fuzz_reaches_every_function_and_optional_arguments():
    seen, more = set(), set()
    for seed in range(40):
        value = json.loads("{" + whole(write(CallGuard(SET, OPEN, begun=f"{OPEN}\n{{", must=True), babble(seed))).split(CLOSE)[0].split("\0")[0])
        seen.add(value["name"])
        more |= set(value.get("arguments", {}))
    assert len(seen) >= 5 and {"button", "exact"} & more


@pytest.mark.parametrize("text", [f"Sure.\n{OPEN}\n{c}\n{CLOSE}\nDone: {{not json" for c in GOOD])
def test_a_right_reply_stays_as_it_is(text):
    ids = TOK.encode(text) + [0]
    assert write(CallGuard(SET, OPEN), says(text, noise=0.5)) == ids


@pytest.mark.parametrize("text", ['{"name": "clicks", "arguments": {"x": 1}} is no call', f"the {OPEN} tag", f"{OPEN}{OPEN} twice",
                                  '```json\n{"name": "Alice"}\n```'])
def test_text_is_left_alone(text):
    guard = CallGuard(SET, OPEN)
    for t in TOK.encode(text):
        row = torch.rand(V)
        assert guard.mask_logits(row) is row
        guard.update(t)
    assert guard.state == TEXT


@pytest.mark.parametrize("name", ["translate_text", "clicks", "screen_shot", "写"])
def test_a_function_that_is_not_there_is_not_turned_into_another(name):
    """12-25, the 1.5B model on "tell me a joke" with functions for the screen: it wrote a call of generate_joke. Forced into an
    offered name it clicked at (100, 100) and typed; with functions for the office it sent an e-mail to user@example.com."""
    text = f'{OPEN}\n{{"name":"{name}","arguments":{{"text":"a"}}}}\n{CLOSE}\nAnd {OPEN}\n{{"name":"screenshot"}}\n{CLOSE}'
    ids = TOK.encode(text) + [0]
    assert write(CallGuard(SET, OPEN), says(text, noise=0.5)) == ids
    head = f'{OPEN}\n{{"name":"'
    forced = whole(write(CallGuard(SET, OPEN, begun=head, must=True), says(text[len(head):], noise=0.5), n=60))
    assert any((head + forced).startswith(f'{head}{n}"') for n in SCHEMA)


def test_a_second_call_is_free_again():
    """must is for the first call: that is the one the client asked for."""
    first = '{"name":"screenshot"}'
    guard = CallGuard(SET, OPEN, begun=f"{OPEN}{first}{CLOSE}", must=True)
    assert guard.must is False
    guard = CallGuard(SET, OPEN, begun=f"{OPEN}{first}", must=True)
    assert guard.must is True


def test_only_offered_names_can_go_on():
    def may(begun, *pieces):
        row = CallGuard(SET, OPEN, begun=OPEN + begun, must=True).mask_logits(torch.zeros(V))
        return [bool(row[TOK.token2idx[p.encode()]] == 0) for p in pieces]
    assert may('{"name":"click', 's', '"', '_', '",', '"}') == [False, True, True, True, False]
    assert may('{"name":"click","arguments":{"', 'x', 'p', 'button', 'name') == [False, True, True, False]
    assert may('{"name":"click","arguments":{"px":5', '}', ',', '6', '.', '"') == [False, True, True, True, False]
    assert may('{"name":"click","arguments":{"px":5,"py":6', '}', '}}', ',') == [True, True, True]
    assert may('{"name":"click","arguments":{"px":5,"py":6,"button":"', 'left', 'up', 'l', '"') == [True, False, True, False]
    assert may('{"name":"click_text","arguments":{"text":"a', '"', '"}', '"}}', '",', '\n', 'x') == [True, True, True, True, False, True]
    assert may('{"name":"click_text","arguments":{"exact":', 'true', 'false', 'null', '"', '1') == [True, True, False, False, False]


def test_a_model_that_wants_to_stop_in_the_middle_ends_the_call_first():
    begun = '{"name":"click","arguments":{"px":512'
    for seed in range(12):
        say = babble(seed)

        def logits_of(out):
            row = say(out)
            row[0] = 9
            return row
        out = write(CallGuard(SET, OPEN, begun=f"{OPEN}\n{begun}"), logits_of)
        assert out[-1] == 0 and right_call(json.loads(begun + whole(out[:-1]).split(CLOSE)[0]))


def test_what_the_prompt_has_begun():
    forced = prepare_tools([], TOOLS, "required")
    assert CallGuard(SET, OPEN, begun=forced.opener).state[-1][0] == "name"
    one = prepare_tools([], TOOLS, {"type": "function", "function": {"name": "click"}}, "json")
    guard = CallGuard(calls(one.functions, "```"), "```json", begun=one.opener)
    assert guard.state[-1][:3] == ("call", 5, len('"arguments'))
    text = whole(write(guard, says('":{"px":1,"py":2}}\n```')))
    assert json.loads('{"name":"click","arguments' + text.split("```")[0]) == {"name": "click", "arguments": {"px": 1, "py": 2}}


def test_calls_in_a_think_block_are_left_alone():
    quote = f'I could write {OPEN}{{"name":"nothing"'
    guard = CallGuard(SET, OPEN, thinking=True)
    for t in TOK.encode(quote):
        guard.update(t)
    assert guard.state == TEXT
    for t in TOK.encode(f'</think>\n{OPEN}\n{{"name":"'):
        guard.update(t)
    assert guard.state[-1] == ("name", b"")


def test_a_think_guard_and_a_call_guard_on_one_reply():
    forced = prepare_tools([], TOOLS, "required")
    think = ThinkTokens(TOK, ["\n\n"], [0])
    guards = Guards(ThinkGuard(think, None, TOK.encode("\n" + forced.opener)), CallGuard(SET, OPEN, thinking=True, must=True))
    out = whole(write(guards, says("Hm, a click.", noise=0.01), n=300))
    assert out.startswith(f"Hm, a click.</think>\n{forced.opener}")
    assert right_call(json.loads(out.split(OPEN)[1].split(CLOSE)[0].split("\0")[0]))


def test_rows_are_masked_as_one_by_one():
    begun = ["", f"{OPEN}\n{{\"name\":\"", f"{OPEN}\n{{\"name\":\"click\",\"arguments\":{{\"px\":1", f"{OPEN}{{\"name\":\"click_text\",\"arguments\":{{\"text\":\"a",
             f"{OPEN}{{\"name\":\"click_text\",\"arguments\":{{\"text\":\"a\\", f"{OPEN}{{\"name\":\"screenshot\"}}", f"{OPEN}\n{{\"name\":\""]
    guards = [CallGuard(SET, OPEN, begun=b, must=n % 2 == 1) for n, b in enumerate(begun)]
    logits = torch.rand(9, V)
    rows = [8, 0, 3, 4, 5, 7, 1]
    expected = logits.clone()
    for g, r in zip(guards, rows):
        expected[r] = g.mask_logits(logits[r])
    got, chained = logits.clone(), logits.clone()
    CallGuard.mask_rows(guards, got, rows)
    Guards.mask_rows([Guards(g) for g in guards], chained, rows)
    assert torch.equal(got, expected) and torch.equal(chained, expected)
    assert torch.equal(got[[2, 6, 8]], logits[[2, 6, 8]]) and torch.isinf(got[5]).sum() > 60000


def test_the_reply_may_end_only_after_the_call():
    inside, after = (CallGuard(SET, OPEN, begun=f"{OPEN}{b}", must=True).mask_logits(torch.zeros(V)) for b in ('{"name":"scr', '{"name":"screenshot"}'))
    assert torch.isinf(inside[0]) and after[0] == 0 and after[TOK.encode("\n\n")[0]] == 0


BLANKS = (b" ", b"\n", b"\t", b"    ", b"\n    ")


@pytest.mark.parametrize("best", range(len(BLANKS)))
def test_white_space_comes_to_an_end(best):
    """A model that wants none of what may come would rather write blanks: 40 at most in a row, no empty line."""
    def logits_of(out):
        row = torch.rand(V)
        for k, piece in enumerate(BLANKS):
            row[TOK.token2idx[piece]] = 5 + (k == best) + k / 10      # no two alike: which of equals wins is chance
        return row
    out = whole(write(CallGuard(SET, OPEN, begun=f'{OPEN}{{"name":"click","arguments'), logits_of, n=140))
    call = re.sub(r'"(?:[^"\\]|\\.)*("|$)', '""', '"' + out.split(CLOSE)[0])      # not the blanks inside of a string, and not what follows
    runs = [len(x) for x in re.findall(r"\s+", call)]
    assert ":" in call and "{" in call and not re.search(r"\n\s*\n", call)
    assert 37 <= max(runs) <= 40


def test_a_schema_that_is_not_understood_restricts_nothing():
    made = functions_of([{"name": "f", "arguments": {"a": True, "b": {"type": "tuple"}, "c": {"oneOf": [TEXTS, WHOLE]}, "d": {"$ref": "#/nowhere"}}}])
    assert all(len(n.kinds) == 6 for n in made[b"f"].keys.values())


def test_random_layouts_of_right_calls_are_taken():
    r = random.Random(5)
    for _ in range(200):
        value = json.loads(r.choice(GOOD))
        text = json.dumps(value, ensure_ascii=r.random() < 0.3, indent=r.choice([None, 0, 1, 2, "\t"]), separators=r.choice([None, (",", ":"), (" , ", " : ")]))
        assert accepted(text) or r"\u" in text.split('"arguments"')[0] or "\\u8def" in text, text
