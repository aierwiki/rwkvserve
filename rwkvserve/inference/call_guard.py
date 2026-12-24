"""
Every call of an offered function that a reply makes can be run: whole JSON, that function's arguments.

A model often knows which function it needs and what to say, and still writes ``x`` where the argument is called ``px``,
leaves a required argument out, or ends its turn inside the JSON. A client can do nothing with such a call. ``CallGuard``
follows the reply and, from where a call begins to where it ends, lets only those tokens come that can still lead to a
call that can be run::

    <tool_call>
    {"name":"click","arguments":{"px":512,"py":88}}
    </tool_call>

Which function is called is the model's to say. When it writes a name that is not offered, the guard lets go of that
call, and it is text, as without a guard: a call that does nothing is better than another function, an e-mail nobody asked
for. (Small models do that a lot. RWKV-7 G1m 1.5B, asked for a joke with functions for a screen at hand, wants to call
``generate_joke``; held to the offered names it clicks and types.) In a reply that has to be a call (``must``) the name is
an offered one.

The arguments are the function's own, each at most once, and the required ones are all there. A value has the type of
its schema: string, one of an ``enum``, boolean, array, object (their own properties and items too). Where a number
belongs a string may stand as well ("1,024"): the model is not cut off in the middle of one. Other keywords of JSON
Schema (``pattern``, ``minimum`` ...) are the client's to check. No line is left empty inside a call: an empty line ends
a turn.

Nothing else changes. Text outside of calls is never touched, and a call the model writes correctly by itself is the
same, token by token.

The grammar is walked byte by byte, so it fits any tokenizer with a byte table (``idx2token``). What may come at a point
of a call is worked out once (well under a millisecond at most points) and kept with the functions, which clients send
again with every request of a conversation.
"""

import json
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

import torch

THINK_CLOSE = b"</think>"
_SPACE, _DIGITS = b" \t\n\r", b"0123456789"


# ------------------------------------------------------------------------------------------------ schemas -> nodes
class Node:
    """What a value may be. kinds: the JSON types; options: the strings of an enum, written as JSON without the quotes;
    keys / required / open: the properties of an object, and whether others may come; item: of an array."""
    __slots__ = ("kinds", "options", "keys", "required", "open", "item")

    def __init__(self, kinds: Iterable[str], options=None, keys=None, required=(), open=True, item=None):
        self.kinds = frozenset(kinds)
        self.options: Optional[Tuple[bytes, ...]] = options
        self.keys: Dict[bytes, "Node"] = keys or {}
        self.required: FrozenSet[bytes] = frozenset(required) & set(self.keys)
        self.open = open
        self.item: Node = item or self


KINDS = ("string", "number", "boolean", "null", "object", "array")
ANY = Node(KINDS)


def _inner(text: str) -> bytes:
    return json.dumps(text, ensure_ascii=False)[1:-1].encode("utf-8", "surrogatepass")


def node(schema: Any, defs: Dict[str, Any], seen: Optional[Dict[str, Node]] = None) -> Node:
    """The node of a JSON Schema; what it does not understand is ANY."""
    seen = {} if seen is None else seen
    if not isinstance(schema, dict):
        return ANY
    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref not in seen:
            seen[ref] = made = Node(KINDS)                # a schema may refer to itself
            found = node(defs.get(ref.rsplit("/", 1)[-1]), defs, seen)
            for name in Node.__slots__:
                setattr(made, name, getattr(found, name) if found is not ANY or name != "item" else made)
        return seen[ref]
    several = schema.get("anyOf") or schema.get("oneOf")
    if isinstance(several, list):
        some = [s for s in several if not (isinstance(s, dict) and s.get("type") == "null")]
        if len(some) != 1:
            return ANY
        one = node(some[0], defs, seen)
        return Node(one.kinds | {"null"}, one.options, one.keys, one.required, one.open, one.item)
    options = schema.get("enum", [schema["const"]] if "const" in schema else None)
    if isinstance(options, list) and options:
        words = tuple(_inner(o) for o in options if isinstance(o, str))
        kinds = {"string"} if words else set()
        for o in options:
            kinds |= {"boolean"} if isinstance(o, bool) else {"null"} if o is None else {"number"} if isinstance(
                o, (int, float)) else {"object"} if isinstance(o, dict) else {"array"} if isinstance(o, list) else set()
        return Node(kinds, words or None)
    types = schema.get("type")
    if types is None:
        types = "object" if schema.get("properties") else None
    types = [types] if isinstance(types, str) else types
    if not isinstance(types, list) or not types:
        return ANY
    kinds = {"number" if t == "integer" else t for t in types if isinstance(t, str)} & set(KINDS)
    if not kinds:
        return ANY
    if "number" in kinds:
        kinds.add("string")                               # "1,024": rather this than a number cut at its comma
    keys, open_, required = {}, True, ()
    if "object" in kinds and isinstance(schema.get("properties"), dict) and schema["properties"]:
        keys = {_inner(k): node(v, defs, seen) for k, v in schema["properties"].items()}
        open_ = bool(schema.get("additionalProperties", False))
        required = [_inner(k) for k in schema.get("required") or [] if isinstance(k, str)]
    item = node(schema.get("items"), defs, seen) if "array" in kinds else ANY
    return Node(kinds, None, keys, required, open_, item)


def functions_of(offered: Sequence[Dict[str, Any]]) -> Dict[bytes, Node]:
    """{name: the node of its arguments} of the functions as ``rwkvserve.api.tools`` shows them to the model: "arguments"
    is the schema of each argument; "required", if some may be left out, names the others."""
    out = {}
    for f in offered:
        arguments = f.get("arguments") or {}
        defs = {**(f.get("definitions") or {}), **(f.get("$defs") or {})}
        out[_inner(f["name"])] = Node({"object"}, None, {_inner(k): node(v, defs) for k, v in arguments.items()},
                                      [_inner(k) for k in f.get("required", list(arguments))], open=False)
    return out


# ------------------------------------------------------------------------------------------------ the grammar
# A state is a tuple of frames, the innermost last; every frame is a tuple whose first item says what it is. Bytes are
# taken one at a time. The frames:
#   ("call", i, k, name)     a call: k bytes of its i-th fixed piece have come; name: its function, once that is known
#   ("name", partial)        in the string of its name
#   ("value", node)          a value has to come
#   ("object", node, used, at)   at "{": just begun, ",": a key has to come, ":": the colon, "=": after a value
#   ("key", node, used, partial)            partial None: a key of its own in an object that is open for others
#   ("string",)              a string; on it, or on such a key: ("escape",) after a backslash, ("hex", n) with n digits
#                            of \uXXXX to come
#   ("word", options, partial)              a string of an enum
#   ("number", part)         part "-", "0", "1" (digits), ".", "f" (digits after it), "e", "s" (its sign), "x" (digits)
#   ("literal", rest)        true, false, null
#   ("array", node, at)      at "[", ",", "="
#   ("calls", at)            a list of calls
#   ("tail", k)              after the JSON: white space, then the end mark, k bytes of which have come
# White space that has just come is the first item of the state, ("space", a line break is in it, its bytes): no empty
# line can follow, and a model that would rather say something else cannot go on with blanks for ever.
# TEXT: no call.
TEXT: Tuple = ()
MOST_SPACE = 40
_PIECES = (b"{", b'"name"', b":", None, b",", b'"arguments"', b":", None, b"}")
_NUMBER = {("-", "0"): "0", ("-", "1"): "1", ("1", "0"): "1", ("1", "1"): "1", (".", "0"): "f", (".", "1"): "f",
           ("f", "0"): "f", ("f", "1"): "f", ("e", "0"): "x", ("e", "1"): "x", ("s", "0"): "x", ("s", "1"): "x",
           ("x", "0"): "x", ("x", "1"): "x", ("0", "."): ".", ("1", "."): ".", ("0", "e"): "e", ("1", "e"): "e",
           ("f", "e"): "e", ("e", "s"): "s"}


class CallGrammar:
    """The calls of some functions, written between two marks (``<tool_call>`` and ``</tool_call>``)."""

    def __init__(self, functions: Dict[bytes, Node], end: bytes):
        self.functions, self.end = functions, end

    def begin(self) -> Tuple:
        """After the mark that begins a call."""
        return (("tail", 0), ("calls", ""))

    def step(self, state: Tuple, b: int) -> Optional[Tuple]:
        """The state after one more byte; None: it cannot come here."""
        frames, broken, blanks = state, False, 0
        if state[0][0] == "space":
            frames, (_, broken, blanks) = state[1:], state[0]
        if b in _SPACE and frames[-1][0] not in ("string", "escape", "hex", "word", "name", "key", "literal"):
            top = frames[-1]
            if top[0] == "number":
                if top[1] not in "01fx":
                    return None
                frames = self._after(frames[:-1])
                top = frames[-1]
            if top[0] == "call" and top[2] or top[0] == "tail" and top[1]:
                return None
            if blanks >= MOST_SPACE or b == 10 and broken and top[0] != "tail":
                return None
            return (("space", broken or b == 10, blanks + 1),) + frames
        return self._byte(frames, b)

    def _after(self, frames: Tuple) -> Tuple:
        """A value has ended: what holds it goes on."""
        top = frames[-1]
        if top[0] == "object":
            return frames[:-1] + (("object", top[1], top[2], "="),)
        if top[0] == "array":
            return frames[:-1] + (("array", top[1], "="),)
        if top[0] == "call":
            return frames[:-1] + (("call", top[1] + 1, 0, top[3]),)
        if top[0] == "calls":
            return frames[:-1] if top[1] == "" else frames[:-1] + (("calls", "="),)
        return frames

    def _byte(self, frames: Tuple, b: int) -> Optional[Tuple]:
        top, rest = frames[-1], frames[:-1]
        kind, c = top[0], chr(b)
        if kind == "string":
            return frames + (("escape",),) if c == "\\" else self._after(rest) if c == '"' else frames if b >= 32 else None
        if kind == "call":
            i, k, name = top[1:]
            if i == 4 and k == 0 and c == "}" and not self.functions[name].required:
                return self._after(rest)                  # a call without arguments
            if i == 3:
                return rest + (top, ("name", b"")) if c == '"' else None
            piece = _PIECES[i]
            if piece[k] != b:
                return None
            if k + 1 < len(piece):
                return rest + (("call", i, k + 1, name),)
            if i == 8:
                return self._after(rest)
            frames = rest + (("call", i + 1, 0, name),)
            return frames + (("value", self.functions[name]),) if i == 6 else frames
        if kind == "name":
            if c == '"':
                return frames[:-2] + (("call", 4, 0, top[1]),) if top[1] in self.functions else None
            part = top[1] + bytes((b,))
            return rest + (("name", part),) if any(n.startswith(part) for n in self.functions) else None
        if kind == "object":
            _, n, used, at = top
            if at in "{,":
                if c == '"' and (n.open or len(used) < len(n.keys)):
                    return rest + (("key", n, used, b""),)
                return self._after(rest) if c == "}" and at == "{" and not n.required - used else None
            if at == ":":
                key = top[2][1]
                return rest + (("object", n, used[0], "="), ("value", n.keys.get(key, ANY))) if c == ":" else None
            if c == ",":
                return rest + (("object", n, used, ","),) if n.open or len(used) < len(n.keys) else None
            return self._after(rest) if c == "}" and not n.required - used else None
        if kind == "key":
            _, n, used, part = top
            if c == '"':
                if part in used or not n.open and part not in n.keys:
                    return None
                return rest + (("object", n, (used | {part} if part in n.keys else used, part), ":"),)
            if part is not None:
                part += bytes((b,))
                if not any(key.startswith(part) for key in n.keys if n.open or key not in used):
                    part = None
            if n.open and b >= 32:
                return rest + (("key", n, used, part),) + ((("escape",),) if c == "\\" else ())
            return rest + (("key", n, used, part),) if part is not None else None
        if kind == "value":
            return self._value(rest, top[1], b, c)
        if kind == "word":
            if c == '"' and top[2] in top[1]:
                return self._after(rest)
            part = top[2] + bytes((b,))
            return rest + (("word", top[1], part),) if any(o.startswith(part) for o in top[1]) else None
        if kind == "number":
            to = _NUMBER.get((top[1], "0" if c == "0" else "1" if b in _DIGITS else "." if c == "." else
                              "e" if c in "eE" else "s" if c in "+-" else ""))
            if to:
                return rest + (("number", to),)
            return self._byte(self._after(rest), b) if top[1] in "01fx" else None
        if kind == "literal":
            if top[1][0] != b:
                return None
            return rest + (("literal", top[1][1:]),) if len(top[1]) > 1 else self._after(rest)
        if kind == "array":
            if c == "]":
                return self._after(rest) if top[2] != "," else None
            if top[2] == "=":
                return rest + (("array", top[1], ","),) if c == "," else None
            return self._value(rest + (("array", top[1], ","),), top[1].item, b, c)
        if kind == "calls":
            if top[1] == "" and c == "[":
                return rest + (("calls", "["),)
            if top[1] == "=":
                return self._after(rest + (("calls", ""),)) if c == "]" else rest + (("calls", ","),) if c == "," else None
            return frames + (("call", 1, 0, None),) if c == "{" else None
        if kind == "tail":
            if self.end[top[1]] != b:
                return None
            return (("tail", top[1] + 1),) if top[1] + 1 < len(self.end) else TEXT
        if kind == "escape":
            return rest if c in '"\\/bfnrt' else rest + (("hex", 4),) if c == "u" else None
        if c in "0123456789abcdefABCDEF":                 # hex
            return rest + (("hex", top[1] - 1),) if top[1] > 1 else rest
        return None

    def _value(self, rest: Tuple, n: Node, b: int, c: str) -> Optional[Tuple]:
        """The first byte of a value of n, which rest holds."""
        if c == '"' and "string" in n.kinds:
            return rest + (("word", n.options, b"") if n.options else ("string",),)
        if c == "{" and "object" in n.kinds:
            return rest + (("object", n, frozenset(), "{"),)
        if c == "[" and "array" in n.kinds:
            return rest + (("array", n, "["),)
        if (c == "-" or b in _DIGITS) and "number" in n.kinds:
            return rest + (("number", "-" if c == "-" else "0" if c == "0" else "1"),)
        for word, kind in ((b"true", "boolean"), (b"false", "boolean"), (b"null", "null")):
            if b == word[0] and kind in n.kinds:
                return rest + (("literal", word[1:]),)
        return None


# ------------------------------------------------------------------------------------------------ tokens
class CallTokens:
    """What the guard has to know about a tokenizer: made once, shared by all requests. stop_token_ids: the tokens that
    end a reply (None entries are ignored)."""

    def __init__(self, tokenizer, stop_token_ids: Iterable[Optional[int]] = ()):
        self.table: Dict[int, bytes] = tokenizer.idx2token
        self.stops: List[int] = sorted({int(t) for t in stop_token_ids if t is not None})
        self.trie: Dict = {}
        for t, piece in self.table.items():
            if piece:
                at = self.trie
                for b in piece:
                    at = at.setdefault(b, {})
                at.setdefault(None, []).append(t)
        # In a string every other token may come, wherever the string stands.
        self.marked = {t for t, piece in self.table.items() if any(b < 32 or b in b'"\\' for b in piece)}


class CallSet:
    """The functions of a request with a tokenizer, and which tokens may come at the points of a call that were met."""

    def __init__(self, tokens: CallTokens, offered: Sequence[Dict[str, Any]], end: str):
        self.tokens = tokens
        self.grammar = CallGrammar(functions_of(offered), end.encode("utf-8"))
        self._ids: Dict[Tuple, Tuple[bool, torch.Tensor]] = {}

    def ids(self, state: Tuple, device) -> Tuple[bool, torch.Tensor]:
        """(True, the ids that may come) or (False, the ids that may not)."""
        key = (state, str(device))
        got = self._ids.get(key)
        if got is None:
            top, table = state[-1][0], self.tokens.table
            if top == "string" or top == "key" and state[-1][1].open:
                may, ids = False, [t for t in self.tokens.marked if self.run(state, table[t]) is None] + self.tokens.stops
            elif top == "escape":                         # most of what may come goes on with plain text
                may, ids = True, [t for b in b'"\\/bfnrtu' for t in _all(self.tokens.trie.get(b, {}))
                                  if b != 117 and t not in self.tokens.marked or self.run(state, table[t]) is not None]
            else:
                may, ids = True, self._walk(state)
                if top == "tail" and not state[-1][1]:    # the call is whole: the reply may end here
                    ids += self.tokens.stops
            if may and not ids:                           # a vocabulary that cannot write it: better no guard
                may = False
            if len(self._ids) >= 4096:
                self._ids.clear()
            got = self._ids[key] = (may, torch.tensor(sorted(set(ids)), dtype=torch.long, device=device))
        return got

    def run(self, state: Tuple, piece: bytes) -> Optional[Tuple]:
        """The state after some bytes; TEXT once the end mark has come (whatever follows it); None: they cannot come."""
        for b in piece:
            state = self.grammar.step(state, b)
            if not state:
                return state
        return state

    def _walk(self, state: Tuple) -> List[int]:
        out: List[int] = []
        stack = [(self.tokens.trie, state)]
        while stack:
            at, state = stack.pop()
            for b, below in at.items():
                if b is None:
                    continue
                to = self.grammar.step(state, b)
                if to is None:
                    continue
                if to == TEXT:                            # after the end mark anything may follow
                    out += _all(below)
                    continue
                out += below.get(None, ())
                if len(below) > (None in below):
                    stack.append((below, to))
        return out


def _all(at: Dict) -> List[int]:
    out: List[int] = []
    stack = [at]
    while stack:
        at = stack.pop()
        for b, below in at.items():
            if b is None:
                out += below
            else:
                stack.append(below)
    return out


# ------------------------------------------------------------------------------------------------ one reply
class CallGuard:
    """One reply's guard, in the engine's enforcer slot (``mask_logits`` before every sampled token, ``update`` after;
    ``mask_rows`` is ``mask_logits`` for a whole batch). It never ends the reply itself (``update`` returns False).

    begin: the mark that begins a call. begun: the beginning of the reply that stands in the prompt already. thinking:
    the reply begins inside a think block; what stands there is left alone. must: the client wants a call, so the name of
    the first one has to be an offered one."""

    def __init__(self, calls: CallSet, begin: str, begun: str = "", thinking: bool = False, must: bool = False):
        self.calls, self.mark, self.must = calls, begin.encode("utf-8"), must
        self.state: Tuple = TEXT
        self._opened = False                              # the mark has come; what follows it says if this is a call
        self._thinking = thinking
        self._tail = b""
        self._take(begun.encode("utf-8"))

    def _take(self, piece: bytes) -> None:
        for i, b in enumerate(piece):
            if self.state:
                self.state = self.calls.grammar.step(self.state, b) or TEXT
                self.must = self.must and bool(self.state)
                continue
            if self._opened:
                if b in _SPACE:
                    continue
                self._opened = False
                if b in b"{[":
                    self.state = self.calls.grammar.step(self.calls.grammar.begin(), b)
                    continue
            self._tail = (self._tail + bytes((b,)))[-max(len(self.mark), len(THINK_CLOSE)):]
            if self._thinking:
                self._thinking = not self._tail.endswith(THINK_CLOSE)
            elif self._tail.endswith(self.mark):
                self._opened, self._tail = True, b""

    def update(self, token_id: int) -> bool:
        self._take(self.calls.tokens.table.get(token_id) or b"")
        return False

    def _free(self) -> bool:
        """Anything may come: no call, or the name of the function, which the model says (a token that leads away from the
        offered names ends the call for the guard: ``_take``)."""
        if not self.state:
            return True
        top = self.state[-1]
        return not self.must and (top[0] == "name" or top[0] == "call" and top[1] in (2, 3))

    def _apply(self, logits: torch.Tensor) -> None:
        """In place on logits [1, V], in a call: only what can come next."""
        may, ids = self.calls.ids(self.state, logits.device)
        if may:
            kept = logits.index_select(1, ids)
            logits.fill_(float("-inf"))
            logits.index_copy_(1, ids, kept)
        else:
            logits.index_fill_(1, ids, float("-inf"))

    def mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """logits: [V]. Returned as they are where anything may come."""
        if self._free():
            return logits
        out = logits[None].clone()
        self._apply(out)
        return out[0]

    @staticmethod
    def mask_rows(guards: Sequence["CallGuard"], logits: torch.Tensor, rows: Sequence[int]) -> None:
        """``mask_logits`` of guards[k] on logits[rows[k]] for every k, in place on logits [n, V]."""
        for guard, row in zip(guards, rows):
            if not guard._free():
                guard._apply(logits[row:row + 1])


class Guards:
    """Several guards on one reply, asked one after the other."""

    def __init__(self, *guards):
        self.guards = guards

    def mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        for guard in self.guards:
            logits = guard.mask_logits(logits)
        return logits

    @staticmethod
    def mask_rows(all_of: Sequence["Guards"], logits: torch.Tensor, rows: Sequence[int]) -> None:
        for k in range(max(len(g.guards) for g in all_of)):
            of_class: Dict[type, Tuple[List, List[int]]] = {}
            for g, row in zip(all_of, rows):
                if k < len(g.guards):
                    members = of_class.setdefault(type(g.guards[k]), ([], []))
                    members[0].append(g.guards[k])
                    members[1].append(row)
            for cls, (guards, at) in of_class.items():
                cls.mask_rows(guards, logits, at)

    def update(self, token_id: int) -> bool:
        return any([guard.update(token_id) for guard in self.guards])
