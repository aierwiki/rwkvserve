"""
Tool calling, for models whose prompts are plain system, user and assistant turns

``prepare_tools`` writes the tools of a chat request, the calls and the results in its messages into messages of those
three roles, in the function call formats of the official RWKV-7 G1 templates, before anything is rendered: chat
templates and vision renderers never see a tool. ``ToolCallParser`` tells the calls in the reply from its text, piece by
piece. Requests without any of this never come here (``uses_tools``).

Formats (``tool_format``: ModelConfig / YAML, ``rwkvserve --tool-format``, or a request's own field):

"json" (github.com/BlinkDL/RWKV-LM, RWKV-v7/RWKV7-G1x-templates.txt)::

    System: Tools:
    [
    {"name":"find","description":"Find files","arguments":{"pattern":{"type":"string"}}}
    ]
    Return only a JSON function call.

    User: Where is the readme?

    Assistant: ```json
    {"name":"find","arguments":{"pattern":"README*"}}
    ```

    User: Function output:
    docs/README.md

"tags", the default (huggingface.co/BlinkDL/rwkv7-g1, "closer to training data"; no system message is given there: the
same one)::

    Assistant: <tool_call>
    {"name":"find","arguments":{"pattern":"README*"}}
    </tool_call>

    User: <tool_response>
    docs/README.md
    </tool_response>

RWKV-7 G1m 1.5B, 120 small requests, greedy (2026-12-24): a reply that has to be a call is right as often in both. When
the model decides, it called the right function with the right arguments in 67 % of the cases that need one and left the
functions alone in 75 % of the others with "tags"; with "json" it hardly ever wrote a call in the fence (1 of 24).

A reply that has to be a call is begun for the model, up to the function's name. With the fence or the tag alone, 48 of
268 such replies were no call (67 requests, both formats, with and without a closed think block), with the name begun 2;
right were 181 and 213.

A client's own system message comes first, the tools follow in the same turn. An empty line ends a turn, so every text
of such a request loses its empty lines (``clean_text``). Several calls are one block after the other; the results of
several calls are one user message, each with the name of its function ("Function output (find):", or "find:" as the
first line of its <tool_response>), and the images of results come after the text.
"""

import itertools
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rwkvserve.api.protocol import ChatMessage, FunctionCall, TextPart, ToolCall

# format: how a call begins and ends
TOOL_FORMATS = {"json": ("```json", "```"), "tags": ("<tool_call>", "</tool_call>")}

# The line after the tool list: the official one when the reply has to be a call, the other when the model decides
# ({}: where to write the call, said for "tags" only).
CALL = "Return only a JSON function call."
CALL_IF_NEEDED = "Return only a JSON function call{} if a function is needed, otherwise answer normally."


def tool_format_setting(value) -> str:
    """``value`` if it names a format, else ValueError."""
    if not isinstance(value, str) or value not in TOOL_FORMATS:
        raise ValueError(f"tool_format must be one of {', '.join(map(repr, TOOL_FORMATS))}, not {value!r}")
    return value


def tool_guard_setting(value) -> bool:
    """``value`` if it is true or false, else ValueError."""
    if not isinstance(value, bool):
        raise ValueError(f"tool_guard must be true or false, not {value!r}")
    return value


def uses_tools(request) -> bool:
    """Whether a chat request offers tools, asks for a call, or has calls or results in its messages."""
    return bool(request.tools) or request.tool_choice not in (None, "none", "auto") or any(
        m.tool_calls or m.role == "tool" for m in request.messages)


def clean_text(text: str) -> str:
    """The official ``clean_txt``: no empty lines (they separate the turns of a prompt), no white space around."""
    return re.sub(r"\n{2,}", "\n", text.replace("\r\n", "\n")).strip()


def _dumps(value) -> str:
    """Compact JSON, as in the official examples. Half a surrogate pair, which no text can carry, stays escaped."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return re.sub("[\ud800-\udfff]", lambda half: f"\\u{ord(half[0]):04x}", text)


# ---------------------------------------------------------------------------------------------- request -> messages
@dataclass
class ToolPrompt:
    """What the tools of a request come to."""
    messages: List[ChatMessage]   # the conversation in system, user and assistant messages
    names: List[str]              # the functions the reply may call; none: it is all text
    opener: str = ""              # the beginning of a call, for a reply that has to be one
    functions: List[Dict[str, Any]] = field(default_factory=list)   # these functions as the model is shown them
    format: str = "tags"


def prepare_tools(messages: Sequence[ChatMessage], tools: Any = None, tool_choice: Any = None,
                  tool_format: str = "tags") -> ToolPrompt:
    """The messages, tools and tool_choice of a request in ``tool_format`` (module docstring). ValueError (HTTP 400) for
    malformed tools, an unknown tool_choice, or a tool message that answers no earlier call."""
    if tools and not isinstance(tools, list):
        raise ValueError("tools must be a list")
    offered, forced = _offered([_function(i, tool) for i, tool in enumerate(tools or [])], tool_choice)
    out = _conversation(messages, tool_format)
    if offered:
        where = " in <tool_call></tool_call> tags" if tool_format == "tags" else ""
        shown = "Tools:\n[\n" + ",\n".join(map(_dumps, offered)) + "\n]\n" + (
            CALL if forced else CALL_IF_NEEDED.format(where))
        own = list(itertools.takewhile(lambda m: m.role == "system", out))
        out[:len(own)] = [ChatMessage(
            role="system", content="\n".join([m.content for m in own if m.content] + [shown]))]
    return ToolPrompt(out, [f["name"] for f in offered], _opener(offered, tool_format) if forced else "", offered,
                      tool_format)


def _opener(offered: List[Dict[str, Any]], tool_format: str) -> str:
    """The beginning of a call as far as it is sure: up to the function's name, or up to its arguments when only one is
    offered. The fence or the tag alone is no guarantee: a model may go on in words. It ends where the tokens of a call
    written in one piece have a boundary, too."""
    call = '{"name":"' if len(offered) > 1 else _dumps({"name": offered[0]["name"], "arguments": ""})[:-len('":""}')]
    return f"{TOOL_FORMATS[tool_format][0]}\n{call}"


def _function(i: int, tool: Any) -> Dict[str, Any]:
    """An OpenAI tool definition as the line of the tool list: "arguments" is the schema of each argument; "required"
    is there when some may be left out."""
    function = tool.get("function") if isinstance(tool, dict) and tool.get("type") == "function" else None
    name = function.get("name") if isinstance(function, dict) else None
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'tools[{i}] must be {{"type": "function", "function": {{"name": ..., "parameters": ...}}}}')
    schema = function.get("parameters") or {}
    if (not isinstance(schema, dict) or schema.get("type", "object") != "object"
            or not isinstance(schema.get("properties") or {}, dict)
            or not isinstance(schema.get("required") or [], list)):
        raise ValueError(f"tools[{i}] ({name}): parameters must be the JSON Schema of an object")
    arguments = schema.get("properties") or {}
    required = [key for key in arguments if key in (schema.get("required") or [])]
    line = {"name": name}
    if function.get("description"):
        line["description"] = function["description"]
    line["arguments"] = arguments
    if len(required) < len(arguments):
        line["required"] = required
    line.update((key, schema[key]) for key in ("$defs", "definitions") if schema.get(key))   # what a "$ref" points to
    return line


def _offered(functions: List[Dict[str, Any]], choice: Any) -> Tuple[List[Dict[str, Any]], bool]:
    """(the functions the model is shown, whether the reply has to call one)."""
    if choice is None or choice == "auto":
        return functions, False
    if choice == "none":
        return [], False
    if choice == "required":
        if not functions:
            raise ValueError('tool_choice "required" needs tools')
        return functions, True
    function = choice.get("function") if isinstance(choice, dict) and choice.get("type") == "function" else None
    if not isinstance(function, dict) or "name" not in function:
        raise ValueError('tool_choice must be "none", "auto", "required" or '
                         f'{{"type": "function", "function": {{"name": ...}}}}, not {choice!r}')
    named = [f for f in functions if f["name"] == function["name"]]
    if not named:
        raise ValueError(f"tool_choice names a function that is not in tools: {function['name']!r}")
    return named, True


def _conversation(messages: Sequence[ChatMessage], tool_format: str) -> List[ChatMessage]:
    """The messages with their calls and results as text."""
    out: List[ChatMessage] = []
    called: Dict[str, str] = {}   # tool call id -> function name
    for results, group in itertools.groupby(messages, lambda m: m.role == "tool"):
        if results:
            out.append(_results(list(group), called, tool_format))
            continue
        for m in group:
            if m.role == "user" and isinstance(m.content, list):   # images stay where they are
                content = [p.model_copy(update={"text": clean_text(p.text)}) if p.type == "text" else p
                           for p in m.content]
            else:
                content, images = _parts(m.content)
                if images:
                    raise ValueError("Images are only supported in user and tool messages")
                if m.role == "assistant" and m.tool_calls:
                    called.update((call.id, call.function.name) for call in m.tool_calls)
                    content = "\n".join(filter(None, [content, *(_call(c, tool_format) for c in m.tool_calls)]))
            out.append(m.model_copy(update={"content": content, "tool_calls": None}))
    return out


def _parts(content) -> Tuple[str, List[Any]]:
    """(text, image parts) of a message's content."""
    if not isinstance(content, list):
        return clean_text(content or ""), []
    return (clean_text("\n".join(p.text for p in content if p.type == "text")),
            [p for p in content if p.type != "text"])


def _call(call: ToolCall, tool_format: str) -> str:
    begin, end = TOOL_FORMATS[tool_format]
    try:
        arguments = json.loads(call.function.arguments or "{}")
    except ValueError:   # what a model once wrote: the conversation goes on with it
        arguments = call.function.arguments
    return f"{begin}\n{_dumps({'name': call.function.name, 'arguments': arguments})}\n{end}"


def _results(messages: List[ChatMessage], called: Dict[str, str], tool_format: str) -> ChatMessage:
    """Tool messages in a row as one user message."""
    texts, images = [], []
    for m in messages:
        if m.tool_call_id not in called:
            raise ValueError("A tool message needs the tool_call_id of a call in an assistant message before it, "
                             f"not {m.tool_call_id!r}")
        name = called[m.tool_call_id] if len(messages) > 1 else ""
        text, more = _parts(m.content)
        images += more
        if tool_format == "tags":
            texts += ["<tool_response>", name and f"{name}:", text, "</tool_response>"]
        else:
            texts += [f"Function output ({name}):" if name else "Function output:", text]
    text = clean_text("\n".join(filter(None, texts)))
    return ChatMessage(role="user", content=[TextPart(type="text", text=text), *images] if images else text)


# ---------------------------------------------------------------------------------------------- reply -> calls
THINK, THINK_CLOSE = "<think>", "</think>"
_JSON = json.JSONDecoder(strict=False)   # a model may write a line break inside a string as it is
_TELLING = "}]`<"   # JSON that goes on is read again only when one of these comes: its end, or a sign that it has none
_BEGIN = "|".join(begin for begin, _ in TOOL_FORMATS.values())
_CALL = re.compile(rf"({_BEGIN})\s*(?=[\[{{])")
# The end of a text that may be the beginning of a call or of a think tag
_OPEN_END = re.compile(rf"(?:(?:{_BEGIN})\s*|%s)?\Z" % "|".join(
    mark[:n] for mark in (*(begin for begin, _ in TOOL_FORMATS.values()), THINK, THINK_CLOSE)
    for n in range(len(mark) - 1, 0, -1)))


class ToolCallParser:
    """Tells the function calls in a reply from its text while it comes in.

    A call is JSON, an object with the "name" of one of the offered functions or a list of such objects, in a ```json
    fence or in <tool_call> tags, whichever format the prompt had. A reply that starts with a call may leave the fence,
    or its "json", out. Everything else is text and nothing of it is lost: a call to another function, other JSON, a
    call that is cut off. Text is passed on at once but for an end that may be the beginning of a call; what may be a
    call is held until its JSON is complete, or no JSON. White space around calls is dropped.

    thinking: the reply begins inside a think block. What a model quotes there, or in a block it opens itself at the
    start, is no call."""

    def __init__(self, names: Sequence[str], thinking: bool = False):
        self.names = set(names)
        self.count = 0              # calls so far
        self._thinking = thinking
        self._held = ""             # what is not decided yet
        self._in_call = False       # ... is JSON that goes on
        self._fence = ""            # after a call: the end of its fence, which may follow
        self._text = False          # the answer has text: a call needs its fence from now on
        self._bare = ["".join((begin + _dumps({"name": name})[:-1]).split())    # compared without white space
                      for name in names for begin in ("", "[", "```", "```[")]

    def feed(self, piece: str, end: bool = False) -> Tuple[str, List[ToolCall]]:
        """The next piece of the reply (end: the last one) -> (text to pass on, calls that are now complete)."""
        self._held += piece
        text: List[str] = []
        calls: List[ToolCall] = []
        if self._in_call and not end and not any(c in piece for c in _TELLING):
            return "", calls
        while self._held:
            n, found = self._next(end)
            if n == 0:
                break
            if found is None:
                text.append(self._held[:n])
            else:
                calls += found
                self.count += len(found)
            self._held = self._held[n:]
        return "".join(text), calls

    def _next(self, end: bool) -> Tuple[int, Optional[List[ToolCall]]]:
        """What is held begins with n characters of text (n, None) or of calls and what is around them (n, calls);
        (0, None): not decided yet."""
        held, self._in_call = self._held, False
        if self._thinking:
            n = held.find(THINK_CLOSE)
            if n < 0:
                return self._decided(end), None
            self._thinking = False
            return n + len(THINK_CLOSE), None
        rest = held.lstrip()
        start = len(held) - len(rest)
        if self._fence and rest.startswith(self._fence):
            n, self._fence = start + len(self._fence), ""
            return n, []
        if self._fence.startswith(rest) and (self._fence or self.count):   # white space, or the fence is not complete
            return (len(held), []) if end else (0, None)
        json_at, fence = None, self._fence
        if not self._text or self._fence:
            if rest.startswith(THINK) and not self.count:
                self._thinking = True
                return start + len(THINK), None
            squeezed = "".join(rest.split())
            if any(squeezed.startswith(bare) for bare in self._bare):
                json_at, fence = re.search(r"[\[{]", held).start(), "```" if rest.startswith("```") else fence
            elif not end and any(bare.startswith(squeezed) for bare in self._bare):
                return 0, None
        if json_at is None:
            call = _CALL.search(held)
            n = len(held[:call.start()].rstrip()) if call else self._decided(end)
            if n or not call:       # the text before it
                self._text, self._fence = self._text or n > 0, ""
                return n, None
            json_at, fence = call.end(), dict(TOOL_FORMATS.values())[call.group(1)]
        last = max(map(held.rfind, _TELLING)) + 1
        try:
            value, n = _JSON.raw_decode(held[:last], json_at)
        except (ValueError, RecursionError) as error:   # also a number of thousands of digits, or as many brackets
            if not end and (getattr(error, "pos", 0) >= last or str(error).startswith("Unterminated string")):
                self._in_call = True
                return 0, None
            value, n = None, json_at + 1
        calls = self._calls(value)
        self._text, self._fence = self._text or not calls, fence if calls else ""
        return n, calls or None

    def _decided(self, end: bool) -> int:
        """How much of what is held is text whatever comes next: all but the end that may begin a call, and the white
        space before it."""
        return len(self._held) if end else len(self._held[:_OPEN_END.search(self._held).start()].rstrip())

    def _calls(self, value: Any) -> List[ToolCall]:
        """The calls a JSON value stands for; none unless all of it is calls to offered functions."""
        items = value if isinstance(value, list) else [value]
        if not all(isinstance(v, dict) and isinstance(v.get("name"), str) and v["name"] in self.names for v in items):
            return []
        return [ToolCall(id=f"call_{uuid.uuid4().hex[:24]}",
                         function=FunctionCall(name=v["name"], arguments=_arguments(v.get("arguments"))))
                for v in items]


def _arguments(value: Any) -> str:
    """The arguments of a call as a JSON string (a model may have written them as one)."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    return _dumps(value or {})
