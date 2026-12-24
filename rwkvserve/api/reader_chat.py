"""Chat completions for question-first vision reader models (``rwkv7_vision_reader``).

Flow of a request:
1. render the messages in the reader's training format (``ReaderRunner.render``), with the re-read layouts below;
2. text only: the token ids go to the engine exactly like a base-model request;
3. with images: look up the longest cached prefix of the rendered conversation (State Cache keys are token ids
   plus ("prefix", P) / ("image", sha256, question[, strip width]) entries, and ("open", n) / ("close", n) ones for a
   reader with learned image boundary vectors), decode the images of whatever image segments are not
   cached (executor thread), prefill them (tower + reader + one RWKV pass) batched with the other requests waiting
   for an image prefill (``ReaderRunner.prefill_async``: a worker thread, on its own CUDA stream on GPUs, overlapping
   the engine's decoding), then hand the state and the remaining text (at least the forced ">") to the engine, which
   batches it with everything else;
4. the next turn of the conversation only prefills the new messages: the engine caches the state after each prompt, and
   when the last message re-reads earlier images (which the next prompt does not repeat: ``Rendered.lasting``) the state
   before that message is kept here, so such a prompt is prefilled in two parts.
Sampling, streaming, stop strings, n and the reasoning parser are the shared chat service's.

Re-read layouts (``render``'s reread / reread_followup; module docstring of rwkvserve.inference.vision_reader):
- follow-up re-read, ON by default ("auto"): the question to be answered, when it has text and no image of its own,
  re-reads the conversation's images with that text, laid out like a question-first message: the images of the latest
  user message that had images ("last"), the N most recent distinct ones (a number N), every distinct one ("all"), or
  none ("off": the turn is plain text). "auto": the images the question names by number ("in the second screenshot",
  "第三张图"), the 8 most recent when it speaks of several or of earlier ones ("which screenshot", "compare both images",
  "the previous picture") (rwkvserve.inference.image_mentions; English and Chinese). When it does not say, as "last", and
  with an image that came alone the one before it too ("Is it fixed now?"); after a function's result as "last".
  Three images in three turns, then a question that names one of them (240 conversations, 1.5B reader): 67.1 right with
  "auto", 64.6 with "all", 30.0 with "last", which reads another image; 67.1 when the question comes with its image in a
  new conversation. Five images in five turns, then a question that does not say which (194 conversations): when it is
  about the last one, 64.7 right with "last", 61.4 with the last two, 57.7 with three; when it is about the one before,
  17.0, 51.0 and 47.4.
  Follow-up questions that have been answered are plain text.
  This is the agent case: a screenshot shared as context, the question a few turns later. The reader has only seen
  the image with the first turn's text (or blind); re-reading it with the actual question recovers what a
  question-first turn gets. Measured with a 1.5B reader (turn 1 "describe the image", turn 2 the benchmark
  question), MMBench / MMStar / RealWorldQA / ChartQA: 66.5 / 38 / 45.5 / 57.5 without it, 71.0 / 40.0 /
  47.5 / 69.5 with it, against 70.5 / 38 / 47.5 / 69.0 with the question in the first turn: the whole follow-up loss
  is recovered, untrained. Cost, per follow-up turn: one more reader pass per re-read image and its positions in
  the sequence again (first + second look: ~1.9k positions for a 1344x1344 image); the turn's prefill runs the
  tower once per distinct image (the State Cache does not keep tower features). Earlier turns stay cached.
  A question that leans on what was said before ("and in 2020?") needs a reader that is given the conversation
  (rwkvtune --context, trained with --followup); such a checkpoint gets it here without a setting.
- same-message re-read, ON by default: a user message whose images come before its text reads them blind, then the
  text, then the same images again, this time with the text (the image twice in the sequence, the reader twice).
  Untrained it was mixed (DocVQA +4.8, ScreenSpot +8.5, CountBench and MMBench about -2); trained with it (rwkvtune
  --reread-frac 0.5), measured on 12 benchmarks x 500 questions, the image first: 62.93 read once -> 65.17 re-read
  (question-first 65.77), user interfaces 52.2 -> 63.7, DocVQA 58.1 -> 72.1, CountBench 64.6 -> 64.2, MMBench 69.8 ->
  69.8 (no loss); with thinking on (4 x 100) 64.05 -> 67.65 (question-first 68.47).
  Cost: one more reader pass per image of an image-first message and the image's positions in the sequence
  again (~1.9k for a 1344x1344 image). "reread": false (``--no-reader-reread``, YAML reader_reread: false) reads the
  images once, as before.
The question said again (``ask_again``), ON by default: images that come without a word of the user's, after the question
they are for (the screenshot a function returns; a picture sent after "please send me the image"), are laid out as if the
latest question came with them: before and after the images, like every question-first message. Without it a model reads
the question, then some two thousand image positions, and has to answer from what it still holds of the question: a 1.5B
reader trained on that order (rwkvtune --later) named what it saw, but took an option of a multiple-choice question at
random. The messages of the request stay as they are, the prompt has the question's tokens twice more per such message (a long
one shortened to its beginning and end). Every such message of the conversation gets the question before it, not only the
last one, so the next turn's prompt goes on from this one's and the State Cache serves it.
Server settings (set when the model is loaded): ModelConfig.reader_reread / reader_reread_followup / reader_ask_again (YAML
keys of the same names; ``rwkvserve --reader-reread`` / ``--reader-reread-followup {off,last,auto,all,N}`` /
``--reader-ask-again N``), also in every data-parallel worker. A request overrides them with its own fields, at the top level of the body or in ``extra_body``:
``"reread": true|false`` and ``"reread_followup": "off"|"last"|"auto"|"all"|N`` (or true = "auto" / false = "off"); null or
absent: the server's. ``"ask_again"``: the most tokens of a question said again (0 or false: never; true: the
server's number). Any other value is rejected (HTTP 400).
Strip order: the readings these layouts add are laid out as the reader was trained (the recipe's ``reread_strip``,
columns per vertical strip; 0: row by row). A request's ``"reread_strip": W`` overrides it (a non-negative integer; for
trying widths on a checkpoint trained without one).
"""

import asyncio
import dataclasses
import functools
import itertools
from typing import List, Sequence, Tuple, Union

from rwkvserve.api.async_serving_chat import AsyncChatCompletionService, PreparedPrompt, extra_field
from rwkvserve.api.protocol import ChatMessage, TextPart
from rwkvserve.inference.vision_reader import STOP, followup_setting, strip_setting

ASK_AGAIN = 256   # tokens: a question that is said again behind images that came after it is shortened to this


def wants_thinking(request) -> bool:
    """Thinking mode: ``chat_template_kwargs: {"enable_thinking": true}``."""
    for source in (request.model_extra or {}, request.extra_body or {}):
        kwargs = source.get("chat_template_kwargs") or {}
        if isinstance(kwargs, dict) and kwargs.get("enable_thinking"):
            return True
    return False


def reread_options(request, reread: bool = True,
                   reread_followup: Union[str, int] = "auto") -> Tuple[bool, Union[str, int]]:
    """The re-read layouts of a request, (reread, reread_followup) for ``ReaderRunner.render``: the request's
    "reread" (true / false) and "reread_followup" ("off" / "last" / "auto" / "all" / a number of images, or true / false)
    where it sets them, else the given server settings. ValueError (HTTP 400) for any other value."""
    value = extra_field(request, "reread")
    if value is not None:
        if not isinstance(value, bool):
            raise ValueError(f"reread must be true or false, not {value!r}")
        reread = value
    value = extra_field(request, "reread_followup")
    if value is not None:
        reread_followup = followup_setting(value)
    return reread, reread_followup


def ask_again_setting(value, name: str = "ask_again") -> int:
    """The most tokens of a question that is said again (0: never), or ValueError."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a number of tokens (0: never), not {value!r}")
    return value


def ask_again(messages: Sequence[ChatMessage], tokenizer, most: int = ASK_AGAIN) -> List[ChatMessage]:
    """The conversation in which images that come without a word of the user's have the question they are for with them:
    the latest text of a user message before them (the module docstring). Messages between two replies are one turn (the
    results of several functions, a user message after them); a turn with images and no text of the user's gets the
    question as a user message, before the user's own images, after the results of functions. A question longer than
    ``most`` tokens is said with its beginning and its end, half of that each. Everything else is left alone: a turn
    with a text of the user's, images nobody asked anything about, a conversation without images."""
    out, question = [], ""
    for mine, turn in itertools.groupby(messages, lambda m: m.role in ("user", "tool")):
        turn = list(turn)
        if mine and most:
            said = [t for m in turn if m.role == "user" for t in [_text(m.content)] if t]
            if said:
                question = "\n".join(said)
            elif question and any(isinstance(m.content, list) and any(p.type != "text" for p in m.content) for m in turn):
                ids = tokenizer.encode(question)
                text = question if len(ids) <= most else (tokenizer.decode(ids[:most // 2]).strip() + " ... "
                                                          + tokenizer.decode(ids[-(most // 2):]).strip())
                at = next((i for i, m in enumerate(turn) if m.role == "user"), len(turn))
                turn.insert(at, ChatMessage(role="user", content=[TextPart(type="text", text=text)]))
        out += turn
    return out


def _text(content) -> str:
    if not isinstance(content, list):
        return (content or "").strip()
    return "\n".join(p.text.strip() for p in content if p.type == "text" and p.text.strip())


def strip_option(request) -> dict:
    """``ReaderRunner.render``'s reread_strip as the request sets it ("reread_strip": columns per strip), else {}: the
    recipe's. ValueError (HTTP 400) for a value that is not a non-negative integer."""
    value = extra_field(request, "reread_strip")
    return {} if value is None else {"reread_strip": strip_setting(value)}


class ReaderChatService(AsyncChatCompletionService):
    supports_images = True

    def __init__(self, engine, runner, *args, reread: bool = True, reread_followup="auto", ask_again: int = ASK_AGAIN,
                 **kwargs):
        """reread / reread_followup / ask_again: the server settings of the layouts in the module docstring; a request's
        own fields override them."""
        if not isinstance(reread, bool):
            raise ValueError(f"reread must be True or False, not {reread!r}")
        self.reread = reread
        self.reread_followup = followup_setting(reread_followup)
        self.ask_again = ask_again_setting(ask_again)
        super().__init__(engine, *args, **kwargs)
        self.runner = runner

    def _conversation(self, request):
        value = extra_field(request, "ask_again")
        most = self.ask_again if value is None or value is True else 0 if value is False else ask_again_setting(value)
        messages = ask_again(request.messages, self.tokenizer, most)
        return request if len(messages) == len(request.messages) else request.model_copy(update={"messages": messages})

    async def _prepare_prompt(self, request) -> PreparedPrompt:
        think = wants_thinking(request)
        reread, followup = reread_options(request, self.reread, self.reread_followup)
        loop = asyncio.get_running_loop()
        render = functools.partial(self.runner.render, request.messages, think, reread, followup,
                                   **strip_option(request))
        rendered = await loop.run_in_executor(None, render)
        common = dict(prompt_tokens=rendered.positions,
                      extra_stop=[STOP],      # answers end with "\n\n", also when it is not a single token
                      stop_token_ids=[0],     # end of document
                      reasoning_prefix="<think>" if think else "")
        keys = rendered.keys
        if not rendered.images:
            return PreparedPrompt(prompt=list(keys), **common)

        start, state = 0, None
        if self.state_cache is not None:
            # All but the last key: the engine always has at least the forced ">" to run.
            n, cached, _ = self.state_cache.lookup(keys[:-1])
            if cached is not None and n > 0:
                start, state = n, cached
        if start < rendered.last_image_end:
            end = self.runner.prefill_end(rendered)   # usually all but the forced ">": see prefill_end
            pixels = await loop.run_in_executor(None, self.runner.load_images, rendered, start)
            if self.state_cache is not None and start < rendered.lasting:
                # The last message re-reads earlier images: the conversation's next prompt goes on from before it.
                before = dataclasses.replace(rendered, last_image_end=rendered.lasting)
                state = await self.runner.prefill_async(before, start, state, pixels)
                start = rendered.lasting
                await loop.run_in_executor(None, self.state_cache.store_prefix, keys[:start], state)
            state = await self.runner.prefill_async(rendered, start, state, pixels, end)
            start = end
        return PreparedPrompt(prompt=keys[start:], engine_kwargs={"cached_state": state, "cache_key": keys},
                              **common)
