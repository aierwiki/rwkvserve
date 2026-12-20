"""Chat completions for question-first vision reader models (``rwkv7_vision_reader``).

Flow of a request:
1. render the messages in the reader's training format (``ReaderRunner.render``);
2. text only: the token ids go to the engine exactly like a base-model request;
3. with images: look up the longest cached prefix of the rendered conversation (State Cache keys are token ids
   plus ("prefix", P) / ("image", sha256, question) entries, and ("open", n) / ("close", n) ones for a reader with
   learned image boundary vectors), decode the images of whatever image segments are not
   cached (executor thread), prefill them (tower + reader + one RWKV pass) batched with the other requests waiting
   for an image prefill (``ReaderRunner.prefill_async``: a worker thread, on its own CUDA stream on GPUs, overlapping
   the engine's decoding), then hand the state and the remaining text (at least the forced ">") to the engine, which
   batches it with everything else;
4. the engine caches the state after each prompt, so the next turn of the conversation only prefills the new
   messages (its rendering starts with this one's).
Sampling, streaming, stop strings, n and the reasoning parser are the shared chat service's.
"""

import asyncio

from rwkvserve.api.async_serving_chat import AsyncChatCompletionService, PreparedPrompt
from rwkvserve.inference.vision_reader import STOP


def wants_thinking(request) -> bool:
    """Thinking mode (untrained for image inputs): ``chat_template_kwargs: {"enable_thinking": true}``."""
    for source in (request.model_extra or {}, request.extra_body or {}):
        kwargs = source.get("chat_template_kwargs") or {}
        if isinstance(kwargs, dict) and kwargs.get("enable_thinking"):
            return True
    return False


class ReaderChatService(AsyncChatCompletionService):
    supports_images = True

    def __init__(self, engine, runner, *args, **kwargs):
        super().__init__(engine, *args, **kwargs)
        self.runner = runner

    async def _prepare_prompt(self, request) -> PreparedPrompt:
        think = wants_thinking(request)
        loop = asyncio.get_running_loop()
        rendered = await loop.run_in_executor(None, self.runner.render, request.messages, think)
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
            state = await self.runner.prefill_async(rendered, start, state, pixels, end)
            start = end
        return PreparedPrompt(prompt=keys[start:], engine_kwargs={"cached_state": state, "cache_key": keys},
                              **common)
