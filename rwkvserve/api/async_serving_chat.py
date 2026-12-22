"""
Async Chat Completion Service

Uses RWKVEngine for Continuous Batching, supporting:
- n>1: Generate multiple candidate replies simultaneously
- Streaming: byte-safe text deltas (multi-byte characters never split)
- n>1 + streaming: Parallel sequences streamed by index
- Stop strings removed from the output, finish_reason "stop" / "length"
- State Cache: Accelerate similar requests
- response_format: JSON Schema structured output constraints
- thinking: a reply whose prompt opens a think block always gets an answer, "thinking_budget" limits the thinking

Subclasses (vision readers) override ``_prepare_prompt`` only; sampling, streaming
and response assembly are shared.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Union, TYPE_CHECKING

from rwkvserve.api.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionStreamResponse,
    ChatCompletionStreamResponseChoice,
    ChatMessage,
    DeltaMessage,
    ErrorResponse,
    UsageInfo,
)
from rwkvserve.api.serving_engine import ServingEngine
from rwkvserve.engine.core import RWKVEngine
from rwkvserve.inference.structured_output import (
    create_enforcer,
    is_structured_output_available,
)
from rwkvserve.inference.think_guard import ThinkGuard, ThinkTokens

if TYPE_CHECKING:
    from rwkvserve.inference.state_cache import StateCache
    from rwkvserve.reasoning.base import ReasoningParser


@dataclass
class PreparedPrompt:
    """What a chat request turns into before it reaches the engine."""
    prompt: Union[str, List[int]]           # text or token ids still to prefill in the engine
    prompt_tokens: int                      # usage: model input positions of the whole prompt
    engine_kwargs: Dict[str, Any] = field(default_factory=dict)  # cached_state / cache_key
    extra_stop: List[str] = field(default_factory=list)
    stop_token_ids: List[int] = field(default_factory=list)
    # Text the model output implicitly starts with, for the reasoning parser (e.g. "<think>"
    # when the prompt already opened the think block). Not empty: the reply is also guarded, so
    # that it cannot end inside the block without an answer (rwkvserve.inference.think_guard).
    reasoning_prefix: str = ""


class AsyncChatCompletionService(ServingEngine):
    """
    Async chat completion service with Continuous Batching,
    n>1 support, streaming, State Cache, structured output,
    and reasoning content extraction (vLLM-compatible).
    """

    def __init__(
        self,
        engine: RWKVEngine,
        *args,
        state_cache: Optional["StateCache"] = None,
        reasoning_parser: Optional["ReasoningParser"] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.engine = engine
        self.state_cache = state_cache
        self.reasoning_parser = reasoning_parser
        self._think_tokens: Dict[Any, ThinkTokens] = {}

    async def start(self):
        """Start the background inference loop."""
        self.engine.start()

    def _messages_to_prompt(self, messages: List[ChatMessage]) -> str:
        """Convert a list of chat messages to a prompt string."""
        messages_dict = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
        ]

        try:
            return self.tokenizer.apply_chat_template(
                messages_dict,
                tokenize=False,
                add_generation_prompt=True
            )
        except Exception as e:
            print(f"Warning: apply_chat_template failed: {e}, using default format")
            prompt_parts = []
            for msg in messages:
                if msg.role == "system":
                    prompt_parts.append(f"System: {msg.content}\n\n")
                elif msg.role == "user":
                    prompt_parts.append(f"User: {msg.content}\n\n")
                elif msg.role == "assistant":
                    prompt_parts.append(f"Assistant: {msg.content}\n\n")
            prompt_parts.append("Assistant:")
            return "".join(prompt_parts)

    async def _prepare_prompt(self, request: ChatCompletionRequest) -> PreparedPrompt:
        """Chat template -> token ids (raises ValueError for a request that cannot be served)."""
        ids = self.tokenizer.encode(self._messages_to_prompt(request.messages))
        return PreparedPrompt(prompt=ids, prompt_tokens=len(ids))

    def _think_guard(self, request: ChatCompletionRequest, prepared: PreparedPrompt) -> Optional[Callable[[], ThinkGuard]]:
        """Makes the guard of each sequence of a request whose prompt leaves the think block open; None: no guard.

        The request's "thinking_budget" (at the top level of the body or in ``extra_body``; tokens of thinking after
        which the block is closed, absent or null: no limit) is a non-negative integer, else ValueError (HTTP 400)."""
        if not prepared.reasoning_prefix or not getattr(self.tokenizer, "idx2token", None):
            return None
        budget = None
        for source in (request.model_extra or {}, request.extra_body or {}):
            if source.get("thinking_budget") is not None:
                budget = source["thinking_budget"]
                break
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < 0):
            raise ValueError(f"thinking_budget must be a non-negative integer, not {budget!r}")
        key = (tuple(prepared.extra_stop), tuple(prepared.stop_token_ids))
        if key not in self._think_tokens:
            self._think_tokens[key] = ThinkTokens(self.tokenizer, prepared.extra_stop,
                                                  [*prepared.stop_token_ids, self.tokenizer.eos_token_id])
        return lambda: ThinkGuard(self._think_tokens[key], budget)

    async def create_chat_completion(
        self,
        request: ChatCompletionRequest,
    ) -> Union[ChatCompletionResponse, AsyncGenerator[str, None], ErrorResponse]:
        """
        Create a chat completion.

        Supports n=1, n>1, streaming, and response_format (JSON Schema).
        """
        error = self.validate_request_params(
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
        )
        if error:
            return error

        request_id = self.generate_request_id()
        n = request.n if request.n and request.n > 0 else 1

        enforcer = None
        if request.response_format is not None:
            response_format_dict = request.response_format.model_dump()
            if response_format_dict.get("type") != "text":
                if not is_structured_output_available():
                    return self.create_error_response(
                        message="Structured output requires lm-format-enforcer. Install with: pip install lm-format-enforcer",
                        error_type="BadRequestError",
                    )
                try:
                    enforcer = create_enforcer(self.tokenizer, response_format_dict)
                except Exception as e:
                    return self.create_error_response(
                        message=f"Failed to create JSON Schema enforcer: {str(e)}",
                        error_type="BadRequestError",
                    )

        if enforcer is not None and n > 1:
            return self.create_error_response(
                message="response_format with n>1 is not supported. Please use n=1 with response_format.",
                error_type="BadRequestError",
            )

        try:
            prepared = await self._prepare_prompt(request)
            # A JSON enforcer holds the slot: the output is constrained from its first token.
            think_guard = self._think_guard(request, prepared) if enforcer is None else None
        except ValueError as e:
            return self.create_error_response(message=str(e), error_type="invalid_request_error")

        stop = request.stop if isinstance(request.stop, list) else ([request.stop] if request.stop else [])
        sampling_params = {
            "max_tokens": request.max_tokens or 1024,
            "temperature": request.temperature if request.temperature is not None else 1.0,
            "top_p": request.top_p if request.top_p is not None else 1.0,
            "top_k": request.top_k if request.top_k is not None else 0,
            "logit_bias": request.logit_bias,
            "stop": list(stop) + [s for s in prepared.extra_stop if s not in stop],
            "stop_token_ids": prepared.stop_token_ids,
            "enforcer": enforcer,
        }

        # All n sequences push to one queue; deltas carry their seq_id.
        queue: asyncio.Queue = asyncio.Queue()
        seq_ids = [f"{request_id}-{i}" if n > 1 else request_id for i in range(n)]
        try:
            for seq_id in seq_ids:
                if think_guard is not None:   # one per sequence: it follows its text
                    sampling_params = {**sampling_params, "enforcer": think_guard()}
                await self.engine.add_request(seq_id, prepared.prompt, sampling_params,
                                              output_queue=queue, **prepared.engine_kwargs)
        except ValueError as e:
            for seq_id in seq_ids:
                self.engine.abort_request(seq_id)
            return self.create_error_response(message=str(e), error_type="invalid_request_error")

        if request.stream:
            return self._stream_response_n(request_id, seq_ids, queue, request.model, prepared)
        return await self._collect_response_n(request_id, seq_ids, queue, request.model, prepared)

    def _split_reasoning_delta(self, prefix: str, prev_text: str, delta_text: str,
                               prev_ids: List[int], delta_ids: List[int]):
        """(reasoning_delta, content_delta) of one streamed text delta."""
        if self.reasoning_parser is None:
            return None, delta_text or None
        return self.reasoning_parser.extract_reasoning_content_streaming(
            previous_text=prefix + prev_text,
            current_text=prefix + prev_text + delta_text,
            delta_text=delta_text,
            previous_token_ids=prev_ids,
            current_token_ids=prev_ids + delta_ids,
            delta_token_ids=delta_ids,
        )

    async def _stream_response_n(
        self,
        request_id: str,
        seq_ids: List[str],
        queue: asyncio.Queue,
        model_name: str,
        prepared: PreparedPrompt,
    ) -> AsyncGenerator[str, None]:
        """
        Stream response generator supporting n>1 and reasoning_content.

        Each chunk carries the delta of one sequence. When reasoning is enabled,
        the delta has reasoning_content during the thinking phase and content after
        </think>.
        """
        n = len(seq_ids)
        index = {seq_id: i for i, seq_id in enumerate(seq_ids)}
        finished = set()
        texts = [""] * n
        ids: List[List[int]] = [[] for _ in range(n)]
        try:
            chunk = ChatCompletionStreamResponse(
                id=request_id,
                model=model_name,
                choices=[ChatCompletionStreamResponseChoice(
                    index=i, delta=DeltaMessage(role="assistant", content=""), finish_reason=None)
                    for i in range(n)],
            )
            yield f"data: {chunk.model_dump_json()}\n\n"

            while len(finished) < n:
                delta = await queue.get()
                i = index[delta.seq_id]
                if delta.finish_reason is not None:
                    finished.add(delta.seq_id)
                if delta.finish_reason == "error":
                    error = ErrorResponse(message=f"Generation failed: {delta.error}", type="InternalServerError")
                    yield f"data: {{\"error\": {error.model_dump_json()}}}\n\n"
                    break
                reasoning, content = self._split_reasoning_delta(
                    prepared.reasoning_prefix, texts[i], delta.text, ids[i], delta.token_ids)
                texts[i] += delta.text
                ids[i] += delta.token_ids
                if reasoning is None and content is None:
                    if delta.finish_reason is None:
                        continue  # nothing visible yet (held-back bytes or a partial stop string)
                    content = ""
                chunk = ChatCompletionStreamResponse(
                    id=request_id,
                    model=model_name,
                    choices=[ChatCompletionStreamResponseChoice(
                        index=i,
                        delta=DeltaMessage(content=content, reasoning_content=reasoning),
                        finish_reason=delta.finish_reason,
                    )],
                )
                yield f"data: {chunk.model_dump_json()}\n\n"

            yield "data: [DONE]\n\n"
        finally:
            # Client gone (or an error): stop generating for it.
            for seq_id in seq_ids:
                if seq_id not in finished:
                    self.engine.abort_request(seq_id)

    async def _collect_response_n(
        self,
        request_id: str,
        seq_ids: List[str],
        queue: asyncio.Queue,
        model_name: str,
        prepared: PreparedPrompt,
    ) -> ChatCompletionResponse:
        """Collect complete responses from all n sequences."""
        n = len(seq_ids)
        index = {seq_id: i for i, seq_id in enumerate(seq_ids)}
        texts = [""] * n
        counts = [0] * n
        reasons: List[Optional[str]] = [None] * n
        try:
            while any(r is None for r in reasons):
                delta = await queue.get()
                i = index[delta.seq_id]
                if delta.finish_reason == "error":
                    reasons[i] = "error"
                    raise RuntimeError(f"Generation failed: {delta.error}")
                texts[i] += delta.text
                counts[i] += len(delta.token_ids)
                reasons[i] = delta.finish_reason
        finally:
            for seq_id, reason in zip(seq_ids, reasons):
                if reason is None:
                    self.engine.abort_request(seq_id)

        choices = []
        for i, text in enumerate(texts):
            reasoning_content = None
            content = text
            if self.reasoning_parser is not None:
                reasoning_content, content = self.reasoning_parser.extract_reasoning_content(
                    prepared.reasoning_prefix + text)
            choices.append(
                ChatCompletionResponseChoice(
                    index=i,
                    message=ChatMessage(
                        role="assistant",
                        content=content,
                        reasoning_content=reasoning_content,
                    ),
                    finish_reason=reasons[i],
                )
            )

        completion_tokens = sum(counts)
        return ChatCompletionResponse(
            id=request_id,
            model=model_name,
            choices=choices,
            usage=UsageInfo(
                prompt_tokens=prepared.prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prepared.prompt_tokens + completion_tokens
            )
        )
