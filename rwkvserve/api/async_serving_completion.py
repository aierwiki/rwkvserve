"""
Async Completion Service

Uses RWKVEngine for Continuous Batching, supporting:
- n>1: Generate multiple candidate completions simultaneously
- Streaming: Token-by-token delivery
- n>1 + streaming: Parallel sequences streamed by index
- State Cache: Accelerate similar requests
"""

import asyncio
from typing import AsyncGenerator, List, Optional, Union, Dict, Any, TYPE_CHECKING

from rwkvserve.api.protocol import (
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    CompletionStreamResponse,
    CompletionStreamResponseChoice,
    ErrorResponse,
    UsageInfo,
)
from rwkvserve.api.serving_engine import ServingEngine, extra_field
from rwkvserve.engine.core import RWKVEngine

if TYPE_CHECKING:
    from rwkvserve.inference.state_cache import StateCache


class AsyncCompletionService(ServingEngine):
    """
    Async text completion service with Continuous Batching,
    n>1 support, streaming, and State Cache.
    """
    
    def __init__(self, engine: RWKVEngine, *args, state_cache: Optional["StateCache"] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.engine = engine
        self.state_cache = state_cache
        
    async def start(self):
        """Start the background inference loop."""
        self.engine.start()

    async def create_completion(
        self,
        request: CompletionRequest,
    ) -> Union[CompletionResponse, AsyncGenerator[str, None], ErrorResponse]:
        """
        Create a text completion.

        Supports n=1, n>1, streaming, and n>1 + streaming.
        """
        error = self.validate_request_params(
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
            repetition_detection=(repetition_detection := extra_field(request, "repetition_detection")),
        )
        if error:
            return error
        
        if request.suffix:
            return self.create_error_response(
                message="suffix is not supported",
                param="suffix",
            )
        
        if request.best_of and request.best_of > 1:
            return self.create_error_response(
                message="best_of is not supported",
                param="best_of",
            )
            
        if isinstance(request.prompt, list):
            if len(request.prompt) > 1:
                return self.create_error_response(
                    message="Currently only single prompt is supported",
                    param="prompt",
                )
            prompt = request.prompt[0]
        else:
            prompt = request.prompt
            
        request_id = self.generate_request_id(prefix="cmpl")
        
        sampling_params = {
            "max_tokens": request.max_tokens or 16,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "top_k": request.top_k,
            "logit_bias": request.logit_bias,
            "stop": request.stop,
            "repetition_detection": repetition_detection,
        }
        
        if request.stream:
            return self._create_stream_response(
                request_id=request_id,
                prompt=prompt,
                sampling_params=sampling_params,
                n=request.n,
                model_name=request.model,
            )
        
        return await self._create_full_response(
            request_id=request_id,
            prompt=prompt,
            sampling_params=sampling_params,
            n=request.n,
            model_name=request.model,
        )

    async def _add_requests(self, request_id, prompt, sampling_params, n):
        queue: asyncio.Queue = asyncio.Queue()
        seq_ids = [f"{request_id}-{i}" for i in range(n)]
        ids = self.tokenizer.encode(prompt)
        for seq_id in seq_ids:
            await self.engine.add_request(seq_id, ids, sampling_params, output_queue=queue)
        return queue, seq_ids, len(ids)

    async def _create_stream_response(
        self,
        request_id: str,
        prompt: str,
        sampling_params: Dict[str, Any],
        n: int,
        model_name: str,
    ) -> AsyncGenerator[str, None]:
        """Generate a streaming response (server-sent events, byte-safe text deltas)."""
        queue, seq_ids, _ = await self._add_requests(request_id, prompt, sampling_params, n)
        index = {seq_id: i for i, seq_id in enumerate(seq_ids)}
        finished = set()
        try:
            while len(finished) < n:
                delta = await queue.get()
                if delta.finish_reason is not None:
                    finished.add(delta.seq_id)
                if delta.finish_reason == "error":
                    error = ErrorResponse(message=f"Generation failed: {delta.error}", type="InternalServerError")
                    yield f"data: {{\"error\": {error.model_dump_json()}}}\n\n"
                    break
                if not delta.text and delta.finish_reason is None:
                    continue
                response = CompletionStreamResponse(
                    id=request_id,
                    model=model_name,
                    choices=[CompletionStreamResponseChoice(
                        index=index[delta.seq_id], text=delta.text, finish_reason=delta.finish_reason)],
                )
                yield f"data: {response.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            for seq_id in seq_ids:
                if seq_id not in finished:
                    self.engine.abort_request(seq_id)

    async def _create_full_response(
        self,
        request_id: str,
        prompt: str,
        sampling_params: Dict[str, Any],
        n: int,
        model_name: str,
    ) -> CompletionResponse:
        """Generate a complete (non-streaming) response."""
        queue, seq_ids, prompt_tokens = await self._add_requests(request_id, prompt, sampling_params, n)
        index = {seq_id: i for i, seq_id in enumerate(seq_ids)}
        texts, counts, reasons = [""] * n, [0] * n, [None] * n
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

        choices = [CompletionResponseChoice(index=i, text=text, finish_reason=reasons[i])
                   for i, text in enumerate(texts)]
        usage = UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=sum(counts),
            total_tokens=prompt_tokens + sum(counts),
        )

        return CompletionResponse(
            id=request_id,
            model=model_name,
            choices=choices,
            usage=usage,
        )
