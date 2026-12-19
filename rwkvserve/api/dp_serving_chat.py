"""
Data-Parallel Chat / Completion Services - Wrap DataParallelEngine

Same interface as AsyncChatCompletionService / AsyncCompletionService (and ReaderChatService for vision reader
checkpoints): the request object goes to one worker unchanged, the worker's own service answers it, and the answer
comes back as the single-device server would give it: a response, an ErrorResponse (HTTP 400) for a request the
service rejects, an exception (HTTP 500) for a request that failed, or a stream of server-sent-event strings.

Streaming (2026-12-19): the service waits for the worker's first event before returning the stream, so a request the
worker rejects (bad parameters, an invalid image) is an ErrorResponse here too, not an empty 200 stream, and a failure
before the first chunk is an exception, not a hang.
"""

from typing import Any, AsyncGenerator, Dict, Optional, Union

from rwkvserve.api.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionRequest,
    CompletionResponse,
    ErrorResponse,
)
from rwkvserve.engine.data_parallel import DataParallelEngine, WorkerError


def _response(result: Dict[str, Any], response_cls):
    if isinstance(result, dict) and result.get("object") == "error":
        return ErrorResponse(**result)
    return response_cls(**result)


async def _open_stream(stream: AsyncGenerator, response_cls):
    """The response of a streaming request: the stream (its first event already received), or the ErrorResponse the
    worker answered with."""
    try:
        first = await stream.__anext__()
    except StopAsyncIteration:
        raise WorkerError("The worker ended the stream without any event") from None
    if isinstance(first, dict):
        await stream.aclose()
        return _response(first, response_cls)
    return _chain(first, stream)


async def _chain(first: str, stream: AsyncGenerator) -> AsyncGenerator[str, None]:
    try:
        yield first
        async for chunk in stream:
            yield chunk
    finally:
        await stream.aclose()   # a client that went away aborts the request in its worker


class _DataParallelService:
    def __init__(self, engine: DataParallelEngine, model_name: str):
        self.engine = engine
        self.model_name = model_name

    @property
    def _started(self) -> bool:
        return self.engine.is_running

    async def ensure_started(self):
        """Ensure the engine has been started (idempotent; shared by the chat and completion services)."""
        if not await self.engine.start():
            raise RuntimeError(f"Data-parallel engine failed to start: {self.engine.last_error}")

    async def start(self):
        await self.ensure_started()

    async def shutdown(self):
        """Shut down the engine (idempotent)."""
        await self.engine.shutdown()


class DataParallelChatService(_DataParallelService):
    """Chat completions on a DataParallelEngine (text models and vision reader checkpoints)."""

    def __init__(
        self,
        engine: DataParallelEngine,
        tokenizer: Any = None,
        model_name: str = "",
        supports_images: bool = False,
    ):
        super().__init__(engine, model_name)
        self.tokenizer = tokenizer
        self.supports_images = supports_images   # the API server lets image content through to readers only

    async def create_chat_completion(
        self,
        request: ChatCompletionRequest,
    ) -> Union[ChatCompletionResponse, ErrorResponse, AsyncGenerator[str, None]]:
        """Create a chat completion (an SSE generator when request.stream)."""
        await self.ensure_started()
        if request.stream:
            return await _open_stream(self.engine.generate_stream(request), ChatCompletionResponse)
        return _response(await self.engine.generate(request), ChatCompletionResponse)


class DataParallelCompletionService(_DataParallelService):
    """Text completions on a DataParallelEngine."""

    async def create_completion(
        self,
        request: CompletionRequest,
    ) -> Union[CompletionResponse, ErrorResponse, AsyncGenerator[str, None]]:
        await self.ensure_started()
        if request.stream:
            return await _open_stream(self.engine.complete_stream(request), CompletionResponse)
        return _response(await self.engine.complete(request), CompletionResponse)
