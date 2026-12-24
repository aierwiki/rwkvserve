"""
OpenAI API Protocol Models

Defines request and response data models compatible with the OpenAI API.
"""

import time
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel, ConfigDict, Field, SerializeAsAny, StrictFloat, StringConstraints, model_serializer, model_validator,
)
from typing_extensions import Annotated


# ========== Base Models ==========

class OpenAIBaseModel(BaseModel):
    """Base model compatible with OpenAI API, allows extra fields for extra_body support."""
    model_config = ConfigDict(extra="allow")

class ErrorResponse(BaseModel):
    """Error response."""
    object: str = "error"
    message: str
    type: str
    param: Optional[str] = None
    code: Optional[str] = None


class UsageInfo(BaseModel):
    """Token usage statistics."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ModelCard(BaseModel):
    """Model information card."""
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "rwkvserve"


class ModelList(BaseModel):
    """Model list."""
    object: str = "list"
    data: List[ModelCard] = Field(default_factory=list)


# ========== Structured Output (JSON Schema) ==========

class JsonSchema(BaseModel):
    """JSON Schema definition."""
    name: str
    description: Optional[str] = None
    schema_: Dict[str, Any] = Field(alias="schema")
    strict: Optional[bool] = None

    model_config = {"populate_by_name": True}


class ResponseFormat(BaseModel):
    """
    Response format configuration (OpenAI compatible).

    Supported modes:
    - type="text": Plain text output (default)
    - type="json_object": Force valid JSON output
    - type="json_schema": Force output conforming to a specified JSON Schema
    """
    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: Optional[JsonSchema] = None


# ========== Chat Completion API ==========

class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class ImageURL(BaseModel):
    url: str
    region: Optional[tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat]] = None


class ImagePart(BaseModel):
    type: Literal["image_url"]
    image_url: ImageURL


ChatContentPart = Annotated[Union[TextPart, ImagePart], Field(discriminator="type")]


class FunctionCall(BaseModel):
    """The function a tool call names; arguments: a JSON string."""
    name: str
    arguments: str = "{}"


class ToolCall(BaseModel):
    """A function call of an assistant message."""
    id: str
    type: Literal["function"] = "function"
    function: FunctionCall


class ChatMessage(BaseModel):
    """Chat message. An assistant message may call functions (tool_calls); a "tool" message has the result of one."""
    role: Literal["system", "user", "assistant", "tool"] = "user"
    content: Optional[Union[str, List[ChatContentPart]]] = None
    reasoning_content: Optional[str] = None
    name: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None

    @model_serializer(mode="wrap")
    def _leave_out_unused_tool_fields(self, handler):
        """A message without tools is written as it always was: no null tool fields."""
        fields = handler(self)
        for name in ("tool_calls", "tool_call_id"):
            if fields.get(name) is None:
                fields.pop(name, None)
        return fields


class ChatCompletionRequest(OpenAIBaseModel):
    """Chat completion request."""
    model: str
    messages: List[ChatMessage]
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 100
    n: int = 1
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    max_tokens: Optional[int] = 100
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: Optional[Dict[str, float]] = None
    user: Optional[str] = None
    extra_body: Optional[Dict[str, Any]] = None
    response_format: Optional[ResponseFormat] = None
    tools: Optional[Any] = None        # checked by rwkvserve.api.tools, like tool_choice
    tool_choice: Optional[Any] = None
    max_completion_tokens: Optional[int] = None   # the newer name of max_tokens; it holds when both are given

    @model_validator(mode="after")
    def _one_limit(self):
        if self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        return self


class VisionChoiceRequest(BaseModel):
    """Score exact single-token continuations of a visual chat prompt."""

    model: str = Field(min_length=1)
    messages: List[ChatMessage]
    choices: List[Annotated[str, StringConstraints(strict=True, min_length=1, max_length=128)]] = Field(
        min_length=2, max_length=16,
    )


class VisionChoiceScore(BaseModel):
    choice: str
    logit: float = Field(allow_inf_nan=False)


class VisionChoiceResponse(BaseModel):
    model: str
    scores: List[VisionChoiceScore]
    usage: UsageInfo


class ChatCompletionResponseChoice(BaseModel):
    """Chat completion response choice."""
    index: int
    message: ChatMessage
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    """Chat completion response."""
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: UsageInfo


class DeltaMessage(BaseModel):
    """Streaming response delta message."""
    role: Optional[str] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None


class DeltaToolCall(ToolCall):
    """A streamed function call, sent whole; index: its place among the calls of the message."""
    index: int


class ToolCallDeltaMessage(DeltaMessage):
    """The delta of a chunk that brings function calls (no other has a tool_calls field)."""
    tool_calls: List[DeltaToolCall]


class ChatCompletionStreamResponseChoice(BaseModel):
    """Streaming chat completion response choice."""
    index: int
    delta: SerializeAsAny[DeltaMessage]
    finish_reason: Optional[str] = None


class ChatCompletionStreamResponse(BaseModel):
    """Streaming chat completion response."""
    id: str
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionStreamResponseChoice]


# ========== Completion API ==========

class CompletionRequest(OpenAIBaseModel):
    """Text completion request."""
    model: str
    prompt: Union[str, List[str]]
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 100
    n: int = 1
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    max_tokens: Optional[int] = 100
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: Optional[Dict[str, float]] = None
    user: Optional[str] = None
    echo: bool = False
    logprobs: Optional[int] = None
    suffix: Optional[str] = None
    best_of: Optional[int] = None
    extra_body: Optional[Dict[str, Any]] = None


class CompletionResponseChoice(BaseModel):
    """Text completion response choice."""
    index: int
    text: str
    finish_reason: Optional[str] = None
    logprobs: Optional[Dict[str, Any]] = None


class CompletionResponse(BaseModel):
    """Text completion response."""
    id: str
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionResponseChoice]
    usage: UsageInfo


class CompletionStreamResponseChoice(BaseModel):
    """Streaming text completion response choice."""
    index: int
    text: str
    finish_reason: Optional[str] = None


class CompletionStreamResponse(BaseModel):
    """Streaming text completion response."""
    id: str
    object: str = "text_completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionStreamResponseChoice]

