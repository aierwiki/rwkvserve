"""
Sampling parameter definitions - vLLM-style API

Provides a vLLM-like SamplingParams interface for controlling text generation behavior.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union


@dataclass(frozen=True)
class RepetitionDetectionParams:
    """When a reply that goes round in circles is ended (vLLM's option of this name, and ``min_tokens``).

    A reply ends, with finish_reason "repetition", as soon as its last tokens are one pattern of ``min_pattern_size`` to
    ``max_pattern_size`` tokens that comes at least ``min_count`` times in a row and takes up at least ``min_tokens``
    tokens in all. The text keeps what was repeated so far.

    Args:
        max_pattern_size: The longest pattern looked for, in tokens. 0: nothing is looked for.
        min_pattern_size: The shortest one (0: 1).
        min_count: How many times in a row, at least 2.
        min_tokens: How many tokens the repetition has to take up (default 0). Not one of vLLM's: a short pattern is
            right a few times in a row, in a line of dashes or under the head of a table, and wrong a hundred times.
    """
    max_pattern_size: int = 0
    min_pattern_size: int = 0
    min_count: int = 0
    min_tokens: int = 0

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"repetition_detection: {name} must be a non-negative integer, not {value!r}")
        if self.min_pattern_size > self.max_pattern_size:
            raise ValueError("repetition_detection: min_pattern_size must not be above max_pattern_size")
        if self.max_pattern_size and self.min_count < 2:
            raise ValueError("repetition_detection: min_count must be at least 2")

    @classmethod
    def of(cls, value: Union["RepetitionDetectionParams", Dict[str, int], None]) -> Optional["RepetitionDetectionParams"]:
        """The parameters that ``value`` gives, an object of this class or a dict of its fields; None: nothing to look for."""
        if isinstance(value, dict):
            unknown = sorted(map(str, value.keys() - cls.__dataclass_fields__.keys()))
            if unknown:
                raise ValueError(f"repetition_detection has no {', '.join(unknown)}")
            value = cls(**value)
        elif value is not None and not isinstance(value, cls):
            raise ValueError(f"repetition_detection must be an object, not {value!r}")
        return value if value is not None and value.max_pattern_size else None

    def found(self, tokens: Sequence[int]) -> bool:
        """Whether ``tokens``, a list, end in such a repetition. Asked after every token of a reply: a pattern size costs
        one comparison unless the last token stands that far back as well."""
        n = len(tokens)
        for size in range(max(self.min_pattern_size, 1), min(self.max_pattern_size, n // max(self.min_count, 2)) + 1):
            if tokens[-1] == tokens[-1 - size]:
                length = size * max(self.min_count, -(-self.min_tokens // size))
                if length <= n and tokens[n - length + size:] == tokens[n - length:n - size]:
                    return True
        return False


@dataclass
class SamplingParams:
    """
    Sampling parameters for controlling text generation behavior.

    Simplified version of vLLM's SamplingParams, tailored for RWKV models.

    Args:
        max_tokens: Maximum number of tokens to generate (default: 256).
        temperature: Sampling temperature. Higher values increase randomness,
            lower values increase determinism. 0 means greedy sampling.
        top_p: Nucleus sampling parameter. Retains tokens with cumulative
            probability >= top_p.
        top_k: Top-k sampling parameter. 0 means no restriction.
        stop: List of stop strings.
        stop_token_ids: List of stop token IDs.
        skip_special_tokens: Whether to skip special tokens during decoding.
        repetition_penalty: Repetition penalty factor.
        logit_bias: Mapping of token ID to bias value. -100 means the token
            is forbidden from being generated.
        repetition_detection: End a reply that goes round in circles: a
            RepetitionDetectionParams or a dict of its fields (default: None, off).

    Example:
        >>> params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=100)
        >>> params = SamplingParams(logit_bias={"65530": -100})
        >>> llm.generate(prompts, params)
    """
    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    stop: Optional[List[str]] = None
    stop_token_ids: Optional[List[int]] = None
    skip_special_tokens: bool = True
    repetition_penalty: float = 1.0
    logit_bias: Optional[dict] = None
    repetition_detection: Union[RepetitionDetectionParams, Dict[str, int], None] = None

    def __post_init__(self):
        """Validate parameters."""
        self.repetition_detection = RepetitionDetectionParams.of(self.repetition_detection)
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if not 0 <= self.top_p <= 1:
            raise ValueError(f"top_p must be in [0, 1], got {self.top_p}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")

        if self.stop is None:
            self.stop = []
        if self.stop_token_ids is None:
            self.stop_token_ids = []

    @classmethod
    def from_dict(cls, d: dict) -> "SamplingParams":
        """Create SamplingParams from a dictionary."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "stop": self.stop,
            "stop_token_ids": self.stop_token_ids,
            "skip_special_tokens": self.skip_special_tokens,
            "repetition_penalty": self.repetition_penalty,
            "logit_bias": self.logit_bias,
            "repetition_detection": self.repetition_detection and dict(vars(self.repetition_detection)),
        }
