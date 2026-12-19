"""
DeepSeek-R1 style reasoning parser.

Extracts content between <think>...</think> tags as reasoning_content,
and everything after </think> as content.

Compatible with any model that uses <think>...</think> for chain-of-thought,
including RWKV models trained with thinking mode.
"""

import re
from typing import Optional, Sequence, Tuple

from rwkvserve.reasoning.base import ReasoningParser, ReasoningParserManager

THINK_START = "<think>"
THINK_END = "</think>"


@ReasoningParserManager.register(["deepseek_r1", "think"])
class DeepSeekR1ReasoningParser(ReasoningParser):
    """
    Parser for <think>...</think> reasoning format.

    Input:  "<think>step-by-step reasoning</think>final answer"
    Output: reasoning_content="step-by-step reasoning", content="final answer"

    Also handles cases where:
    - No <think> tag present (all goes to content)
    - <think> present but no </think> yet (all goes to reasoning, streaming)
    - Multiple <think> blocks (only first is extracted)
    """

    def extract_reasoning_content(
        self, model_output: str
    ) -> Tuple[Optional[str], Optional[str]]:
        if not model_output:
            return None, None

        text = model_output.strip()

        # Try to find <think>...</think> pattern
        match = re.search(
            r"<think>(.*?)</think>(.*)",
            text,
            re.DOTALL,
        )

        if match:
            reasoning = match.group(1).strip()
            content = match.group(2).strip()
            return reasoning or None, content or None

        # If text starts with <think> but no closing tag, all is reasoning
        if text.startswith(THINK_START):
            reasoning = text[len(THINK_START):].strip()
            return reasoning or None, None

        # No thinking tags at all
        return None, text or None

    @staticmethod
    def _streaming_split(text: str) -> Tuple[str, str]:
        """(reasoning, content) committed so far for a partial output.

        Text that may still turn into a tag (a prefix of "<think>" at the start, a
        prefix of "</think>" at the end of the reasoning) is held back, so both parts
        only ever grow as the output grows and streaming deltas are plain suffixes.
        Matches extract_reasoning_content for outputs that open with <think> or have
        no tags at all."""
        body = text.lstrip()
        if not body:
            return "", ""
        if body.startswith(THINK_START):
            start = len(text) - len(body) + len(THINK_START)
            end = text.find(THINK_END, start)
            if end >= 0:
                return text[start:end], text[end + len(THINK_END):].lstrip()
            reasoning = text[start:]
            for n in range(min(len(THINK_END) - 1, len(reasoning)), 0, -1):
                if reasoning.endswith(THINK_END[:n]):
                    return reasoning[:-n], ""
            return reasoning, ""
        if THINK_START.startswith(body):
            return "", ""
        return "", body

    def extract_reasoning_content_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> Tuple[Optional[str], Optional[str]]:
        # Diff the committed split of the whole text before and after this delta: reasoning
        # that precedes </think> in the same delta, and characters held back as a possible
        # partial tag, both come out in the right part.
        r0, c0 = self._streaming_split(previous_text)
        r1, c1 = self._streaming_split(current_text)
        return r1[len(r0):] or None, c1[len(c0):] or None
