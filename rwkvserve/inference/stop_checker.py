"""
Incremental stop-string checker for RWKVServe.

Byte-safe incremental detokenization + OpenAI stop-string semantics:
- feeds tokens one at a time through an incremental UTF-8 decoder, so multi-byte
  characters that span tokens never pollute the decoded text (bytes that can never
  form a character become U+FFFD instead of raising);
- detects stop strings over the *completed* text only;
- on hit, reports how many generated tokens to keep (OpenAI spec: the output
  must not include the stop string) and the truncated text;
- reports the "safe" text length that may already be streamed to a client
  (completed length minus the longest stop string, so a partial stop is never
  streamed out).

Used by both execution paths (SchedulerCore sync loop and RWKVEngine async loop)
so stop behaves identically everywhere. Without stop strings it is just the
byte-safe detokenizer the engine streams from.
"""

import codecs
from bisect import bisect_right
from typing import Dict, List, Optional, Tuple


class IncrementalStopChecker:
    """Feed generated token ids; query hit / safe-length / truncated text.

    The text is kept as a list of decoded pieces (joined on demand by ``text``); a feed costs the new piece plus a
    stop-length overlap, not the whole text (``self.text += piece`` on an attribute copied it every token), and
    ``text_between`` reads the newly streamable part without joining everything."""

    def __init__(self, idx2token: Dict[int, bytes], stops: List[str]):
        self.idx2token = idx2token
        self.stops = [s for s in (stops or []) if s]
        self.longest = max((len(s) for s in self.stops), default=0)
        self.tokens: List[int] = []
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._parts: List[str] = []                  # completed, clean text, in pieces
        self._len: int = 0                           # len(text)
        self._tail: str = ""                         # last longest-1 chars (a stop may span the next piece)
        self.token_end_chars: List[int] = []         # completed-char count after each token
        self.hit: bool = False
        self.keep_tokens: Optional[int] = None       # generated_tokens[:keep] on hit
        self.keep_text: Optional[str] = None         # truncated text on hit

    @property
    def text(self) -> str:
        """The completed, clean text so far."""
        if len(self._parts) > 1:
            self._parts = ["".join(self._parts)]
        return self._parts[0] if self._parts else ""

    def text_between(self, start: int, end: int) -> str:
        """text[start:end], joining only the pieces from ``start`` on (cheap near the end of the text)."""
        parts, pos, i = self._parts, self._len, len(self._parts)
        while i > 0 and pos > start:
            i -= 1
            pos -= len(parts[i])
        return "".join(parts[i:])[start - pos:end - pos]

    def _append(self, piece: str) -> None:
        if piece:
            self._parts.append(piece)
            self._len += len(piece)

    def feed(self, token_id: int) -> Tuple[bool, Optional[int]]:
        """Append a token. Returns (hit, keep_tokens). keep_tokens None unless hit."""
        self.tokens.append(token_id)
        piece = self.idx2token.get(token_id)
        new = ""
        if piece:  # unknown ids (e.g. 0) decode to nothing
            # Incomplete trailing bytes stay inside the decoder until a later token completes them.
            new = self._decoder.decode(piece)
            self._append(new)
        self.token_end_chars.append(self._len)
        return self._check(new)

    def finish(self) -> str:
        """Flush bytes still waiting for a continuation (as U+FFFD) and return the final text."""
        if self.hit:
            return self.keep_text
        self._append(self._decoder.decode(b"", final=True))
        return self.text

    def _check(self, new: str) -> Tuple[bool, Optional[int]]:
        if not self.stops or self.hit or not new:
            return self.hit, self.keep_tokens
        # Only the new text (plus a stop-length overlap) can contain a first match.
        window = self._tail + new
        base = self._len - len(window)   # text index of window[0]
        found = None
        for s in self.stops:
            idx = window.find(s)
            if idx != -1 and (found is None or idx + len(s) < found[0] + len(found[1])):
                found = (idx, s)
        self._tail = window[-(self.longest - 1):] if self.longest > 1 else ""
        if found is None:
            return False, None
        cut_char = base + found[0]  # text must end before the stop string
        # last token whose completed-char end <= cut_char
        keep = bisect_right(self.token_end_chars, cut_char)
        self.hit = True
        self.keep_tokens = keep
        self.keep_text = self.text[:cut_char]
        return True, keep

    # -- queries -----------------------------------------------------------

    @property
    def safe_text_len(self) -> int:
        """How much of `text` may already be streamed without leaking a partial stop."""
        if not self.stops:
            return self._len
        return max(0, self._len - self.longest + 1)

    def truncated_text(self, full_text: str) -> str:
        """Apply stop truncation to an arbitrary full text (e.g. client-assembled)."""
        if not self.stops or not self.hit:
            return full_text
        for s in self.stops:
            idx = full_text.find(s)
            if idx != -1:
                return full_text[:idx]
        return self.full_text_prefix(full_text)

    def full_text_prefix(self, full_text: str) -> str:
        return full_text[: min(len(full_text), len(self.text))]
