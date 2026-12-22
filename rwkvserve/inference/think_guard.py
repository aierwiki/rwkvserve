"""
Every reply that is asked to think also gets an answer.

A prompt may end with an open think block: the model writes its reasoning, the closing tag, then the answer. A model
that ends its turn inside the block leaves the client with reasoning and no answer. ``ThinkGuard`` closes the block
instead: where the turn would have ended (a stop token, or a token that completes one of the service's stop strings)
the closing tag comes, and the reply goes on with the answer. With a budget the tag also comes after that many tokens
of thinking, so a model that thinks in circles cannot spend the whole ``max_tokens`` there.

Nothing else changes. The best ending token hands its logit to the tag's first token and the endings are masked, so a
greedy reply is the same, token by token, up to where it would have ended, and a reply that closes its block itself is
the same to its end.

It is not tied to a model or a prompt format: the tokenizer, the tag, the stop strings and the stop tokens are
arguments. Stop strings a client sends with its request are the client's: they end the reply wherever they appear.
"""

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch

THINK_CLOSE = "</think>"


class ThinkTokens:
    """What the guard has to know about a tokenizer and a service's endings: computed once, shared by all requests.

    tokenizer: one with a byte table (``idx2token``). stop: the service's own stop strings; stop_token_ids: its stop
    tokens, the end-of-text token included (None entries are ignored)."""

    def __init__(self, tokenizer, stop: Sequence[str] = (), stop_token_ids: Iterable[Optional[int]] = (),
                 close: str = THINK_CLOSE):
        self.table: Dict[int, bytes] = tokenizer.idx2token
        self.close_bytes = close.encode("utf-8")
        self.close: List[int] = [int(t) for t in tokenizer.encode(close)]
        stops = [s.encode("utf-8") for s in stop if s]
        self.always: Set[int] = {int(t) for t in stop_token_ids if t is not None}
        self.always.update(t for t, piece in self.table.items() if any(s in piece for s in stops))
        # A stop string may also be completed over several tokens: the ids that finish it after each of its beginnings.
        self.after: Dict[bytes, Set[int]] = {}
        for s in stops:
            for k in range(1, len(s)):
                self.after.setdefault(s[:k], set()).update(
                    t for t, piece in self.table.items() if piece.startswith(s[k:]))
        self.tail = max(len(s) for s in stops + [self.close_bytes])   # bytes of the text the guard has to remember
        self._ids: Dict[Tuple, torch.Tensor] = {}

    def endings(self, tail: bytes, device) -> torch.Tensor:
        """Ids of the tokens that would end the turn after a text ending with ``tail``."""
        begun = tuple(s for s in self.after if tail.endswith(s))
        key = (begun, str(device))
        ids = self._ids.get(key)
        if ids is None:
            tokens = self.always.union(*(self.after[s] for s in begun))
            ids = self._ids[key] = torch.tensor(sorted(tokens), dtype=torch.long, device=device)
        return ids


class ThinkGuard:
    """One reply's guard, in the engine's enforcer slot (``mask_logits`` before every sampled token, ``update`` after).

    It never ends the reply itself (``update`` returns False). budget: tokens of thinking after which the tag is
    forced (None: no limit; 0: at once). closed_by: "model" (it wrote the tag itself), "guard" (it was about to end
    its turn), "budget", or None while the block is open; thinking_tokens: the tokens before the tag."""

    def __init__(self, tokens: ThinkTokens, budget: Optional[int] = None):
        self.tokens, self.budget = tokens, budget
        self.thinking_tokens = 0
        self.closed_by: Optional[str] = None
        self._closing: Optional[str] = None      # why the tag is being written, once the guard writes it
        self._forced: List[int] = []             # what is left of the tag
        self._moved: Optional[torch.Tensor] = None   # whether the tag's first token stands in for an ending
        self._tail = b""

    def _rest_of_tag(self) -> List[int]:
        """The tag's tokens still to come: the model may have begun it itself."""
        close = self.tokens.close
        for k in range(len(close) - 1, 0, -1):
            if self._tail.endswith(b"".join(self.tokens.table[t] for t in close[:k])):
                return close[k:]
        return list(close)

    def mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """logits: [V]. Returned as they are once the block is closed."""
        if self.closed_by is not None:
            return logits
        if not self._forced and self.budget is not None and self.thinking_tokens >= self.budget:
            self._closing, self._forced = "budget", self._rest_of_tag()
        if self._forced:
            out = torch.full_like(logits, float("-inf"))
            out[self._forced[0]] = 0.0
            return out
        endings = self.tokens.endings(self._tail, logits.device)
        if not endings.numel():
            return logits
        first = self.tokens.close[0]
        ending = logits[endings].max()
        out = logits.index_fill(0, endings, float("-inf"))
        self._moved = ending > out[first]        # read only if this token is sampled: no extra device sync per step
        out[first] = torch.maximum(out[first], ending)
        return out

    def update(self, token_id: int) -> bool:
        if self.closed_by is not None:
            return False
        if self._forced:
            self._forced.pop(0)
        elif token_id == self.tokens.close[0] and self._moved is not None and bool(self._moved):
            self._closing, self._forced = "guard", self.tokens.close[1:]
        else:
            self.thinking_tokens += 1
        piece = self.tokens.table.get(token_id) or b""
        self._tail = (self._tail + piece)[-(self.tokens.tail + len(piece)):]
        if self.tokens.close_bytes in self._tail:
            self.closed_by = self._closing or "model"
            if self._closing is None:            # the tag's own tokens are not thinking
                self.thinking_tokens = max(0, self.thinking_tokens - len(self.tokens.close))
        return False
