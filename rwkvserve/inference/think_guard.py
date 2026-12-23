"""
Every reply that is asked to think also gets an answer.

A prompt may end with an open think block: the model writes its reasoning, the closing tag, then the answer. A model
that ends its turn inside the block leaves the client with reasoning and no answer. ``ThinkGuard`` closes the block
instead: where the turn would have ended (a stop token, or a token that completes one of the service's stop strings)
the closing tag comes, and the reply goes on with the answer. With a budget the tag also comes after that many tokens
of thinking, so a model that thinks in circles cannot spend the whole ``max_tokens`` there. After the tag the turn
cannot end before the answer has begun: a model that has already said the answer in its reasoning would otherwise often
stop right there.

Nothing else changes. The best ending token hands its logit to the tag's first token and the endings are masked, so a
greedy reply is the same, token by token, up to where it would have ended, and a reply that closes its block itself and
then says something is the same to its end.

The answer may be given its beginning (``then``): those tokens come right after the tag, whoever wrote it, and the model
goes on from there. The tag's last character is then a token of its own: a vocabulary also has tokens like ">{", which
would put the model's own beginning before the given one.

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
        self.last = int(tokenizer.encode(close[-1])[0])      # its last character alone
        stops = [s.encode("utf-8") for s in stop if s]
        ids = {int(t) for t in stop_token_ids if t is not None}
        self.always: Set[int] = ids | {t for t, piece in self.table.items() if any(s in piece for s in stops)}

        def says(t):                             # what a token still adds to the reply that it ends ("yes." of "yes.\n\n")
            return b"" if t in ids else min((self.table[t].split(s, 1)[0] for s in stops), key=len).strip()
        self.bare: Set[int] = {t for t in self.always if not says(t)}
        # A stop string may also be completed over several tokens: the ids that finish it after each of its beginnings.
        self.after: Dict[bytes, Set[int]] = {}
        for s in stops:
            for k in range(1, len(s)):
                self.after.setdefault(s[:k], set()).update(
                    t for t, piece in self.table.items() if piece.startswith(s[k:]))
        self.tail = max(len(s) for s in stops + [self.close_bytes])   # bytes of the text the guard has to remember
        self._ids: Dict[Tuple, torch.Tensor] = {}

    def endings(self, tail: bytes, device, bare: bool = False) -> torch.Tensor:
        """Ids of the tokens that would end the turn after a text ending with ``tail``; bare: without those that say
        something first."""
        begun = tuple(s for s in self.after if tail.endswith(s))
        key = (begun, bare, str(device))
        ids = self._ids.get(key)
        if ids is None:
            tokens = (self.bare if bare else self.always).union(*(self.after[s] for s in begun))
            ids = self._ids[key] = torch.tensor(sorted(tokens), dtype=torch.long, device=device)
        return ids


class ThinkGuard:
    """One reply's guard, in the engine's enforcer slot (``mask_logits`` before every sampled token, ``update`` after;
    ``mask_rows`` is ``mask_logits`` for a whole batch).

    It never ends the reply itself (``update`` returns False). budget: tokens of thinking after which the tag is
    forced (None: no limit; 0: at once). then: the tokens the answer has to begin with. closed_by: "model" (it wrote the
    tag itself), "guard" (it was about to end its turn), "budget", or None while the block is open; thinking_tokens: the
    tokens before the tag."""

    def __init__(self, tokens: ThinkTokens, budget: Optional[int] = None, then: Sequence[int] = ()):
        self.tokens, self.budget = tokens, budget
        self._then: List[int] = list(then)       # what is left of the given beginning of the answer
        self.thinking_tokens = 0
        self.closed_by: Optional[str] = None
        self.answered = False                    # the answer has begun
        self._closing: Optional[str] = None      # why the tag is being written, once the guard writes it
        self._forced: List[int] = []             # what is left of the tag
        self._moved: Optional[Tuple[torch.Tensor, int]] = None   # [i]: the tag's first token stands in for an ending
        self._tail = b""

    def _rest_of_tag(self) -> List[int]:
        """The tag's tokens still to come: the model may have begun it itself."""
        close = self.tokens.close
        for k in range(len(close) - 1, 0, -1):
            if self._tail.endswith(b"".join(self.tokens.table[t] for t in close[:k])):
                return close[k:]
        return list(close)

    def _after_tag(self, text: bytes) -> None:
        """text: all that has come after the tag. The answer has begun once it holds more than white space and the
        beginning of a stop string (which the turn may still end with)."""
        self._tail = text
        begun = next((k for k in range(len(text)) if text[k:] in self.tokens.after), len(text))
        self.answered = not self._then and bool(text[:begun].strip())

    def _next(self, device) -> Optional[Tuple]:
        """What the next token's logits need: None (nothing), ("force", the only token that may come), ("mask", ids that
        may not) or ("move", ids that may not and hand their best logit to the tag's first token)."""
        if self.answered:
            return None
        if self.closed_by is not None:           # no ending without an answer
            return ("force", self._then[0]) if self._then else \
                ("mask", self.tokens.endings(self._tail, device, bare=True))
        if self._then and self._tail.endswith(self.tokens.close_bytes[:-1]):
            return "force", self.tokens.last
        if not self._forced and self.budget is not None and self.thinking_tokens >= self.budget:
            self._closing, self._forced = "budget", self._rest_of_tag()
        if self._forced:
            return "force", self._forced[0]
        endings = self.tokens.endings(self._tail, device)
        return ("move", endings) if endings.numel() else None

    @staticmethod
    def _apply(do: str, what, logits: torch.Tensor, guards: Sequence["ThinkGuard"]) -> None:
        """What ``_next`` says, in place on logits [n, V], for the n guards it says the same of."""
        if do == "force":
            logits.fill_(float("-inf"))
            logits[:, what] = 0.0
            return
        ending = logits.index_select(1, what).amax(1) if do == "move" else None
        logits.index_fill_(1, what, float("-inf"))
        if ending is not None:
            first = logits[:, guards[0].tokens.close[0]]
            moved = ending > first               # read only if this token is sampled: no extra device sync per step
            first.copy_(torch.maximum(first, ending))
            for i, guard in enumerate(guards):
                guard._moved = (moved, i)

    def mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """logits: [V]. Returned as they are once the answer has begun."""
        step = self._next(logits.device)
        if step is None:
            return logits
        out = logits[None].clone()
        self._apply(*step, out, [self])
        return out[0]

    @staticmethod
    def mask_rows(guards: Sequence["ThinkGuard"], logits: torch.Tensor, rows: Sequence[int]) -> None:
        """``mask_logits`` of guards[k] on logits[rows[k]] for every k, in place on logits [n, V]. Replies at the same
        point share their device operations, so a batch of thinking replies costs what two or three of them do."""
        groups: Dict[Tuple, Tuple] = {}
        for guard, row in zip(guards, rows):
            step = guard._next(logits.device)
            if step is not None:
                do, what = step                  # (the tensors of ids are kept by the ThinkTokens: one per set)
                key = (do, what if do == "force" else id(what), id(guard.tokens))
                members = groups.setdefault(key, (step, [], []))
                members[1].append(guard)
                members[2].append(row)
        for step, members, at in groups.values():
            if at == list(range(logits.shape[0])):
                ThinkGuard._apply(*step, logits, members)
            else:
                # Pinned: a plain copy would wait for the decode step that is still running on the GPU.
                index = torch.tensor(at, pin_memory=logits.is_cuda).to(logits.device, non_blocking=True)
                part = logits.index_select(0, index)
                ThinkGuard._apply(*step, part, members)
                logits.index_copy_(0, index, part)

    def update(self, token_id: int) -> bool:
        if self.answered:
            return False
        if self.closed_by is not None:
            del self._then[:1]
            self._after_tag(self._tail + (self.tokens.table.get(token_id) or b""))
            return False
        if self._forced:
            self._forced.pop(0)
        elif token_id == self.tokens.close[0] and self._moved is not None and bool(self._moved[0][self._moved[1]]):
            self._closing, self._forced = "guard", self.tokens.close[1:]
        else:
            self.thinking_tokens += 1
        piece = self.tokens.table.get(token_id) or b""
        self._tail = (self._tail + piece)[-(self.tokens.tail + len(piece)):]
        if self.tokens.close_bytes in self._tail:
            self._after_tag(self._tail.split(self.tokens.close_bytes, 1)[1])   # a token may hold the tag's end and more
            self.closed_by = self._closing or "model"
            if self._closing is None:            # the tag's own tokens are not thinking
                self.thinking_tokens = max(0, self.thinking_tokens - len(self.tokens.close))
        return False
