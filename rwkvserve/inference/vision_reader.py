"""Serving runner for question-first vision reader models (config.json ``model_type: "rwkv7_vision_reader"``).

The model (``rwkvtune.vision.reader``): frozen official RWKV-7 + frozen Qwen3.5 vision tower + a trained reader that
turns the tower features into image embeddings after reading the question through the frozen RWKV, adds
state-channel vectors (and optionally an image-position LoRA) at image positions, and puts learned prefix vectors
before "User:" of an image message. Everything extra acts at image positions only, so every text token, before or
after an image, runs the original weights. Serving uses that: the runner prefills up to the end of the last image
segment (tower, reader, one RWKV pass with the image context) and the engine continues from that state like any
text request (rest of the prompt, decoding, later turns). The sequence format and the reader passes come from
``VisionReaderRWKV`` itself (one implementation shared with training); this module only lays several messages,
images and a starting state out as one input sequence.

Conversation format (``render``), each piece tokenized on its own exactly as in training:
  user, text only:            "User: {q}"
  user, text before images:   [prefix] "User: {q}" ("\\n<image>" [K first look][K2 second look] "</image>")... "\\n{q}"
                              (the reader sees q; the delivered "qiq" format; a recipe with question_after off
                              ends at the last "</image>": the "plain" format)
  user, image first:         [prefix] "User:" (image segment)... ["\\n{text}"]   (the reader does not see the text)
  user, image first, re-read: [prefix] "User:" (image segment)... "\\n{text}" (image segment)... "\\n{text}"
                              (``render(reread=True)``: the image-first sequence, then what the question-first
                              layout puts after "User: {q}": every image once more, this time read with the text,
                              and the text again unless the recipe's question_after is off)
  user, text only, follow-up re-read: [prefix] "User: {q}" (image segment)... "\\n{q}"
                              (``render(reread_followup=...)``, the question being asked, when it comes without images
                              of its own after a message with images: the question-first layout of a message that
                              brings those images after its text, so the reader reads them again, this time with q;
                              "\\n{q}" unless the recipe's question_after is off. Which images: those of the most
                              recent user message that had images ('last'), the N most recent distinct ones (a
                              number), every distinct one ('all'), or what the question says ('auto', the chat
                              service's default: "in the second screenshot"). Once it is answered it stands in the
                              conversation as text)
  then                        "\\n\\nAssistant: <think></think" ">"   (">" is forced; generation starts after it)
  earlier assistant replies:  "{content}\\n\\n" right after that forced ">"
Trained: one image in the first user message, with or without text, and text-only later turns.
NOT trained yet (served with the same rules, quality unknown): several images in one message (one segment per
image in order, the reader per image sees the message's joined text), images in a later turn (the prefix goes
right before that turn's "User:"), system messages ("System: {content}\\n\\n" first), thinking mode (assistant
marker "\\n\\nAssistant: <think" then the forced ">"; a reply cannot end inside the block: rwkvserve.inference.think_guard), and the
re-read layout (an image that came before its question is read a second time once the question is known: the tower
runs once per image, the reader twice, and the image is in the sequence twice; rwkvtune trains it with --reread-frac,
the same sequence: tests/test_vision_reader_reread_training.py), and the follow-up re-read (an image shared in an
earlier turn is read once more for a later question that comes without images, with that question: a reader pass
and the image's positions per follow-up turn; the tower runs once per distinct image of a prefill; rwkvtune trains it
with --followup, the same sequence: tests/test_vision_reader_conversation.py).
``render`` lays out neither re-read unless asked; the chat service (rwkvserve.api.reader_chat) asks for both by
default, the follow-up re-read ('last') and the same-message re-read (a reader trained with --reread-frac gains from
it: the numbers are in that module's docstring): both are server settings and request fields.
Strip order (the recipe's ``reread_strip`` W, rwkvtune's --reread-strip; ``render(reread_strip=W)`` overrides it, e.g.
to try widths on a checkpoint trained without one): the second reading of an image, the one with the question, of both
re-read layouts is laid out in vertical strips of W columns instead of row by row (``modules.strip_order``; W = 1:
column by column). The reader's vectors and every count are the same, only the order RWKV reads them in changes; its
key says W, so a cached state is never taken for another order's. 0 (a recipe without it): everything as before.
Image numbers (a recipe with ``image_numbers``, rwkvtune's --image-numbers): the reader is told which image of the layout's
images it reads, "[Image 2 of 3]" before the question it sees (alone where it sees none); an image on its own: nothing. Only
the reader's question changes, the prompt does not; the image's key carries it like the question.
The conversation before the message (a recipe with ``context``, rwkvtune's --context): the reader is given the latest
turns before an image's message (``VisionReaderRWKV.context_ids``: at most that many tokens, the last one always, long
texts cut in the middle) in front of the question it sees, marked as what was said before. "And in 2020?", or a
screenshot that comes as the result of a call, does not say what to look for; the turn before it does. Every reading of
a message with turns before it gets them, the prompt does not change, and neither does the image's key: those turns
stand before it in the prompt.
Images of one view (a reader with ``changes``, rwkvtune's --image-changes): an image is compared with the up to
``CHANGES_WITHIN`` images of its size shown before it, in its own message or an earlier one (a screenshot after an action, the
next version of a page); when it shows the view of one of them again, the reader gets its features with what is different
marked (``modules.ImageChanges``). Trained on images of one message. A re-reading compares as the first reading did. The
earlier images stand before it in the prompt, so its key needs no more than their own; continuing from a cached state runs
the tower on them once more.
Without any image the prompt is plain text and goes through the engine exactly like the base model.
Learned image boundary (a reader with ``boundary``, rwkvtune's --boundary): the inputs at the positions of
"\\n<image>" and "</image>" are the reader's trained vectors instead of those tokens' embeddings, for every image
segment, as in training. The rendering then has one ("open", n) / ("close", n) entry in place of each delimiter's n
token ids (the same positions), and the image segment the runner prefills ends after its closing vectors: the engine
embeds token ids only. A reader without them is rendered and served exactly as before.

Serving several requests (``prefill_batch`` / ``PrefillBatcher``): the image prefills of all requests waiting at a
moment run as one batch in a worker thread, on its own CUDA stream on GPUs, so they overlap the engine's decode steps
(event-loop thread, default stream). In a batch: one tower call for the distinct images; the reader passes
(``VisionReaderRWKV.read_images``: question pass, first look, second look) for the distinct (image, question) pairs in
a few right-padded groups of similar length (padding is harmless there: only positions before it are read); and the
final RWKV pass, which must end at each request's own last position, over common-length segments: all requests run
together up to the shortest one's end, it leaves the batch with its state, the rest continue (exact chunked
recurrence: no padding ever enters a state). Decoding and preprocessing of the images run before that, in the
request's own executor thread (``load_images``). The states then cross to the engine's stream after the prefill
stream has finished (``record_stream`` keeps the allocator from reusing them early).

Pipeline parallelism (``from_pretrained(pipeline=[devices])``, rwkvserve.models.rwkv7.pipeline): the RWKV layers are
split across the devices; the tower, the reader and the prefix vectors sit on the first one, with the embedding. The
reader passes and the final pass run through the split model (its image contexts are mirrored on each stage's device,
the question pass's hidden states come back to the first device); every state is per layer on its layer's device. The
prefill batches get a side stream on every device.
"""

import asyncio
import base64
import binascii
import collections
import concurrent.futures
import contextlib
import hashlib
import json
import os
import threading
import time
import warnings
from dataclasses import dataclass, field, replace
from io import BytesIO
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch

READER_MODEL_TYPE = "rwkv7_vision_reader"
STOP = "\n\n"
CHANGES_WITHIN = 4   # images of its size shown before it that an image is compared with (a reader with ``changes``)
# The follow-up re-read as a setting (render's reread_followup, ModelConfig.reader_reread_followup, serve
# --reader-reread-followup, a chat request's "reread_followup"): off, which earlier images a follow-up question
# re-reads, or how many of the most recent distinct ones (``followup_setting``). "auto": as "last", unless the question
# speaks of others
FOLLOWUP_SETTINGS = ("off", "last", "auto", "all")
AUTO_IMAGES = 8      # "auto": the most of them read again for a question about several or earlier ones


def followup_setting(value, name: str = "reread_followup"):
    """A follow-up re-read setting -> "off", "last", "auto", "all" or a number of images: one of those names, a whole number
    from 1 on (also as text: a command line's), or a boolean (True = "auto"; YAML reads a bare off / on as a boolean).
    ValueError for anything else."""
    if isinstance(value, bool):
        return "auto" if value else "off"
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if value in FOLLOWUP_SETTINGS if isinstance(value, str) else isinstance(value, int) and value >= 1:
        return value
    raise ValueError(f"{name} must be one of 'off', 'last', 'auto', 'all' or a number of images from 1 on, not {value!r}")


def strip_setting(value, name: str = "reread_strip") -> int:
    """A strip width (columns; 0 = row by row) as given in a request or an option. ValueError for anything else."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a number of columns (0 or more), not {value!r}")
    return value


def is_reader_checkpoint(path) -> bool:
    config = os.path.join(str(path), "config.json")
    if not os.path.isfile(config):
        return False
    with open(config, encoding="utf-8") as f:
        return json.load(f).get("model_type") == READER_MODEL_TYPE


def official_tokenizer():
    """The RWKV world tokenizer with "\\n\\n" as EOS (what the reader was trained with)."""
    from rwkvserve.data.tokenizers import RWKVTokenizer
    vocab = os.path.join(os.path.dirname(__file__), "..", "data", "tokenizers", "vocab", "rwkv_vocab_v20230424.txt")
    return RWKVTokenizer(os.path.normpath(vocab), eos_token=STOP)


def _image_payload(url: str) -> Tuple[bytes, str]:
    """Bytes of an inline image data URL, with the limits of api/vision_chat.decode_image (MAX_IMAGE_BYTES)."""
    from rwkvserve.api.vision_chat import IMAGE_TYPES, check_payload_size
    prefix, _, data = url.partition(",")
    if prefix not in IMAGE_TYPES or not data:
        raise ValueError("Use a PNG, JPEG or WebP image data URL")
    check_payload_size(data)
    try:
        payload = base64.b64decode(data, validate=True)
    except binascii.Error as error:
        raise ValueError("Invalid inline image") from error
    check_payload_size(data, payload)
    return payload, IMAGE_TYPES[prefix]


@dataclass
class ImageRef:
    url: str
    sha: str
    question: str          # what the reader sees ("" when blind)
    blind: bool
    size: Tuple[int, int]  # (width, height) from the header
    strip: int = 0         # columns per strip of a re-read's second reading (0: row by row)
    place: str = ""        # what the reader is told before the question: which of the layout's images this is
    earlier: Tuple[str, ...] = ()   # the images (sha256) shown before it that it is compared with, latest last
    past: Tuple[int, ...] = ()      # the conversation before its message as the reader gets it (token ids)

    @property
    def told(self) -> str:
        """All the reader sees in words: the place and the question."""
        return f"{self.place} {self.question}".rstrip() if self.place else self.question

    @property
    def reading(self) -> Tuple:
        """What its reading depends on: readings of a batch that agree in it are done once."""
        return self.sha, self.question, self.blind, self.strip, self.place, self.earlier, self.past


@dataclass
class Rendered:
    """A conversation as one model input sequence.

    keys: one entry per input unit, also the State Cache key: a token id, ("prefix", P) for the learned prefix
    vectors, ("image", sha256, words seen by the reader: ``ImageRef.told``) for an image's embeddings (first + second look:
    ``ReaderRunner.image_positions``; one read in strips of W columns has W as a fourth entry), and for a reader with
    learned image boundary vectors ("open", n) / ("close", n) for the n vectors that stand in for an image delimiter's
    n tokens.
    """
    keys: List[Any]
    images: List[ImageRef] = field(default_factory=list)
    image_at: Dict[int, int] = field(default_factory=dict)  # key index -> images index
    last_image_end: int = 0   # keys[:last_image_end] need the runner (the last image, and its closing boundary
    #                           vectors when the reader has them); the rest is plain text
    positions: int = 0        # model input positions of the whole prompt (usage)
    lasting: int = 0          # > 0: the last message re-reads earlier images, which later prompts of the conversation
    #                           do not repeat: they start with keys[:lasting] (all before that message), not with keys


@dataclass
class PrefillJob:
    """One request's image prefill: the RWKV state after ``rendered.keys[:end]`` (default: the end of the last image
    segment; up to len(keys) to include text after it), from ``state`` (the state after keys[:start]; None = zero
    state). pixels: {sha256: ReaderRunner.load_images output} already decoded."""
    rendered: Rendered
    start: int = 0
    state: Optional[List[Dict[str, torch.Tensor]]] = None
    pixels: Optional[Dict[str, Any]] = None
    end: Optional[int] = None

    @property
    def stop(self) -> int:
        end = self.rendered.last_image_end if self.end is None else self.end
        if not self.rendered.last_image_end <= end <= len(self.rendered.keys):
            raise ValueError(f"Prefill end {end} is not between the last image and the end of the prompt")
        return end


def _env_flag(name, default=True):
    return os.environ.get(name, "1" if default else "0") not in ("0", "false", "False", "")


def _key_positions(key) -> int:
    """Model input positions of a rendered key other than an image's embeddings (those: ``image_positions``): 1 for
    a token id, n for ("prefix", n) / ("open", n) / ("close", n) learned vectors."""
    if isinstance(key, int):
        return 1
    return 0 if key[0] == "image" else key[1]


class ImagePositionsWarning(RuntimeWarning):
    """The reader returned a different number of embeddings for an image (first look, second look) than
    ``ReaderRunner.image_positions`` predicted from its header. The prediction comes from the functions the reading
    uses, so this is a bug; it makes usage.prompt_tokens and the batcher's position budget wrong (the prefill itself
    uses the embeddings actually read). The tests turn it into an error."""


class ReaderRunner:
    """Renders chat messages in the reader's training format and prefills image segments into an RWKV state."""

    max_images = 64          # image readings per conversation (the server's reader_max_images; until 2026-12-23: 16)
    batch_images = 16        # images per batched prefill, and per tower call
    batch_positions = 32768  # final-pass positions per batched prefill
    pass_tokens = 16384      # rows x positions per RWKV call inside a batch (activation memory)
    group_overhead = 2048    # reader groups: one more group costs about this many padded positions
    tail_tokens = 512        # text after the last image the service prefills with the images (see prefill_end)

    def __init__(self, vr, device=None, *, batch_prefill=None, prefill_stream=None, linger=0.0):
        """vr: rwkvtune.vision.reader.VisionReaderRWKV built on rwkvserve's RWKV7Model.
        batch_prefill: batch the image prefills of concurrent requests (default; RWKVSERVE_READER_BATCH=0: one at a
            time, as before). prefill_stream: run them on their own CUDA stream (default on GPUs;
            RWKVSERVE_READER_STREAM=0: the default stream). linger: seconds a batch waits for more requests."""
        self.vr = vr
        self.device = torch.device(device) if device is not None else vr.device
        self._lock = threading.Lock()   # one multimodal prefill at a time (tower and reader memory)
        self.batch_prefill = _env_flag("RWKVSERVE_READER_BATCH") if batch_prefill is None else bool(batch_prefill)
        if prefill_stream is None:
            prefill_stream = _env_flag("RWKVSERVE_READER_STREAM")
        self.prefill_stream = bool(prefill_stream) and self.device.type == "cuda"
        self.linger = linger
        self._batcher = None

    @classmethod
    def from_pretrained(cls, path, *, device="cpu", dtype=None, pipeline=None, pipeline_layers=None):
        """pipeline: devices to split the RWKV layers across (pipeline parallelism; the tower and the reader go to the
        first one, which replaces ``device``); pipeline_layers: layers per device (default: balanced by parameter
        bytes, the tower and reader counted with the first device)."""
        try:
            from rwkvtune.vision.reader.export import load_reader_parts
            from rwkvtune.vision.reader.model import VisionReaderRWKV
            from rwkvtune.vision.reader.tower import Tower
        except ImportError as error:
            raise ImportError("Vision reader checkpoints require rwkvtune with rwkvtune.vision.reader") from error
        from rwkvserve.models import AutoModel
        from rwkvserve.utils.device import initialize_device

        if pipeline:
            device = pipeline[0]
        initialize_device(device)
        device = torch.device(device)
        if dtype is None:
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        _, reader, recipe, text_model, tower_dir = load_reader_parts(path, device)
        # pipeline: loaded on the CPU, then each part to its device (the whole model may not fit on one)
        model = AutoModel.from_pretrained(text_model, device="cpu" if pipeline else device,
                                          dtype=dtype).eval().requires_grad_(False)
        tower = Tower(tower_dir, min_pixels=recipe.min_pixels, max_pixels=recipe.max_pixels).to(device)
        if pipeline:
            from rwkvserve.models.rwkv7.pipeline import apply_pipeline
            extra = sum(t.numel() * t.element_size() for m in (reader, tower) if isinstance(m, torch.nn.Module)
                        for t in m.parameters())
            apply_pipeline(model, pipeline, pipeline_layers, first_extra_bytes=extra)
        return cls(VisionReaderRWKV(model, tower, official_tokenizer(), reader, recipe).eval(), device)

    def warm_up(self) -> bool:
        """Read one small picture and drop the state, before the first request (the server's loader calls it). On a GPU
        the kernels that are built on first use (the vision tower's, the RWKV pass over an image segment's) are built
        then: on a machine that had not built them yet the first request waited about a minute and a half for them
        (an L4, 2026-12-23), longer than many clients wait. Nothing is kept: no state, no State Cache entry. Returns
        whether it read (not on the CPU: nothing is built there on first use)."""
        if self.device.type != "cuda":
            return False
        self.prefill(self.render(warm_up_messages()))
        return True

    @property
    def model(self):
        return self.vr.rwkv

    @property
    def devices(self) -> List[torch.device]:
        """Every device the runner computes on (pipeline parallelism: the stage devices, the first is ``device``)."""
        plan = getattr(self.vr.rwkv, "pipeline", None)
        return [self.device] if plan is None else list(dict.fromkeys(plan.devices))

    @property
    def tokenizer(self):
        return self.vr.tok

    # ------------------------------------------------------------------ rendering
    def render(self, messages, think: bool = False, reread: bool = False, reread_followup=False,
               reread_strip: Optional[int] = None) -> Rendered:
        """OpenAI chat messages -> Rendered (raises ValueError for requests the format cannot express).
        reread: a user message whose images come before its text has every image twice: read without the text where
        it stands, and once more, read with the text, after the text (the module docstring's re-read layout). Every
        other message, and every message without it, is rendered as before.
        reread_followup: False (default: every message as before; also None or "off"), or a ``followup_setting`` (the
        chat service passes its own, "auto" by default: rwkvserve.api.reader_chat). When the last message, the question
        to be answered, has text and no images of its own and stands after a message with images, it is laid out as a
        question-first message that brings those images after its text (the module docstring's follow-up re-read): the
        images of the most recent user message that had images ("last"), the N most recent distinct ones (a number) or
        every distinct one ("all"), in order of first appearance; "auto": the ones the question names by number ("in the
        second screenshot"), the ``AUTO_IMAGES`` most recent when it speaks of several or of earlier ones, else as "last"
        (``image_mentions``; a question that does not say goes on with what the ones before it spoke of, back to the last
        message with images). A follow-up question that has been answered stands in the conversation as the text it was:
        every image is in the prompt where it was sent, and once more with the question that is being asked. (Until 2026-12-24 every follow-up of a conversation kept its re-readings: they
        used up ``max_images``, after some 60 questions nothing was read again without a word about it, and the model
        saw one image read with many questions; training knows one.) The re-readings count toward ``max_images`` after
        the images of the conversation: the most recent ones that fit are read again, and when none fits the message is
        text, as without the option, so a follow-up question never fails because of the limit. ``Rendered.lasting``
        says where the part that the conversation's next prompt repeats ends. With a recipe's image numbers the images
        keep the numbers of the whole conversation when several are read again out of more. The images are not
        inspected again (one header read per URL and rendering); the prefill runs the tower once per distinct image.
        reread_strip: columns per vertical strip of the readings these two layouts add (the module docstring's strip
        order; 0: row by row). None: the recipe's, what the reader was trained with. No other reading changes."""
        from rwkvtune.vision.reader import model as reader_model
        from rwkvtune.vision.reader.model import ASSISTANT_THINK, clean_question

        followup = "off" if reread_followup is None else followup_setting(reread_followup)
        vr, tok = self.vr, self.vr.tok
        strip = vr.recipe.reread_strip if reread_strip is None else strip_setting(reread_strip)
        numbers = getattr(vr.recipe, "image_numbers", False)   # an older rwkvtune does not know it
        hears = getattr(vr.recipe, "context", 0) > 0           # the reader is given the conversation before a message
        compares = getattr(vr.reader, "changes", None) is not None
        compared: Dict[str, Tuple[str, ...]] = {}   # per image URL: what its latest showing is compared with
        before: List[ImageRef] = []                 # the images of the conversation so far, one entry per showing
        P = 0 if vr.reader.prefix is None else vr.reader.prefix.shape[0]
        # learned image boundary vectors: one key per delimiter, standing for as many positions as its tokens
        learned = vr.reader.boundary is not None
        opener = [("open", len(vr.ids_open))] if learned else vr.ids_open
        closer = [("close", len(vr.ids_close))] if learned else vr.ids_close
        forced = tok.encode(vr.recipe.answer_prefix)
        turns = _merge(messages)
        if not turns or turns[-1][0] != "user":
            raise ValueError("The last message must be a user message")
        out = Rendered(keys=[])
        keys = out.keys
        seen_urls: Dict[str, ImageRef] = {}
        shown: List[List[str]] = []   # the image URLs of every user message so far that had images (reread_followup)
        said: List[Tuple[str, str]] = []   # the turns before this one: (question, answer)
        asked = ""                         # the text of the latest user message
        since: List[str] = []              # the texts of the user messages after the latest one with images
        for i, (role, parts) in enumerate(turns):
            texts = [t for kind, t in parts if kind == "text" and t.strip()]
            urls = [t for kind, t in parts if kind == "image"]
            text = clean_question("\n".join(texts))
            last = i == len(turns) - 1
            again, places = False, None   # again: a follow-up re-read, this turn's images were read before
            if role == "user":
                since = [] if urls else since + [text]
            if role == "user" and urls:
                shown.append(urls)
            elif role == "user" and last and followup != "off" and text and shown:
                # The question to be answered is a follow-up: the earlier images come with it, after its text (the parts
                # only say where the text is: first, so the question-first layout below).
                urls, places = self._followup_urls(shown, followup, self.max_images - len(out.images), since)
                again = bool(urls)
                out.lasting = len(keys) if urls else 0
            if role == "system":
                if i != 0:
                    raise ValueError("System messages are only supported at the start of the conversation")
                if urls:
                    raise ValueError("Images are only supported in user messages")
                keys += tok.encode("System: " + text + STOP)   # untrained
            elif role == "assistant":
                if urls:
                    raise ValueError("Images are only supported in user messages")
                if i == 0 or turns[i - 1][0] != "user":
                    raise ValueError("An assistant message must follow a user message")
                keys += tok.encode(text + STOP)
                said.append((asked, text))
            else:
                asked = text
                if not urls:
                    if not text:
                        raise ValueError("A nonempty user message is required")
                    keys += tok.encode("User: " + text)
                else:
                    first = next(kind for kind, t in parts if kind == "image" or t.strip())
                    image_first = first == "image"   # the reader reads the images without the question
                    if P:
                        keys.append(("prefix", P))
                    keys += tok.encode("User:" if image_first else "User: " + text)
                    # One pass over the images per reading: as they came and, with reread, once more after the text
                    # of an image-first message, this time read with it.
                    readings = [image_first] + ([False] if reread and image_first and text else [])
                    if not numbers:
                        places = [""] * len(urls)
                    elif places is None:
                        places = reader_model.image_places(len(urls))
                    past = tuple(vr.context_ids(said)) if hears and said else ()
                    earlier = [compared.get(url, ()) for url in urls]   # images read again: as when they were shown
                    if compares and not again:
                        for n, url in enumerate(urls):
                            if url not in seen_urls:
                                seen_urls[url] = self._inspect(url)
                            compared[url] = earlier[n] = self._same_size(seen_urls[url], before)
                            before.append(seen_urls[url])
                    for reading, blind in enumerate(readings):
                        seen = "" if blind else text
                        W = strip if reading or again else 0
                        for url, place, others in zip(urls, places, earlier):
                            if len(out.images) == self.max_images:
                                raise ValueError(
                                    f"Use up to {self.max_images} images per conversation: this server reads at most "
                                    f"that many and can be started with more "
                                    f"(rwkvserve --reader-max-images N, or reader_max_images in the model YAML)")
                            if url not in seen_urls:
                                seen_urls[url] = self._inspect(url)
                            ref = seen_urls[url]
                            keys += opener
                            out.image_at[len(keys)] = len(out.images)
                            ref = ImageRef(url, ref.sha, seen, blind, ref.size, W, place, others, past)
                            out.images.append(ref)
                            keys.append(("image", ref.sha, ref.told, W) if W else ("image", ref.sha, ref.told))
                            out.last_image_end = len(keys)
                            keys += closer
                            if learned:   # the closing vectors are inputs the runner places, not token ids
                                out.last_image_end = len(keys)
                        if text and (blind or vr.recipe.question_after):
                            keys += tok.encode("\n" + text)   # recipe.question_after off: the "plain" format
                keys += (tok.encode(ASSISTANT_THINK) if last and think else list(vr.ids_asst)) + forced
        out.positions = sum(map(_key_positions, keys))
        out.positions += sum(sum(self.image_positions(ref.size)) for ref in out.images)
        return out

    def _same_size(self, ref: ImageRef, before: List[ImageRef]) -> Tuple[str, ...]:
        """The last ``CHANGES_WITHIN`` of the images shown before ``ref`` that have its feature grid, latest last."""
        grid = lambda r: self.vr.tower.grid_size(SimpleNamespace(width=r.size[0], height=r.size[1]))   # noqa: E731
        return tuple(b.sha for b in before if grid(b) == grid(ref))[-CHANGES_WITHIN:]

    @staticmethod
    def _followup_urls(shown: List[List[str]], mode, room: int, texts=()) -> Tuple[List[str], List[str]]:
        """The images a follow-up question re-reads (``render``'s reread_followup) and what the reader is told each one
        is (a recipe's image numbers): those of the last message that had images ("last"), the ``mode`` most recent
        distinct ones so far or every distinct one ("all"), at most ``room`` of them, the most recent ones (none: []).
        "auto": what the question says, the last of ``texts`` (the user's messages since the latest images). A number means
        the same whether one counts the conversation's images or a message's when every message had one or only one
        message had any; otherwise, and for a number there is no image for, the most recent ones are read, as for a
        question about several."""
        from rwkvtune.vision.reader.model import image_places

        from rwkvserve.inference.image_mentions import LATEST, spoken_of

        every = [u for message in shown for u in message]     # an image shown twice counts twice
        urls = list(dict.fromkeys(every))
        if mode == "auto":
            named = spoken_of(texts) if len(urls) > 1 else LATEST
            if isinstance(named, list) and named[-1] <= len(every) and (len(shown) == 1 or max(map(len, shown)) == 1):
                some = {every[k - 1]: image_places(len(every))[k - 1] for k in named[-room:]} if room > 0 else {}
                return list(some), list(some.values()) if len(some) > 1 else [""] * len(some)
            mode = "last" if named == LATEST else AUTO_IMAGES
        if mode == "last":
            urls = shown[-1]
        most = room if isinstance(mode, str) else min(mode, room)
        some = urls[max(0, len(urls) - most):] if most > 0 else []
        return some, image_places(len(urls))[-len(some):] if len(some) > 1 else [""] * len(some)

    def _inspect(self, url) -> ImageRef:
        from PIL import Image, UnidentifiedImageError
        from rwkvserve.api import vision_chat

        payload, fmt = _image_payload(url)
        try:
            with Image.open(BytesIO(payload)) as image:   # header only
                if image.format != fmt or image.width * image.height > vision_chat.MAX_IMAGE_PIXELS:
                    raise ValueError("Image format or dimensions do not match the accepted limits")
                size = vision_chat.shown_size(image)   # as decode_image turns it
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError("Invalid inline image") from error
        return ImageRef(url, hashlib.sha256(payload).hexdigest(), "", False, size)

    def image_positions(self, size) -> Tuple[int, int]:
        """(first look, second look) embeddings the reader returns for an image of this (width, height) at
        inference: the tower grid from the header (``Tower.grid_size``: the processor's resize rule), the counts from
        ``VisionReaderRWKV.image_tokens`` (the reader's pooling rule for the K ``prefill_batch`` asks). Not K and K2
        themselves: the reader pools to about K cells (K2 144 of a 13 x 16 grid gives 143)."""
        h, w = self.vr.tower.grid_size(SimpleNamespace(width=size[0], height=size[1]))
        return self.vr.image_tokens(h, w)

    # ------------------------------------------------------------------ prefill
    @staticmethod
    def _span_refs(rendered: Rendered, start: int) -> List[ImageRef]:
        end = rendered.last_image_end
        if not 0 <= start < end:
            raise ValueError(f"Nothing to prefill in keys[{start}:{end}]")
        return [rendered.images[rendered.image_at[i]] for i in range(start, end) if i in rendered.image_at]

    def _load(self, url):
        """Decoded image, preprocessed for the tower when it can be (CPU work)."""
        from rwkvserve.api.vision_chat import decode_image
        image = decode_image(url)
        prepare = getattr(self.vr.tower, "prepare", None)
        if prepare is None:
            return image
        out = prepare([image])
        return {"pixel_values": out["pixel_values"], "image_grid_thw": out["image_grid_thw"]}

    def load_images(self, rendered: Rendered, start: int = 0) -> Dict[str, Any]:
        """Decode (and preprocess) the images a prefill from ``start`` reads, keyed by sha256 (run it in a worker
        thread: it is CPU work that can overlap the GPU)."""
        return {sha: self._load(url) for sha, url in self._needed(rendered, start).items()}

    def _needed(self, rendered: Rendered, start: int) -> Dict[str, str]:
        """{sha256: URL} of the images a prefill from ``start`` takes through the tower: those it reads and the earlier ones
        they are compared with."""
        urls = {ref.sha: ref.url for ref in rendered.images}
        return {sha: urls[sha] for ref in self._span_refs(rendered, start) for sha in (ref.sha, *ref.earlier)}

    def prefill(self, rendered: Rendered, start: int = 0, state=None):
        """RWKV state after keys[:last_image_end], continuing from ``state`` (the state after keys[:start];
        None = zero state). Runs the tower and the reader for the images in keys[start:last_image_end]."""
        return self.prefill_batch([PrefillJob(rendered, start, state)])[0]

    def prefill_group(self, jobs: List[PrefillJob]) -> List[List[Dict[str, torch.Tensor]]]:
        """``prefill_batch`` of exactly these jobs, as the batcher runs one batch (on the prefill stream on GPUs; the
        states are ready for the engine's stream when this returns). The batcher takes whatever requests are waiting,
        so its batches, and with them the floating-point rounding (batch shapes, row order), depend on timing; a caller
        that forms the groups itself, the same groups in the same order every time, gets the same states every run."""
        return self.batcher._prefill(list(jobs))

    @torch.no_grad()
    def prefill_batch(self, jobs: List[PrefillJob]) -> List[List[Dict[str, torch.Tensor]]]:
        """``prefill`` of several requests at once (same states as one at a time, up to floating-point batch effects:
        see the module docstring). Returns one state (per layer {name: tensor}, no batch dim) per job.
        A job whose span holds more images or final-pass positions than one batched prefill takes (``batch_images``,
        ``batch_positions``) is prefilled in consecutive pieces of at most that many, each from the state the one
        before it ends with (``_pieces``): a conversation prefilled from its start (after a cache eviction, or when a
        new image displaced earlier re-reads) does not put all its images through the tower and the reader at once,
        so the memory of a prefill does not grow with the images of a conversation. The same state, up to
        floating-point rounding."""
        pieces = [self._pieces(job) for job in jobs]
        if all(p is None for p in pieces):
            return self._prefill_together(jobs)
        out: List[Any] = [None] * len(jobs)
        fitting = [i for i, p in enumerate(pieces) if p is None]
        if fitting:
            for i, state in zip(fitting, self._prefill_together([jobs[i] for i in fitting])):
                out[i] = state
        for i, chain in enumerate(pieces):
            if chain is not None:
                state = jobs[i].state
                for piece in chain:
                    state = self._prefill_together([replace(piece, state=state)])[0]
                out[i] = state
        return out

    def _pieces(self, job: PrefillJob) -> Optional[List[PrefillJob]]:
        """The consecutive jobs a job too large for one batched prefill is cut into (``prefill_batch``), or None when
        it fits. Each piece ends where an image segment ends (its closing boundary vectors included) and holds at most
        ``batch_images`` images and ``batch_positions`` positions (at least one image); the last one ends where the job
        does. The pieces' states are to be chained: each is given the state of the one before."""
        images, positions = self.job_size(job)
        if images <= self.batch_images and positions <= self.batch_positions:
            return None
        rendered, keys = job.rendered, job.rendered.keys
        cuts, count, used, at = [], 0, 0, job.start
        for i in range(job.start, job.stop):
            if i not in rendered.image_at:
                continue
            end = i + 2 if i + 1 < len(keys) and isinstance(keys[i + 1], tuple) and keys[i + 1][0] == "close" else i + 1
            ref = rendered.images[rendered.image_at[i]]
            size = sum(map(_key_positions, keys[at:end])) + sum(self.image_positions(ref.size))   # since the last end
            if count and (count + 1 > self.batch_images or used + size > self.batch_positions):
                cuts.append(at)   # a piece ends where the image before this one ends
                count, used = 0, 0
            count, used, at = count + 1, used + size, end
        bounds = [job.start] + cuts
        pieces = [PrefillJob(replace(rendered, last_image_end=b), a, None, job.pixels) for a, b in zip(bounds, cuts)]
        return pieces + [replace(job, start=bounds[-1], state=None)]

    def _prefill_together(self, jobs: List[PrefillJob]) -> List[List[Dict[str, torch.Tensor]]]:
        """``prefill_batch`` of jobs that fit in one batched prefill."""
        vr = self.vr
        spans = [self._span_refs(job.rendered, job.start) for job in jobs]
        with self._lock:
            # tower: every distinct image of the batch in one call
            pixels = {}
            for job in jobs:
                for sha, url in self._needed(job.rendered, job.start).items():
                    if sha not in pixels:
                        given = (job.pixels or {}).get(sha)
                        pixels[sha] = given if given is not None else self._load(url)
            grids = self._tower(pixels)
            # reader: every distinct reading (``ImageRef.reading``) once
            index = {}
            for refs in spans:
                for ref in refs:
                    index.setdefault(ref.reading, len(index))
            # none: a span without an image (the closing boundary vectors after a state that has it)
            shas, questions, blinds, strips, places, earlier, pasts = zip(*index) if index else ((),) * 7
            Ks = [vr.inference_k(grids[sha].shape[0] * grids[sha].shape[1]) for sha in shas]
            more = {"strips": strips, "places": places, "contexts": pasts}
            views = [vr.reader.changes(grids[sha], [grids[e] for e in es]) if es else grids[sha]
                     for sha, es in zip(shas, earlier)]
            reads = self._read(views, questions, blinds, Ks, **{k: v for k, v in more.items() if any(v)})
            # final RWKV pass of every request, batched over common-length segments
            items = []
            for job, refs in zip(jobs, spans):
                stop = job.stop
                got = [reads[index[ref.reading]] for ref in refs]
                embeds = [e for e, _ in got]
                vecs = [[v[li] for _, v in got] for li in range(len(vr.reader.state_layers))]
                for ref, e in zip(refs, embeds):
                    k2 = getattr(e, "k2", 0)
                    read, predicted = (e.shape[0] - k2, k2), self.image_positions(ref.size)
                    if read != predicted:
                        warnings.warn(f"The reader returned {read} (first look, second look) embeddings for a "
                                      f"{ref.size[0]}x{ref.size[1]} image, the header predicted {predicted}",
                                      ImagePositionsWarning)
                items.append(self._assemble_parts(job.rendered.keys[job.start:stop], embeds, vecs) + (job.state,))
            return self._final_pass(items)

    def _tower(self, pixels: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """{sha: grid [h, w, d]} from {sha: decoded image or tower-prepared tensors}: at most ``batch_images`` images
        per tower call."""
        out = {}
        shas = list(pixels)   # none: a span without an image (the closing boundary vectors after a state that has it)
        for at in range(0, len(shas), self.batch_images):
            some = shas[at:at + self.batch_images]
            values = [pixels[sha] for sha in some]
            if all(isinstance(v, dict) for v in values):
                prepared = {"pixel_values": torch.cat([v["pixel_values"] for v in values]),
                            "image_grid_thw": torch.cat([v["image_grid_thw"] for v in values])}
                grids = self.vr.tower(None, prepared=prepared)
            else:
                grids = self.vr.tower(values)
            out.update(zip(some, grids))
        return out

    def _groups(self, lengths: List[int]) -> List[List[int]]:
        """Partition of the indices into groups padded to their longest member: minimises the padded positions
        plus ``group_overhead`` per group, each group at most ``pass_tokens`` padded positions (but at least one
        member). Groups are contiguous in length order (optimal for this cost), found by dynamic programming."""
        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        n = len(order)
        best = [0.0] + [float("inf")] * n
        cut = [0] * (n + 1)
        for j in range(1, n + 1):
            longest = lengths[order[j - 1]]
            for i in range(j - 1, -1, -1):
                padded = (j - i) * longest
                if i < j - 1 and padded > self.pass_tokens:
                    break
                cost = best[i] + padded + self.group_overhead
                if cost < best[j]:
                    best[j], cut[j] = cost, i
        groups, j = [], n
        while j > 0:
            groups.append([order[k] for k in range(cut[j], j)])
            j = cut[j]
        return groups[::-1]

    def _read(self, grids, questions, blinds, Ks, strips=None, places=None, contexts=None):
        """VisionReaderRWKV.read_images over several groups of similar length; returns per read (embeddings
        [K (+K2), C], [state vectors [K (+K2), C] per state layer]). strips: per read its strip width (0 / None: row
        by row); places: per read what the reader is told before the question ("" / None: nothing); contexts: per read
        the token ids of the conversation before its message (() / None: none)."""
        tok = self.vr.tok
        lengths = [len(tok.encode("User: " + ("" if b else q) + (places[i] if places else ""))) + K
                   + (len(contexts[i]) if contexts else 0) for i, (q, b, K) in enumerate(zip(questions, blinds, Ks))]
        out = [None] * len(Ks)
        for group in self._groups(lengths):
            given = {"strips": strips, "places": places, "contexts": contexts}
            how = {name: [per[i] for i in group] for name, per in given.items() if per and any(per[i] for i in group)}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                embeds, vecs = self.vr.read_images([questions[i] for i in group], [grids[i] for i in group],
                                                   [Ks[i] for i in group], blind=[blinds[i] for i in group],
                                                   **how)
            for j, i in enumerate(group):
                out[i] = (embeds[j], [layer[j] for layer in vecs])
        return out

    def _to_device(self, values, dtype=torch.long, device=None):
        """A small host list as a device tensor without a stream sync (pinned staging on GPUs)."""
        device = self.device if device is None else device
        t = torch.tensor(values, dtype=dtype)
        if device.type != "cuda":
            return t.to(device)
        return t.pin_memory().to(device, non_blocking=True)

    def _stack_states(self, states, n_layer):
        """Per-layer batched state of ``states`` (None = zero state): x_prev in fp32 (exact for the model dtype; the
        layers cast it to theirs), the WKV state in fp32. Each layer's on its device (pipeline parallelism)."""
        from rwkvserve.models.rwkv7.pipeline import layer_devices
        cfg = self.vr.rwkv.config
        C, N = cfg.n_embd, getattr(cfg, "head_size_a", 64)
        H = cfg.dim_att // N if getattr(cfg, "dim_att", None) else C // N
        devs = layer_devices(self.vr.rwkv) or [self.device] * n_layer
        zeros = {}
        out = []
        for li in range(n_layer):
            dev = devs[li]
            zero = zeros.get(dev)
            if zero is None:
                zero = zeros[dev] = {"att_x_prev": torch.zeros(C, device=dev), "att_kv": torch.zeros(H, N, N, device=dev),
                                     "ffn_x_prev": torch.zeros(C, device=dev)}
            out.append({k: torch.stack([z if st is None else st[li][k].to(dev, torch.float32) for st in states])
                        for k, z in zero.items()})
        return out

    def _final_pass(self, items):
        """items: ``_assemble_parts``' values and the start state.
        Runs every item from its state through its whole span and returns the final states, batched over
        common-length segments: the shortest item ends the segment and leaves the batch."""
        from rwkvserve.models.rwkv7.image_context import ImageContext

        vr = self.vr
        lora = vr.reader.lora
        lens = [x.shape[1] for x, *_ in items]
        rows = sorted(range(len(items)), key=lambda j: lens[j])
        st = self._stack_states([items[j][-1] for j in rows], vr.rwkv.config.n_layer)
        out = [None] * len(items)
        pos = 0
        while rows:
            seg = min(lens[rows[0]] - pos, max(1, self.pass_tokens // len(rows)))
            end = pos + seg
            x = torch.cat([items[j][0][:, pos:end] for j in rows])
            inject = {layer: torch.cat([items[j][2][layer][:, pos:end] for j in rows]) for layer in items[0][2]}
            first, second = ([(i * seg + max(s, pos) - pos, i * seg + min(s + n, end) - pos) for i, j in enumerate(rows)
                              for s, n in items[j][look] if s < end and s + n > pos] for look in (3, 4))
            ctx = ImageContext(lora=lora, runs=first, inject=inject, lora2=self._look2_lora, runs2=second)
            with torch.autocast("cuda", enabled=False):
                _, st = vr.rwkv.forward_from_embeddings_with_state(x, st, img=ctx, logits_to_keep=1)
            pos = end
            keep = [i for i, j in enumerate(rows) if lens[j] > pos]
            if len(keep) < len(rows):
                for i, j in enumerate(rows):
                    if lens[j] == pos:
                        out[j] = [{k: v[i].clone() for k, v in layer.items()} for layer in st]
                rows = [rows[i] for i in keep]
                if rows:
                    sels = {}   # the index on every device holding states (pipeline parallelism: several)
                    for layer in st:
                        for v in layer.values():
                            if v.device not in sels:
                                sels[v.device] = self._to_device(keep, device=v.device)
                    st = [{k: v.index_select(0, sels[v.device]) for k, v in layer.items()} for layer in st]
        return out

    def _assemble(self, keys, embeds, vecs):
        """Input embeddings [1, T, C] and ImageContext of a key span (VisionReaderRWKV.assemble for any number of
        image segments): prefix vectors and learned image boundary vectors as inputs only, image embeddings at image
        positions, the image-position LoRA on the first look only (recipe.lora_skip_second), state-channel vectors at
        all image positions."""
        from rwkvserve.models.rwkv7.image_context import ImageContext
        x, mask, inject, spans, _ = self._assemble_parts(keys, embeds, vecs)
        mask, mask2 = self._split_mask(mask)
        return x, ImageContext(mask=mask, lora=self.vr.reader.lora, inject=inject, mask_any=bool(spans), mask2=mask2,
                               lora2=self._look2_lora)

    @property
    def _look2_lora(self):
        """The second look's own LoRA (rwkvtune's Reader.look2_lora), or None: those positions run the original weights."""
        return getattr(self.vr.reader, "look2_lora", None)

    @staticmethod
    def _split_mask(mask):
        """(positions of the first look's LoRA, positions of the second look's or None) of ``_assemble_parts``' mask."""
        return (mask, None) if mask.dtype == torch.bool else (mask == 1, mask == 2)

    def _assemble_parts(self, keys, embeds, vecs):
        """(x [1, T, C], LoRA mask [1, T], inject {layer: [1, T, C]}, LoRA spans [(start, n)], the second looks' spans)
        of a key span; no device sync (``_assemble`` wraps it in an ImageContext). The mask is bool; with a second-look
        LoRA it is 1 at the first look's positions and 2 at the second look's (``_split_mask``)."""
        vr, r = self.vr, self.vr.recipe
        dev, dtype = self.device, vr.rwkv.emb.weight.dtype
        pieces, images, run = [], [], []
        pos = j = 0

        def flush():
            nonlocal pos
            if run:
                pieces.append(vr.embed(self._to_device(run)))
                pos += len(run)
                run.clear()

        for k in keys:
            if isinstance(k, int):
                run.append(k)
                continue
            flush()
            if k[0] == "prefix":
                pieces.append(vr.reader.prefix.to(dev, dtype))
                pos += vr.reader.prefix.shape[0]
            elif k[0] in ("open", "close"):   # the same learned vectors at every image segment's delimiter
                vectors = getattr(vr.reader.boundary, k[0])
                pieces.append(vectors.to(dev, dtype))
                pos += vectors.shape[0]
            else:
                e = embeds[j]
                k2 = getattr(e, "k2", 0) if r.lora_skip_second and vr.two_look_k else 0
                pieces.append(e.to(dtype))
                images.append((pos, e.shape[0], e.shape[0] - k2, j))
                pos += e.shape[0]
                j += 1
        flush()
        x = torch.cat(pieces)[None]
        T, C = x.shape[1], x.shape[2]
        look2 = self._look2_lora is not None
        mask = torch.zeros(1, T, dtype=torch.uint8 if look2 else torch.bool, device=dev)
        inject = {layer: torch.zeros(1, T, C, dtype=dtype, device=dev) for layer in vr.reader.state_layers}
        spans, second = [], []
        for s, n, n_lora, j in images:
            mask[0, s:s + n_lora] = True
            if look2:
                mask[0, s + n_lora:s + n] = 2
            if n_lora > 0:
                spans.append((s, n_lora))
            if n > n_lora:
                second.append((s + n_lora, n - n_lora))
            for li, layer in enumerate(vr.reader.state_layers):
                inject[layer][0, s:s + n] = vecs[li][j].to(dtype)
        return x, mask, inject, spans, second

    # ------------------------------------------------------------------ serving
    def close(self) -> None:
        """Stop the prefill batcher's thread (it holds this runner, and with it the model, while it runs); requests
        waiting for an image prefill fail. The next prefill starts a new batcher (its statistics continue)."""
        batcher, self._batcher = self._batcher, None
        if batcher is not None:
            batcher.close()
            self._batch_stats = batcher.stats

    @property
    def batcher(self) -> "PrefillBatcher":
        if self._batcher is None:
            self._batcher = PrefillBatcher(self, linger=self.linger, use_stream=self.prefill_stream)
            if getattr(self, "_batch_stats", None) is not None:   # after close(): the runner's totals go on
                self._batcher.stats = self._batch_stats
        return self._batcher

    def prefill_end(self, rendered: Rendered) -> int:
        """Where a request's runner prefill stops: the whole prompt but its last token when the text after the last
        image is at most ``tail_tokens`` long (the engine then runs one token per request, and the requests that
        leave a batch together prefill in one engine forward instead of one per distinct tail length; the image
        context is a no-op at text positions, so this is the same computation), else the end of the last image."""
        end, last = rendered.last_image_end, len(rendered.keys) - 1
        return last if 0 < last - end <= self.tail_tokens else end

    def job_size(self, job: PrefillJob) -> Tuple[int, int]:
        """(images, final-pass positions) of a job, from the rendering (no image work)."""
        keys = job.rendered.keys[job.start:job.stop]
        images = 0
        positions = sum(map(_key_positions, keys))
        for ref in self._span_refs(job.rendered, job.start):
            images += 1
            positions += sum(self.image_positions(ref.size))
        return images, positions

    async def prefill_async(self, rendered: Rendered, start: int = 0, state=None, pixels=None, end=None):
        """``prefill`` (up to keys[:end], default the last image) for a request handler: batched with the other
        requests waiting at that moment (or, with batching off, one at a time in an executor thread)."""
        job = PrefillJob(rendered, start, state, pixels, end)
        if not self.batch_prefill:
            loop = asyncio.get_running_loop()
            return (await loop.run_in_executor(None, self.prefill_batch, [job]))[0]
        return await asyncio.wrap_future(self.batcher.submit(job))


class PrefillBatcher:
    """Runs ``ReaderRunner.prefill_batch`` over the requests queued at that moment, in one worker thread.

    On GPUs the batches run on their own CUDA stream; the returned states are complete (the stream is synchronised)
    and recorded on the default stream, where the engine copies them into its slots, before the caller sees them.
    A batch that raises is retried one request at a time, so a bad request fails alone."""

    def __init__(self, runner: ReaderRunner, linger: float = 0.0, use_stream: bool = True):
        self.runner = runner
        self.linger = linger
        self.use_stream = use_stream and runner.device.type == "cuda"
        self._cv = threading.Condition()
        self._queue: collections.deque = collections.deque()
        self._thread: Optional[threading.Thread] = None
        self._stream = None
        self._streams = None   # pipeline parallelism: {device: side stream}
        self._closed = False
        self.stats = {"batches": 0, "jobs": 0, "images": 0, "max_jobs": 0, "seconds": 0.0}

    def submit(self, job: PrefillJob) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        size = self.runner.job_size(job)
        with self._cv:
            if self._closed:
                raise RuntimeError("The image prefill batcher is closed")
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, name="reader-prefill", daemon=True)
                self._thread.start()
            self._queue.append((job, future, size))
            self._cv.notify()
        return future

    def close(self, timeout: float = 30.0) -> None:
        """Stop the thread (after the batch it is running); queued requests fail."""
        with self._cv:
            self._closed = True
            pending = list(self._queue)
            self._queue.clear()
            self._cv.notify_all()
        for _, future, _ in pending:
            if future.set_running_or_notify_cancel():
                future.set_exception(RuntimeError("The image prefill batcher was closed"))
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)

    def _take(self):
        with self._cv:
            while not self._queue and not self._closed:
                self._cv.wait()
            if self._closed:
                return None, 0
        if self.linger:
            time.sleep(self.linger)
        runner, batch = self.runner, []
        images = positions = 0
        with self._cv:
            while self._queue:
                job, future, (n_img, n_pos) = self._queue[0]
                if batch and (images + n_img > runner.batch_images or positions + n_pos > runner.batch_positions):
                    break
                self._queue.popleft()
                if future.set_running_or_notify_cancel():   # False: the request went away while queued
                    batch.append((job, future))
                    images += n_img
                    positions += n_pos
        return batch, images

    def _loop(self):
        while True:
            batch, images = self._take()
            if batch is None:   # closed
                return
            if not batch:
                continue
            t0 = time.perf_counter()
            self._run(batch)
            stats = self.stats
            stats["batches"] += 1
            stats["jobs"] += len(batch)
            stats["images"] += images
            stats["max_jobs"] = max(stats["max_jobs"], len(batch))
            stats["seconds"] += time.perf_counter() - t0

    def _run(self, batch):
        try:
            states = self._prefill([job for job, _ in batch])
        except BaseException as error:   # noqa: B902 - delivered to the waiting request(s)
            if len(batch) == 1:
                batch[0][1].set_exception(error)
            else:
                for item in batch:
                    self._run([item])
            return
        for (_, future), state in zip(batch, states):
            future.set_result(state)

    def _prefill(self, jobs):
        runner = self.runner
        if not self.use_stream:
            return runner.prefill_batch(jobs)
        if len(runner.devices) > 1:
            return self._prefill_devices(jobs, runner.devices)
        device = runner.device
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        consumer = torch.cuda.default_stream(device)
        with torch.cuda.stream(self._stream):
            # Inputs made on the engine's stream (start states from the State Cache, weights just loaded) must be
            # complete before this stream reads them, and stay allocated until it has.
            self._stream.wait_stream(consumer)
            for job in jobs:
                for layer in job.state or ():
                    for t in layer.values():
                        if t.device.type == "cuda":
                            t.record_stream(self._stream)
            states = runner.prefill_batch(jobs)
            for state in states:
                for layer in state:
                    for t in layer.values():
                        t.record_stream(consumer)
        self._stream.synchronize()
        return states

    def _prefill_devices(self, jobs, devices):
        """``_prefill`` with the model split across ``devices`` (pipeline parallelism): a side stream on each of
        them, each tensor's stream handshake on its own device."""
        if self._streams is None:
            self._streams = {d: torch.cuda.Stream(device=d) for d in devices}
        streams = self._streams
        with contextlib.ExitStack() as stack:
            for d in reversed(devices):   # the first device last: the current device inside, as with one device
                stack.enter_context(torch.cuda.stream(streams[d]))
            for d, stream in streams.items():
                stream.wait_stream(torch.cuda.default_stream(d))
            for job in jobs:
                for layer in job.state or ():
                    for t in layer.values():
                        if t.device.type == "cuda":
                            t.record_stream(streams[t.device])
            states = self.runner.prefill_batch(jobs)
            for state in states:
                for layer in state:
                    for t in layer.values():
                        t.record_stream(torch.cuda.default_stream(t.device))
        for stream in streams.values():
            stream.synchronize()
        return states


def warm_up_messages():
    """A question about a small grey picture (``ReaderRunner.warm_up``)."""
    from PIL import Image
    from rwkvserve.api.protocol import ChatMessage

    buffer = BytesIO()
    Image.new("RGB", (64, 64), (128, 128, 128)).save(buffer, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return [ChatMessage(role="user", content=[{"type": "text", "text": "What is in the picture?"},
                                              {"type": "image_url", "image_url": {"url": url}}])]


def _parts(message):
    """[(kind, value)]: ("text", str) or ("image", data URL)."""
    content = message.content
    if content is None:
        return []
    if isinstance(content, str):
        return [("text", content)]
    out = []
    for part in content:
        if part.type == "text":
            out.append(("text", part.text))
        else:
            if part.image_url.region is not None:
                raise ValueError("This vision model does not accept image regions")
            out.append(("image", part.image_url.url))
    return out


def _merge(messages):
    """Consecutive messages of one role become one turn (e.g. several user messages before a reply)."""
    turns = []
    for m in messages:
        if m.role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported role: {m.role}")
        parts = _parts(m)
        if turns and turns[-1][0] == m.role:
            turns[-1][1].extend(parts)
        else:
            turns.append((m.role, parts))
    return turns
