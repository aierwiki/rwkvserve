"""Serve an existing ordered-image runner through the chat completions API."""

import asyncio
import base64
import binascii
import re
from io import BytesIO
from threading import Lock
from uuid import uuid4

from rwkvserve.api.protocol import (
    ChatCompletionResponse, ChatCompletionResponseChoice, ChatMessage,
    ErrorResponse, TextPart, UsageInfo, VisionChoiceResponse, VisionChoiceScore,
)
from rwkvserve.api.tools import uses_tools


IMAGE_URL = re.compile(r"data:image/[\w.+-]+;base64")
# What an inline image may be (Pillow's names; MPO: the JPEG of many phones, with a second picture behind the first one).
# The bytes decide, not the type its data URL names: a JPEG sent as image/png or image/jpg is common.
IMAGE_FORMATS = ("PNG", "JPEG", "MPO", "WEBP", "GIF")
# Limits on one inline image (request guards): a photo of a phone has up to 50 million pixels, a full-screen screenshot
# with a photo on it more than 10 MiB as a PNG. In-process callers with trusted inputs (e.g. benchmark evaluation) may
# raise them: they are read at call time.
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000


def image_payload(url) -> bytes:
    """The bytes of an inline image data URL."""
    prefix, _, data = url.partition(",")
    if not IMAGE_URL.fullmatch(prefix) or not data:
        raise ValueError("Use a PNG, JPEG, WebP or GIF image data URL")
    check_payload_size(data)
    try:
        payload = base64.b64decode(data, validate=True)
    except binascii.Error as error:
        raise ValueError("Invalid inline image") from error
    check_payload_size(data, payload)
    return payload


def open_image(payload):
    """The picture of these bytes with its header read, no pixels yet; ValueError when there is none, when it is of
    another format than IMAGE_FORMATS or above MAX_IMAGE_PIXELS."""
    from PIL import Image

    try:
        image = Image.open(BytesIO(payload))
    except Image.DecompressionBombError as error:
        raise ValueError(f"The image has more than {MAX_IMAGE_PIXELS / 1e6:g} million pixels") from error
    except OSError as error:   # among them UnidentifiedImageError
        raise ValueError("Invalid inline image") from error
    if image.format not in IMAGE_FORMATS:
        raise ValueError(f"The image is a {image.format} file: use PNG, JPEG, WebP or GIF")
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ValueError(f"The image has {image.width} x {image.height} pixels, more than {MAX_IMAGE_PIXELS / 1e6:g} million")
    return image


def check_payload_size(data: str, payload: bytes = None) -> None:
    """Raise ValueError when an inline image (base64 text, decoded bytes) is above MAX_IMAGE_BYTES."""
    if len(data) > 4 * ((MAX_IMAGE_BYTES + 2) // 3) or (payload is not None and len(payload) > MAX_IMAGE_BYTES):
        raise ValueError(f"Image payload exceeds {MAX_IMAGE_BYTES / 2 ** 20:g} MiB")


EXIF_ORIENTATION = 0x0112


def orientation(image) -> int:
    """The EXIF orientation (1 to 8) a picture is shown with: a phone stores a photo as its sensor saw it and says in
    this tag how to turn it. Read from what was parsed with the header (JPEG, WebP; a PNG's eXIf chunk when it comes
    before the pixels): the pixels are not decoded for it, so the size of the picture as shown is known without them."""
    from PIL import Image

    raw = image.info.get("exif")
    if not raw:
        return 1
    exif = Image.Exif()
    try:
        exif.load(raw)
    except Exception:   # noqa: B902 - a broken EXIF block: the picture as it is stored
        return 1
    value = exif.get(EXIF_ORIENTATION, 1)
    return value if isinstance(value, int) and 1 <= value <= 8 else 1


def shown_size(image):
    """(width, height) of the picture as it is shown (``orientation`` 5 to 8: turned by a quarter)."""
    width, height = image.size
    return (height, width) if orientation(image) >= 5 else (width, height)


def upright(image):
    """The picture as it is shown: turned and mirrored as its EXIF orientation says (``ImageOps.exif_transpose``,
    with the orientation as ``orientation`` reads it)."""
    from PIL import Image

    turn = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
            5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90}.get(orientation(image))
    return image if turn is None else image.transpose(turn)


def shown_rgb(image):
    """The picture as it is shown (``upright``), in RGB: its clear parts get a ground.

    Dropping the alpha channel leaves whatever colour is stored under the clear parts, mostly black: the black writing of
    a diagram saved without a background is gone. White is the ground, or black when little is drawn and what is drawn
    is so light that it would be gone on white (a white logo). Pictures without clear parts are converted as ever."""
    from PIL import Image, ImageStat

    image = upright(image)
    if image.mode not in ("RGBA", "LA", "PA", "RGBa", "La") and "transparency" not in image.info:
        return image.convert("RGB")
    image = image.convert("RGBA")
    alpha = image.getchannel("A")
    if alpha.getextrema()[0] == 255:
        return image.convert("RGB")
    drawn = alpha.point(lambda a: 255 if a >= 128 else 0)
    cover = ImageStat.Stat(drawn).mean[0] / 255
    light = 0 < cover < 0.5 and ImageStat.Stat(image.convert("L"), drawn).mean[0] > 200
    return Image.alpha_composite(Image.new("RGBA", image.size, "black" if light else "white"), image).convert("RGB")


def decode_image(url):
    """The picture of an inline data URL as it is shown (``shown_rgb``); of a moving one the first frame."""
    with open_image(image_payload(url)) as image:
        try:
            return shown_rgb(image)
        except OSError as error:   # the pixels are cut off or broken
            raise ValueError("Invalid inline image") from error


def read_question(messages):
    if len(messages) != 1 or messages[0].role != "user":
        raise ValueError("Vision chat expects one user message")
    content = messages[0].content
    if isinstance(content, str) and content.strip():
        return content, [], []
    if not isinstance(content, list) or not content:
        raise ValueError("A nonempty question is required")
    text, images, regions = [], [], []
    decoded = {}
    for part in content:
        if isinstance(part, TextPart):
            text.append(part.text)
        else:
            if len(images) == 8:
                raise ValueError("Use up to eight images")
            url = part.image_url.url
            if url not in decoded:
                decoded[url] = decode_image(url)
            images.append(decoded[url])
            regions.append(part.image_url.region)
    if not any(isinstance(part, TextPart) and part.text.strip() for part in content):
        raise ValueError("A nonempty question is required")
    return "\n".join(text), images, regions


class VisionChatService:
    """Single-turn greedy generation using the runner's own training-time format."""

    supports_images = True

    def __init__(self, name, runner):
        self.name = name
        self.runner = runner
        self._inference_lock = Lock()

    async def create_chat_completion(self, request):
        if (request.stream or request.n != 1 or request.stop or request.response_format
                or request.logit_bias or request.presence_penalty or request.frequency_penalty
                or ("temperature" in request.model_fields_set and request.temperature != 0)
                or {"top_p", "top_k"}.intersection(request.model_fields_set)):
            return ErrorResponse(message="Vision chat supports one non-streaming greedy response",
                                 type="invalid_request_error")
        if uses_tools(request):
            return ErrorResponse(message="This vision model does not support tools", type="invalid_request_error")
        limit = request.max_tokens if request.max_tokens is not None else 100
        if not 1 <= limit <= 256:
            return ErrorResponse(message="Vision max_tokens must be within 1–256",
                                 type="invalid_request_error")
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._complete, request.messages, limit)
        except ValueError as error:
            return ErrorResponse(message=str(error), type="invalid_request_error")

    async def score_choices(self, request):
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._score_choices, request.messages, request.choices)
        except ValueError as error:
            return ErrorResponse(message=str(error), type="invalid_request_error")

    def _encode_images(self, images, regions):
        if any(region is not None for region in regions):
            encode_regions = getattr(self.runner, "encode_image_regions", None)
            if encode_regions is None:
                raise ValueError("This vision model does not accept image regions")
            return encode_regions(images, regions)
        return self.runner.encode_images(images) if images else ()

    def _complete(self, messages, limit):
        question, images, regions = read_question(messages)
        with self._inference_lock:
            features = self._encode_images(images, regions)
            prompt = self.runner.numbered_prompt_ids(question, [len(image) for image in features])
            reply = self.runner.generate_from_features(question, features, limit, numbered_images=True)
            completion_tokens = len(self.runner.tokenizer.encode(reply))
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid4().hex}", model=self.name,
            choices=[ChatCompletionResponseChoice(
                index=0, message=ChatMessage(role="assistant", content=reply),
                finish_reason="length" if completion_tokens >= limit else "stop",
            )],
            usage=UsageInfo(prompt_tokens=len(prompt), completion_tokens=completion_tokens,
                            total_tokens=len(prompt) + completion_tokens),
        )

    def _score_choices(self, messages, choices):
        score = getattr(self.runner, "score_choices_from_features", None)
        if score is None:
            raise ValueError("This visual runner does not support choice scoring")
        question, images, regions = read_question(messages)
        with self._inference_lock:
            features = self._encode_images(images, regions)
            scores, prompt_tokens = score(question, features, choices)
        return VisionChoiceResponse(
            model=self.name,
            scores=[VisionChoiceScore(choice=choice, logit=logit) for choice, logit in zip(choices, scores, strict=True)],
            usage=UsageInfo(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens),
        )
