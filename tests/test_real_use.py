"""What serving a trained reader over HTTP the way a coding or office agent uses it found (2026-12-23, an L4).

- A photo whose pixels lie on their side, with the EXIF orientation that says how to turn it (as phones store photos),
  was read on its side: "What word is written in the image?" -> "O" instead of "HELLO". A picture is now turned as its
  EXIF orientation says (``vision_chat.upright``), and the reader counts its positions with the size as it is shown.
- The first request after the server started waited about a minute and a half: CUDA kernels built on first use (the
  vision tower's rotary embedding, the RWKV pass over an image segment). The loader now reads one small picture before
  the server takes requests (``ReaderRunner.warm_up``, on GPUs)."""
import base64
import warnings
from io import BytesIO

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageOps

from rwkvserve.api.api_server import create_app
from rwkvserve.api.protocol import ChatMessage
from rwkvserve.api.vision_chat import decode_image, orientation, shown_size
from rwkvserve.inference.vision_reader import ReaderRunner, warm_up_messages

from test_vision_reader_boundary import exported, models, weights  # noqa: F401
from test_vision_reader_serving import FakeTower, app_client, chat, counting, rand  # noqa: F401


def stored(o, fmt="PNG", w=48, h=32, seed=0):
    """A picture stored with EXIF orientation o, as a data URL, and the picture as it is shown (Pillow's exif_transpose
    of the same file)."""
    g = torch.Generator().manual_seed(seed)
    px = torch.randint(0, 256, (h, w, 3), generator=g, dtype=torch.uint8)
    image = Image.frombytes("RGB", (w, h), bytes(px.flatten().tolist()))
    exif = Image.Exif()
    exif[0x0112] = o
    buffer = BytesIO()
    image.save(buffer, fmt, exif=exif.tobytes())
    with Image.open(BytesIO(buffer.getvalue())) as again:
        shown = ImageOps.exif_transpose(again).convert("RGB")
    kind = {"PNG": "png", "JPEG": "jpeg", "WEBP": "webp"}[fmt]
    return f"data:image/{kind};base64," + base64.b64encode(buffer.getvalue()).decode("ascii"), shown


def url_of(image):
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
@pytest.mark.parametrize("o", range(1, 9))
def test_a_picture_is_read_as_it_is_shown(o, fmt):
    url, shown = stored(o, fmt)
    decoded = decode_image(url)
    assert decoded.size == shown.size and decoded.tobytes() == shown.tobytes()
    with Image.open(BytesIO(base64.b64decode(url.partition(",")[2]))) as image:   # from the header alone
        assert orientation(image) == o and shown_size(image) == shown.size


def test_a_picture_without_or_with_a_broken_orientation_stays_as_it_is():
    plain = Image.new("RGB", (30, 20), (10, 200, 30))
    assert decode_image(url_of(plain)).tobytes() == plain.tobytes()
    url, _ = stored(1)
    for bad in (0, 9, 255):
        exif = Image.Exif()
        exif[0x0112] = bad
        buffer = BytesIO()
        plain.save(buffer, "PNG", exif=exif.tobytes())
        with Image.open(BytesIO(buffer.getvalue())) as image:
            assert orientation(image) == 1 and shown_size(image) == (30, 20)


def messages(url):
    return [ChatMessage(role="user", content=[{"type": "text", "text": "What is written there?"},
                                              {"type": "image_url", "image_url": {"url": url}}])]


@pytest.mark.parametrize("o", [3, 6, 8])
def test_the_reader_reads_a_turned_photo_as_the_picture_it_shows(rand, o):
    """The positions the header predicts, and the state, of a picture stored on its side with its orientation: those
    of the picture as it is shown."""
    runner = ReaderRunner(rand)
    url, shown = stored(o, w=64, h=48)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        turned, upright = runner.render(messages(url)), runner.render(messages(url_of(shown)))
        assert turned.positions == upright.positions
        a, b = runner.prefill(turned), runner.prefill(upright)
    assert not [w for w in said if "predicted" in str(w.message)]
    assert all(torch.equal(x, y) for la, lb in zip(a, b) for x, y in zip(la.values(), lb.values()))


def test_the_warm_up_reads_a_picture_on_a_gpu_and_keeps_nothing(rand):
    runner = ReaderRunner(rand)
    calls = counting(runner)
    assert runner.warm_up() is False and calls == []   # on the CPU nothing is built on first use
    question = [{"role": "user", "content": [{"type": "text", "text": "What is it?"},
                                             {"type": "image_url", "image_url": {"url": url_of(Image.new("RGB", (40, 40), "red"))}}]}]
    with app_client(ReaderRunner(rand)) as client:
        fresh = chat(client, question)["choices"][0]["message"]["content"]
    warmed = ReaderRunner(rand)
    warmed.prefill(warmed.render(warm_up_messages()))   # what warm_up reads on a GPU: a picture the reader takes
    with app_client(warmed) as client:
        assert chat(client, question)["choices"][0]["message"]["content"] == fresh   # and it leaves nothing behind


def test_the_loader_warms_a_reader_up_before_requests(models, weights, tmp_path, monkeypatch, capsys):  # noqa: F811
    vr, _ = models["plain"]
    monkeypatch.setattr("rwkvtune.vision.reader.tower.Tower", lambda *a, **k: FakeTower())
    path, _ = exported(tmp_path, weights, vr, "warm")
    seen = []
    monkeypatch.setattr(ReaderRunner, "warm_up", lambda self: seen.append(self) or True)
    with TestClient(create_app(model_path=path, model_name="reader", device="cpu", dtype="fp32")):
        from rwkvserve.api import api_server
        runner = api_server.model_manager.get_loaded_model("reader").chat_service.runner
    assert seen == [runner] and "Vision reader warmed up" in capsys.readouterr().out


def long_conversation(turns, every=4):
    """An agent's conversation: a new picture with a question every ``every`` user messages, text questions between
    (assistant replies in between); the messages up to each user turn."""
    conv, out = [], []
    for turn in range(1, turns + 1):
        if turn % every == 1:
            conv.append({"role": "user", "content": [{"type": "text", "text": "What is the total?"},
                                                     {"type": "image_url", "image_url": {"url": s_data_url(turn)}}]})
        else:
            conv.append({"role": "user", "content": f"And step {turn}?"})
        out.append([ChatMessage(**m) for m in conv])
        conv.append({"role": "assistant", "content": "OK."})
    return out


def s_data_url(seed):
    from test_vision_reader_serving import data_url
    return data_url(64, 48, seed)


def test_follow_up_rereads_leave_room_for_pictures_sent_later(rand):
    """With the default follow-up re-read every text question re-read the last picture, and those readings took the
    room of pictures sent later: a screenshot every fourth message failed at the 17th ("Use up to 16 images per
    conversation"), and so did every message after it (2026-12-23)."""
    runner = ReaderRunner(rand)
    renders = [runner.render(m, reread_followup="last") for m in long_conversation(24)]
    for turn, r in enumerate(renders, 1):
        own = [m for m in long_conversation(24)[turn - 1] if m.role == "user" and not isinstance(m.content, str)]
        assert len(r.images) <= runner.max_images
        assert {ref.url for ref in r.images} >= {part.image_url.url for m in own for part in m.content if part.type == "image_url"}
    for k in range(15):   # while everything fits, each rendering starts with the one before: the cached prefix holds
        assert renders[k + 1].keys[:len(renders[k].keys)] == renders[k].keys
    assert len(renders[15].images) == 16 and len(renders[16].images) == 16   # the 17th picture fits


def test_the_pictures_a_conversation_sends_itself_are_still_limited(rand):
    runner = ReaderRunner(rand)
    content = [{"type": "text", "text": "Compare them."}] + [
        {"type": "image_url", "image_url": {"url": s_data_url(i)}} for i in range(runner.max_images + 1)]
    with pytest.raises(ValueError, match="Use up to 16 images per conversation"):
        runner.render([ChatMessage(role="user", content=content)])
