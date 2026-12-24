"""What serving a trained reader over HTTP the way a coding or office agent uses it found (2026-12-23, an L4).

- A photo whose pixels lie on their side, with the EXIF orientation that says how to turn it (as phones store photos),
  was read on its side: "What word is written in the image?" -> "O" instead of "HELLO". A picture is now turned as its
  EXIF orientation says (``vision_chat.upright``), and the reader counts its positions with the size as it is shown.
- The first request after the server started waited about a minute and a half: CUDA kernels built on first use (the
  vision tower's rotary embedding, the RWKV pass over an image segment). The loader now reads one small picture before
  the server takes requests (``ReaderRunner.warm_up``, on GPUs).
- A diagram saved without a background came out black on black: the alpha channel was dropped, and the colour stored
  under the clear parts is black. Clear parts now get a white ground (``shown_rgb``).
- 11 of 604 full-screen screenshots were refused (400): PNG files of 2880 x 1800 with a photo on them are above the 8 MiB
  that one picture could have. The limits are now 20 MiB and 50 million pixels (a phone's photo), and what a picture is
  is read from its bytes: many clients name the type wrongly (``open_image``)."""
import base64
import warnings
from io import BytesIO

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageOps

from rwkvserve.api.api_server import create_app
from rwkvserve.api.model_manager import ModelConfig, ModelManager
from rwkvserve.api.protocol import ChatMessage
from rwkvserve.api import vision_chat
from rwkvserve.api.vision_chat import decode_image, orientation, shown_rgb, shown_size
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


def as_file(image, fmt, kind, **options):
    """The data URL of a picture saved as fmt and sent as image/<kind>."""
    buffer = BytesIO()
    image.save(buffer, fmt, **options)
    return f"data:image/{kind};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@pytest.mark.parametrize("fmt, kind", [("JPEG", "png"), ("JPEG", "jpg"), ("MPO", "jpeg"), ("GIF", "gif"), ("PNG", "x-png"), ("WEBP", "jpeg")])
def test_the_bytes_say_what_a_picture_is(rand, fmt, kind):
    first, second = Image.new("RGB", (48, 32), (200, 30, 30)), Image.new("RGB", (48, 32), (30, 30, 200))
    url = as_file(first, fmt, kind, **(dict(save_all=True, append_images=[second]) if fmt in ("MPO", "GIF") else {}))
    with Image.open(BytesIO(vision_chat.image_payload(url))) as image:
        assert image.format == fmt and getattr(image, "n_frames", 1) == (2 if fmt in ("MPO", "GIF") else 1)
    shown = decode_image(url)
    assert shown.mode == "RGB" and all(abs(a - b) < 8 for a, b in zip(shown.getpixel((20, 20)), (200, 30, 30)))   # the first one
    assert ReaderRunner(rand)._inspect(url).size == (48, 32)


def test_a_full_screen_screenshot_and_a_phone_photo_are_not_too_large(rand):
    g = torch.Generator().manual_seed(1)
    noise = Image.frombytes("RGB", (2000, 1600), bytes(torch.randint(0, 256, (2000 * 1600 * 3,), generator=g, dtype=torch.uint8).numpy()))
    screenshot, photo = as_file(noise, "PNG", "png", compress_level=0), as_file(Image.new("L", (8064, 6048), 90), "JPEG", "jpeg")
    assert len(vision_chat.image_payload(screenshot)) > 9 * 2 ** 20
    assert decode_image(screenshot).tobytes() == noise.tobytes()
    runner = ReaderRunner(rand)
    assert runner._inspect(screenshot).size == (2000, 1600) and runner._inspect(photo).size == (8064, 6048)
    assert decode_image(photo).size == (8064, 6048)


def test_what_is_refused_says_why(rand, monkeypatch):
    small = Image.new("RGB", (40, 30), "red")
    whole = as_file(small.resize((400, 300)), "JPEG", "jpeg")
    broken = as_file(Image.effect_noise((300, 300), 60), "PNG", "png")
    cases = [("https://example.com/a.png", "Use a PNG, JPEG, WebP or GIF"), ("data:text/plain;base64,QUJD", "Use a PNG, JPEG, WebP or GIF"),
             ("data:image/png;base64,", "Use a PNG, JPEG, WebP or GIF"), ("data:image/png;base64,AAAA", "Invalid inline image"),
             ("data:image/png;base64,A*A", "Invalid inline image"), (as_file(small, "BMP", "png"), "is a BMP file")]
    monkeypatch.setattr(vision_chat, "MAX_IMAGE_PIXELS", 100_000)
    cases.append((whole, "400 x 300 pixels, more than 0.1 million"))
    with app_client(ReaderRunner(rand)) as client:
        for url, why in cases:
            for read in (decode_image, ReaderRunner(rand)._inspect):
                with pytest.raises(ValueError, match=why):
                    read(url)
            said = client.post("/v1/chat/completions", json=dict(model="reader", messages=[dict(role="user", content=[
                dict(type="text", text="What is it?"), dict(type="image_url", image_url=dict(url=url))])]))
            assert said.status_code == 400 and why in said.json()["message"]
    with pytest.raises(ValueError, match="Invalid inline image"):   # cut off in its pixels: the header is all right
        decode_image(broken[:len(broken) // 2 // 4 * 4 + broken.index(",") % 4 + 1])
    monkeypatch.setattr(vision_chat, "MAX_IMAGE_BYTES", 500)
    with pytest.raises(ValueError, match="Image payload exceeds"):
        decode_image(whole)
    monkeypatch.undo()
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)            # Pillow's own guard against pictures that unpack to too much
    with pytest.raises(ValueError, match="more than 50 million"):
        decode_image(whole)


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
    conversation"), and so did every message after it (2026-12-23). Only the question being asked reads one again, and it is
    always asked with one (2026-12-24: the readings of the answered ones stayed and used up the limit, silently)."""
    runner = ReaderRunner(rand)
    runner.max_images = 16   # the limit of 2026-12-23 (the server's reader_max_images, default 64)
    conversations = long_conversation(60)
    renders = [runner.render(m, reread_followup="last") for m in conversations]
    for turn, (conv, r) in enumerate(zip(conversations, renders), 1):
        own = [part.image_url.url for m in conv if m.role == "user" and not isinstance(m.content, str)
               for part in m.content if part.type == "image_url"]
        follow_up = turn % 4 != 1
        assert [ref.url for ref in r.images] == own + own[-1:] * follow_up and (r.lasting > 0) == follow_up
        if follow_up:
            assert r.images[-1].question == f"And step {turn}?"
    for a, b in zip(renders, renders[1:]):   # each rendering starts with what lasts of the one before: the cached prefix
        n = a.lasting or len(a.keys)
        assert b.keys[:n] == a.keys[:n]


def test_the_pictures_a_conversation_sends_itself_are_still_limited(rand):
    runner = ReaderRunner(rand)
    content = [{"type": "text", "text": "Compare them."}] + [
        {"type": "image_url", "image_url": {"url": s_data_url(i)}} for i in range(runner.max_images + 1)]
    with pytest.raises(ValueError, match="Use up to 64 images per conversation: .*--reader-max-images N.*reader_max_images"):
        runner.render([ChatMessage(role="user", content=content)])


# ---------------------------------------------------------------------------------------------- the image limit
def screenshot_conversation(turns):
    """A new picture in every user message, before its question (the agent case); the messages up to each turn."""
    conv, out = [], []
    for turn in range(1, turns + 1):
        conv.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": s_data_url(100 + turn)}},
                                                 {"type": "text", "text": f"What changed in step {turn}?"}]})
        out.append(list(conv))
        conv.append({"role": "assistant", "content": f"Step {turn} is done."})
    return out


def test_a_new_screenshot_in_every_turn(rand):
    """20 turns, a new picture first in each (read twice: before and after the question), default settings: every
    turn is answered, and each rendering starts with the one before (the cached prefix). At the old limit of 16
    readings the 9th turn failed."""
    runner = ReaderRunner(rand)
    conversations = screenshot_conversation(20)
    renders = [runner.render([ChatMessage(**m) for m in conv], reread=True, reread_followup="last")
               for conv in conversations]
    assert len(renders[-1].images) == 40 <= runner.max_images
    for a, b in zip(renders, renders[1:]):
        assert b.keys[:len(a.keys)] == a.keys
    with app_client(runner) as client:
        for conv in conversations:
            assert chat(client, conv)["choices"][0]["finish_reason"] in ("stop", "length")
    old = ReaderRunner(rand)
    old.max_images = 16
    with pytest.raises(ValueError, match="up to 16 images"):
        old.render([ChatMessage(**m) for m in conversations[8]], reread=True)


def test_the_limit_is_a_server_setting(tmp_path, monkeypatch, rand):
    import sys
    import yaml
    import rwkvserve.cli.serve as serve
    from rwkvserve.engine.data_parallel import DataParallelEngine

    assert ModelConfig(name="a", path="/a", device="cpu").reader_max_images == 64
    assert ModelConfig.from_dict({"name": "a", "path": "/a", "device": "cpu", "reader_max_images": 8}).reader_max_images == 8
    for bad in (0, -3, True, 2.5, "8"):
        with pytest.raises(ValueError, match="reader_max_images"):
            ModelConfig(name="a", path="/a", device="cpu", reader_max_images=bad)
    # the model manager gives a reader its config's limit; a runner registered without a config keeps its own
    runner = ReaderRunner(rand)
    ModelManager().register_reader_runner("a", runner, config=ModelConfig(name="a", path="", device="cpu",
                                                                           reader_max_images=5))
    assert runner.max_images == 5
    own = ReaderRunner(rand)
    own.max_images = 7
    ModelManager().register_reader_runner("b", own)
    assert own.max_images == 7
    # every data-parallel worker gets it
    engine = DataParallelEngine(str(tmp_path), "r", [0, 1], device="cpu", reader_max_images=12)   # not started
    assert engine.worker_config.reader_max_images == 12
    # the command's flag and the YAML key
    seen = []

    def fake_create_app(models=None, **kwargs):
        seen.append(models)
        raise KeyboardInterrupt

    monkeypatch.setattr(serve, "create_app", fake_create_app)
    model_file = tmp_path / "models.yaml"
    model_file.write_text(yaml.safe_dump({"models": [{"name": "r", "path": str(tmp_path), "reader_max_images": 20}]}))

    def limits(*argv):
        monkeypatch.setattr(sys, "argv", ["rwkvserve", "--device", "cpu", *argv])
        assert serve.main() == 0
        return [c.reader_max_images for c in seen.pop()]

    assert limits("--model-path", str(tmp_path)) == [64]
    assert limits("--model-path", str(tmp_path), "--reader-max-images", "100") == [100]
    assert limits("--model-config", str(model_file)) == [20]
    assert limits("--model-config", str(model_file), "--reader-max-images", "30") == [30]
    monkeypatch.setattr(sys, "argv", ["rwkvserve", "--model-path", str(tmp_path), "--reader-max-images", "0"])
    with pytest.raises(SystemExit):
        serve.main()


def test_text_requests_do_not_depend_on_the_limit(rand):
    text = [{"role": "user", "content": "Hello there, how are you?"}]
    answers = []
    for limit in (1, 16, 64):
        runner = ReaderRunner(rand)
        runner.max_images = limit
        assert runner.render([ChatMessage(**m) for m in text]).keys == ReaderRunner(rand).render(
            [ChatMessage(**m) for m in text]).keys
        with app_client(runner) as client:
            answers.append(chat(client, text)["choices"][0]["message"]["content"])
    assert answers[0] == answers[1] == answers[2]


def test_a_prefill_of_many_images_goes_in_pieces(rand):
    """A conversation prefilled from its start with 40 images (after a cache eviction, say): at most batch_images images
    per tower call and per batched prefill, the pieces chained by their states; the state is the one prefilled at once,
    up to floating-point rounding."""
    conv = [ChatMessage(**m) for m in screenshot_conversation(20)[-1]]
    states, calls = {}, {}
    class Counted:
        """The tower, counting the images of every call."""
        def __init__(self, tower):
            self.tower, self.calls = tower, []

        def __call__(self, images, prepared=None):
            self.calls.append(len(images) if images is not None else int(prepared["image_grid_thw"].shape[0]))
            return self.tower(images, prepared=prepared) if prepared is not None else self.tower(images)

        def __getattr__(self, name):
            return getattr(self.tower, name)

    for limit in (16, 64):
        runner = ReaderRunner(rand)
        runner.batch_images = limit
        tower = runner.vr.tower
        runner.vr.tower = counted = Counted(tower)
        try:
            states[limit] = runner.prefill(runner.render(conv, reread=True))
        finally:
            runner.vr.tower = tower
        calls[limit] = counted.calls
    assert max(calls[16]) <= 16 and sum(calls[16]) == 20 and calls[64] == [20]   # 20 distinct pictures, 40 readings
    a, b = states[16], states[64]
    for la, lb in zip(a, b):
        for k in la:
            assert (la[k] - lb[k]).norm() <= 1e-5 * lb[k].norm() + 1e-7


def see_through(ink, share=0.2, mode="RGBA", under=(0, 0, 0)):
    """A drawing (a bar of colour ink over a share of the width) saved without a background."""
    image = Image.new("RGBA", (50, 20), under + (0,))
    image.paste(ink + (255,), (0, 0, int(50 * share), 20))
    return image.convert(mode) if mode != "RGBA" else image


@pytest.mark.parametrize("ink, share, ground", [
    ((0, 0, 0), 0.2, (255, 255, 255)),            # black writing: was black on black
    ((200, 30, 30), 0.2, (255, 255, 255)),
    ((250, 250, 250), 0.2, (0, 0, 0)),            # a white logo would be gone on white
    ((250, 250, 250), 0.9, (255, 255, 255)),      # a light page with clear corners
])
def test_clear_parts_get_a_ground(ink, share, ground):
    shown = decode_image(url_of(see_through(ink, share)))
    assert shown.mode == "RGB" and shown.getpixel((1, 5)) == ink and shown.getpixel((48, 5)) == ground


def test_a_picture_without_clear_parts_is_converted_as_ever():
    noise = Image.effect_noise((40, 30), 80)
    opaque = noise.convert("RGBA")
    for image in (noise, noise.convert("RGB"), opaque, noise.convert("P"), noise.convert("CMYK")):
        assert shown_rgb(image).tobytes() == image.convert("RGB").tobytes()
    palette = Image.new("P", (10, 10), 0)
    palette.putpalette([0, 0, 0, 255, 0, 0])
    palette.paste(1, (0, 0, 3, 10))
    palette.info["transparency"] = 0
    shown = shown_rgb(palette)
    assert shown.getpixel((1, 1)) == (255, 0, 0) and shown.getpixel((8, 1)) == (255, 255, 255)
    assert shown_rgb(Image.new("RGBA", (8, 8), (0, 0, 0, 0))).getpixel((0, 0)) == (255, 255, 255)
