import base64
from io import BytesIO
import json

from fastapi.testclient import TestClient
from PIL import Image

from rwkvserve.api.api_server import create_app


class FixtureTokenizer:
    @staticmethod
    def encode(value):
        return value.split()


class FixtureRunner:
    device = "cpu"
    model = object()
    tokenizer = FixtureTokenizer()

    def encode_images(self, images):
        return tuple((image.getpixel((0, 0))[0],) for image in images)

    def numbered_prompt_ids(self, question, counts):
        return list(counts) + question.split()

    def generate_from_features(self, question, features, limit, numbered_images):
        assert numbered_images
        return " ".join(str(feature[0]) for feature in features) or question


def image_part(red):
    buffer = BytesIO()
    Image.new("RGB", (2, 2), (red, 0, 0)).save(buffer, "PNG")
    value = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{value}"}}


def request(client, content):
    return client.post("/v1/chat/completions", json={
        "model": "visual", "messages": [{"role": "user", "content": content}], "temperature": 0,
    })


def test_ordered_images_and_plain_text():
    with TestClient(create_app(vision_runners={"visual": FixtureRunner()})) as client:
        response = client.get("/v1/models").json()
        assert [model["id"] for model in response["data"]] == ["visual"]
        text = {"type": "text", "text": "Read both images"}
        for colors, expected in (((3, 9), "3 9"), ((9, 3), "9 3")):
            response = request(client, [image_part(colors[0]), text, image_part(colors[1])])
            assert response.status_code == 200
            body = response.json()
            assert body["choices"][0]["message"]["content"] == expected
            assert body["usage"]["prompt_tokens"] == 5
        assert request(client, "hello").json()["choices"][0]["message"]["content"] == "hello"


def test_standard_model_path_routes_a_vision_checkpoint(tmp_path, monkeypatch):
    from rwkvserve.inference.vision import VisionRunner

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "rwkv7_vision"}))

    def load(path, *, device, dtype):
        assert path == str(tmp_path) and device == "cpu" and dtype == "fp32"
        return FixtureRunner()

    monkeypatch.setattr(VisionRunner, "from_pretrained", staticmethod(load))
    with TestClient(create_app(model_path=str(tmp_path), model_name="visual", device="cpu", dtype="fp32")) as client:
        response = request(client, [{"type": "text", "text": "Read the images"}, image_part(9), image_part(3)])
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "9 3"


def test_reject_non_inline_image():
    with TestClient(create_app(vision_runners={"visual": FixtureRunner()})) as client:
        response = request(client, [
            {"type": "text", "text": "Check this"},
            {"type": "image_url", "image_url": {"url": "https://example.org/image.png"}},
        ])
        assert response.status_code == 400
        assert response.json()["type"] == "invalid_request_error"


def test_reject_tools():
    tool = {"type": "function", "function": {"name": "zoom"}}
    with TestClient(create_app(vision_runners={"visual": FixtureRunner()})) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "visual", "messages": [{"role": "user", "content": "hello"}], "temperature": 0, "tools": [tool],
        })
        assert response.status_code == 400
        assert "tools" in response.json()["message"]


def test_region_requests_preserve_order_and_share_identical_decoded_pixels():
    class RegionRunner(FixtureRunner):
        def encode_image_regions(self, images, regions):
            assert images[0] is images[1] is images[2]
            assert regions == [(0.0, 0.0, 0.5, 1.0), None, (0.5, 0.0, 1.0, 1.0)]
            return ((1,), (9,), (2,))

    first, whole, second = (image_part(9) for _ in range(3))
    first["image_url"]["region"] = [0, 0, 0.5, 1]
    second["image_url"]["region"] = [0.5, 0, 1, 1]
    content = [{"type": "text", "text": "Read the regions"}, first, whole, second]
    with TestClient(create_app(vision_runners={"visual": RegionRunner()})) as client:
        response = request(client, content)
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "1 9 2"
    with TestClient(create_app(vision_runners={"visual": FixtureRunner()})) as client:
        response = request(client, content)
        assert response.status_code == 400


def test_choice_scores_preserve_continuations_and_image_order():
    class ScoringRunner(FixtureRunner):
        def score_choices_from_features(self, question, features, choices):
            assert choices == [" A", " B"]
            ids = self.numbered_prompt_ids(question, [len(value) for value in features])
            return [float(value[0]) for value in features], len(ids)

    endpoint = "/v1/vision/choice-scores"
    with TestClient(create_app(vision_runners={"visual": ScoringRunner()})) as client:
        for left, right in ((6, 2), (2, 6)):
            payload = {"model": "visual", "choices": [" A", " B"], "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Compare these"}, image_part(left), image_part(right),
            ]}]}
            response = client.post(endpoint, json=payload)
            assert response.status_code == 200
            body = response.json()
            assert body["scores"] == [{"choice": " A", "logit": left}, {"choice": " B", "logit": right}]
            assert body["usage"] == {"prompt_tokens": 4, "completion_tokens": 0, "total_tokens": 4}
        assert client.post(endpoint, json=payload | {"model": "missing"}).status_code == 400
        assert client.post(endpoint, json=payload | {"choices": [" A"]}).status_code == 422
    with TestClient(create_app(vision_runners={"visual": FixtureRunner()})) as client:
        response = client.post(endpoint, json=payload)
        assert response.status_code == 400
        assert "does not support choice scoring" in response.json()["message"]
