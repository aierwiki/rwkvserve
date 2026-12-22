"""Recurrent generation for self-contained RWKV7 vision models."""

import json
from pathlib import Path

import torch

from rwkvserve.utils.device import initialize_device


def is_vision_checkpoint(path):
    config = Path(path) / "config.json"
    return config.is_file() and json.loads(config.read_text(encoding="utf-8")).get("model_type") == "rwkv7_vision"


class VisionRunner:
    @classmethod
    def from_pretrained(cls, model_path, *, device="cpu", dtype=None):
        try:
            from rwkvtune.data.tokenizers import AutoTokenizer
            from rwkvtune.vision.checkpoint import VisionCheckpoint
            from rwkvtune.vision.processing import official_short_answer_prefix
        except ImportError as error:
            raise ImportError("Vision checkpoints require rwkvtune with complete vision checkpoint support") from error
        from transformers import AutoProcessor

        initialize_device(device)
        device = torch.device(device)
        if dtype is None:
            dtype = torch.bfloat16 if device.type == "cuda" and not torch.version.hip else torch.float32
        checkpoint = VisionCheckpoint.from_pretrained(model_path)
        model = checkpoint.load_model(device=device, dtype=dtype)
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint.base))
        encoder = model.vision_encoder
        area = (encoder.tower.config.patch_size * encoder.spatial_merge_size) ** 2
        processor = AutoProcessor.from_pretrained(str(checkpoint.tower), min_pixels=area,
                                                  max_pixels=area * checkpoint.recipe["pixel_tokens"],
                                                  local_files_only=True)
        prefix = (tokenizer.encode(official_short_answer_prefix(checkpoint.base))
                  if checkpoint.recipe.get("official_short_answer") else [])
        return cls(model, tokenizer, processor, checkpoint.recipe, device, prefix)

    def __init__(self, model, tokenizer, processor, recipe, device, prefix):
        from rwkvtune.peft.lora.layer import LoraLinear
        from rwkvserve.models.rwkv7.model import RWKV7Model

        self.model, self.tokenizer, self.processor = model, tokenizer, processor
        self.recipe, self.device, self.prefix = recipe, device, prefix
        self.autocast_dtype = next(model.rwkv.parameters()).dtype
        with torch.device("meta"):
            decoder = RWKV7Model(model.rwkv.config)
        decoder.emb = model.rwkv.emb
        for name, module in model.rwkv.named_modules():
            if isinstance(module, LoraLinear):
                if not isinstance(decoder.get_submodule(name), torch.nn.Linear):
                    raise ValueError(f"Unexpected LoRA target in the RWKV7 decoder: {name}")
                decoder.set_submodule(name, module)
        # the model's own load_state_dict: a model whose embedding is normalized already has no first LayerNorm
        decoder.load_state_dict(model.rwkv.state_dict(), strict=True, assign=True)
        self.decoder = decoder.eval()

    def encode_images(self, images):
        return self.encode_image_regions(images, [None] * len(images))

    def encode_image_regions(self, images, regions):
        from rwkvtune.vision.processing import encode_image_grids, normalize_image_region, pool_image_grid

        encoder = self.model.vision_encoder
        unique = {id(image): image for image in images}
        grids = encode_image_grids(encoder, self.processor, self.device, list(unique.values()),
                                   encoder.spatial_merge_size)
        by_image = dict(zip(unique, grids, strict=True))
        return tuple(pool_image_grid(by_image[id(image)], self.recipe.get("pool_grid"), normalize_image_region(region))
                     for image, region in zip(images, regions, strict=True))

    def numbered_prompt_ids(self, question, image_counts):
        from rwkvtune.vision.processing import numbered_prompt_ids

        return numbered_prompt_ids(self.tokenizer, question, image_counts, self.model.image_token_id,
                                   self.recipe["image_placement"]) + self.prefix

    @torch.inference_mode()
    def _step(self, ids, features=None, state=None):
        tokens = torch.tensor([ids], device=self.device)
        dtype = self.autocast_dtype if self.autocast_dtype == torch.float16 else torch.bfloat16
        with torch.autocast("cuda", enabled=self.device.type == "cuda", dtype=dtype):
            if state is None:
                embeddings = self.model.embed_inputs(tokens, image_feats=features)
                logits, state = self.decoder.forward_from_embeddings_with_state(embeddings, logits_to_keep=1)
            else:
                logits, state = self.decoder.forward_with_state(tokens, state, logits_to_keep=1)
        return logits[0, -1].float(), state

    def _prefill(self, question, features):
        ids = self.numbered_prompt_ids(question, [len(feature) for feature in features])
        scores, state = self._step(ids, torch.cat(features) if features else None)
        return ids, scores, state

    @torch.inference_mode()
    def generate_from_features(self, question, image_features, max_new_tokens, numbered_images=True):
        if max_new_tokens <= 0:
            return ""
        _, scores, state = self._prefill(question, image_features)
        generated = []
        for step in range(max_new_tokens):
            token = int(scores.argmax())
            if token == 0:
                break
            generated.append(token)
            if step + 1 == max_new_tokens or self.tokenizer.decode(generated).endswith("\n\n"):
                break
            scores, state = self._step([token], state=state)
        return self.tokenizer.decode(generated).strip()

    @torch.inference_mode()
    def score_choices_from_features(self, question, image_features, choices):
        tokens = [self.tokenizer.encode(choice) for choice in choices]
        if any(len(token) != 1 for token in tokens):
            raise ValueError("Each exact continuation must tokenize to one token")
        selected = [token[0] for token in tokens]
        if len(set(selected)) != len(selected) or 0 in selected:
            raise ValueError("Choose distinct continuation tokens that do not end the response")
        ids, logits, _ = self._prefill(question, image_features)
        scores = logits[selected]
        if not torch.isfinite(scores).all():
            raise ValueError("Choice logits must be finite")
        return scores.tolist(), len(ids)
