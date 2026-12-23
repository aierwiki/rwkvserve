"""An official RWKV-7 release is one .pth file: its path is all a server needs. The tokenizer files beside the file are used when they are there, else
the World vocabulary that comes with the package (12-24: the weights loaded from the bare file, the tokenizer asked for a directory). CPU."""
import asyncio
import shutil

import pytest
import torch

from rwkvserve.api.model_manager import ModelConfig, ModelManager
from rwkvserve.api.protocol import ChatCompletionRequest
from rwkvserve.data.tokenizers import AutoTokenizer, get_vocab_path
from rwkvserve.models.configuration import RWKVConfig
from rwkvserve.models.rwkv7.model import RWKV7Model

TEXT = "User: 你好, how are you?\n\nAssistant: <think"


def test_the_vocabulary(tmp_path):
    directory, bare = tmp_path / "directory", tmp_path / "bare"
    for d in (directory, bare):
        d.mkdir()
        (d / "rwkv7-g1.pth").write_bytes(b"")
    shutil.copy(get_vocab_path(), directory)
    a, b, c = (AutoTokenizer.from_pretrained(str(p)) for p in (directory, directory / "rwkv7-g1.pth", bare / "rwkv7-g1.pth"))
    assert a.encode(TEXT) == b.encode(TEXT) == c.encode(TEXT) and c.decode(c.encode(TEXT)) == TEXT
    assert a.eos_token == b.eos_token == c.eos_token == "\n\n" and a.eos_token_id == b.eos_token_id == c.eos_token_id
    assert len(a) == len(b) == len(c)


def test_files_beside_the_weights_come_first(tmp_path):
    (tmp_path / "m.pth").write_bytes(b"")
    (tmp_path / "vocab.txt").write_text("".join(f"{i + 1} {bytes([i])!r} 1\n" for i in range(256)))
    (tmp_path / "tokenizer_config.json").write_text('{"eos_token": "!", "model_max_length": 77}')
    tokenizer = AutoTokenizer.from_pretrained(str(tmp_path / "m.pth"))
    assert tokenizer.encode("hi!") == [105, 106, 34] and tokenizer.eos_token_id == 34 and tokenizer.model_max_length == 77


def test_a_directory_still_needs_its_vocabulary(tmp_path):
    with pytest.raises(FileNotFoundError, match="Vocabulary file not found"):
        AutoTokenizer.from_pretrained(str(tmp_path))
    with pytest.raises(ValueError, match="Directory not found"):
        AutoTokenizer.from_pretrained(str(tmp_path / "none.pth"))


def test_a_server_with_nothing_but_the_file(tmp_path):
    torch.manual_seed(5)
    model = RWKV7Model(RWKVConfig(n_layer=2, n_embd=64, vocab_size=65536, head_size_a=32))
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.3)
    directory, bare = tmp_path / "directory", tmp_path / "bare"
    directory.mkdir(), bare.mkdir()
    torch.save(model.state_dict(), directory / "model.pth")
    shutil.copy(get_vocab_path(), directory)
    torch.save(model.state_dict(), bare / "rwkv7-g1.pth")

    async def reply(path):
        loaded = ModelManager(cache_config={"cache_level": "none"}).load_model(
            ModelConfig(name="tiny", path=str(path), device="cpu", dtype="fp32", max_batch_size=2))
        service = loaded.chat_service
        await service.start()
        answer = await service.create_chat_completion(ChatCompletionRequest(
            model="tiny", messages=[{"role": "user", "content": "你好"}], max_tokens=12, temperature=0))
        service.engine.stop_background_loop()
        await service.engine._loop_task
        return answer.choices[0].message.content, answer.usage.prompt_tokens, answer.usage.completion_tokens
    a, b = (asyncio.run(reply(path)) for path in (directory, bare / "rwkv7-g1.pth"))
    assert a == b and a[0] and a[2] > 0
