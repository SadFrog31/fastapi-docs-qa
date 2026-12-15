"""Offline CPU adapter for one checksum-pinned F16 Nomic v1.5 GGUF."""

import hashlib
import math
import struct
from io import BytesIO

SHA256 = "970aa74c0a90ef7482477cf803618e776e173c007bf957f635f1015bfcfef0e6"


def _unpack(raw, torch):
    # This is deliberately not a general GGUF parser. The digest check
    # precedes reading sizes, metadata, or tensor offsets.
    stream = BytesIO(raw)

    def number(fmt):
        return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]

    def string():
        return stream.read(number("Q")).decode()

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            subtype = number("I")
            return [value(subtype) for _ in range(number("Q"))]
        return number("BbHhIif?"[kind])

    stream.seek(8)  # GGUF magic and version
    count = number("Q")
    metadata = {string(): value(number("I")) for _ in range(number("Q"))}
    offsets = {}
    for _ in range(count):
        name = string()
        shape = [number("Q") for _ in range(number("I"))][::-1]
        dtype = {0: torch.float32, 1: torch.float16}[number("I")]
        offsets[name] = (shape, dtype, number("Q"))
    start = (stream.tell() + 31) // 32 * 32
    tensors = {
        k: torch.frombuffer(
            raw, dtype=dtype, count=math.prod(shape), offset=start + offset
        ).reshape(shape)
        for k, (shape, dtype, offset) in offsets.items()
    }
    return metadata["tokenizer.ggml.tokens"], tensors


def _state(weights):
    result = {}
    for src, dst in [
        ("token_embd", "embeddings.word_embeddings"),
        ("token_types", "embeddings.token_type_embeddings"),
        ("token_embd_norm", "embeddings.LayerNorm"),
    ]:
        result[dst + ".weight"] = weights[src + ".weight"]
    result["embeddings.LayerNorm.bias"] = weights["token_embd_norm.bias"]
    for i in range(12):
        src = f"blk.{i}."
        dst = f"layers.{i}."
        for letter, weight in zip(
            "qkv", weights[src + "attn_qkv.weight"].chunk(3), strict=True
        ):
            result[dst + f"self_attn.{letter}_proj.weight"] = weight
        result[dst + "self_attn.o_proj.weight"] = weights[src + "attn_output.weight"]
        for projection in ("up", "gate", "down"):
            result[dst + f"mlp.{projection}_proj.weight"] = weights[
                src + f"ffn_{projection}.weight"
            ]
        for source, target in [
            ("attn_output_norm", "post_attention_layernorm"),
            ("layer_output_norm", "post_mlp_layernorm"),
        ]:
            for part in ("weight", "bias"):
                result[dst + target + "." + part] = weights[src + source + "." + part]
    return result


def load_encoder(path):
    if path.stat().st_size != 274290656:
        raise ValueError("Expected the pinned Nomic SHA-256 and size")
    raw = bytearray(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Nomic SHA-256 mismatch")
    import torch  # pyright: ignore[reportMissingImports]  # optional "dense" extra
    from transformers import BertTokenizer, NomicBertConfig, NomicBertModel  # pyright: ignore[reportMissingImports]

    tokens, weights = _unpack(raw, torch)
    # GGUF encodes word starts with U+2581. WordPiece marks continuations.
    vocab = {}
    for i, t in enumerate(tokens):
        if not isinstance(t, str):
            raise TypeError("Invalid vocabulary token")
        word = (
            t
            if t.startswith("[") and t.endswith("]")
            else t[1:]
            if t.startswith("▁")
            else "##" + t
        )
        vocab[word] = i
    tokenizer = BertTokenizer(vocab=vocab)
    if len(vocab) != len(tokens) or tokenizer("Hello world!")["input_ids"] != [
        101,
        7592,
        2088,
        999,
        102,
    ]:
        raise ValueError("Unexpected WordPiece vocabulary")
    config = NomicBertConfig(vocab_size=len(tokens))
    model = NomicBertModel(config)
    model.load_state_dict(_state(weights), strict=True)
    model.eval()

    @torch.inference_mode()
    def encode(texts):
        batch = tokenizer(texts, padding=True, return_tensors="pt")
        if batch["input_ids"].shape[1] > config.max_position_embeddings:
            raise ValueError("Embedding input too long")
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        centered = torch.nn.functional.layer_norm(pooled, (config.hidden_size,))
        return torch.nn.functional.normalize(centered).tolist()

    return encode
