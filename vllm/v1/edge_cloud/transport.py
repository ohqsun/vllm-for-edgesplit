# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Control uses typed MessagePack. Only boundary activations cross the network."""

import hashlib

import msgspec

from .protocol import Message


def checkpoint_key(engine, name: str) -> str:
    config = engine.config.model_config
    hf = config.hf_text_config
    identity = (name, config.revision or getattr(hf, "_commit_hash", None),
                hf.model_type, hf.num_hidden_layers, hf.hidden_size, hf.vocab_size,
                str(config.dtype), engine.layout.cuts, engine.layout.tokens)
    return hashlib.sha256(msgspec.json.encode(identity)).hexdigest()


def pack(message: Message, frames=()):
    return [msgspec.msgpack.encode(message), *frames]


def unpack(frames):
    if not frames:
        raise ValueError("missing control frame")
    msg = msgspec.msgpack.decode(frames[0], type=Message)
    expected = 2 if msg.kind in ("work", "result") else 0
    if len(frames) != expected + 1:
        raise ValueError(f"{msg.kind} requires {expected} tensor frames")
    return msg, frames[1:]


def check_frames(frames, rows, width, element_size):
    expected = rows * width * element_size
    if len(frames) != 2 or any(len(buf) != expected for buf in frames):
        raise ValueError("boundary tensor shape or dtype mismatch")


def split_frames(frames, counts, row_bytes):
    views = [memoryview(buf) for buf in frames]
    if any(len(buf) != sum(counts) * row_bytes for buf in views):
        raise ValueError("cloud output does not cover every batch row")
    offset = 0
    for count in counts:
        end = offset + count * row_bytes
        yield tuple(buf[offset:end] for buf in views)
        offset = end
