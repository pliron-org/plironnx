#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.23.2",
#   "numpy",
# ]
# ///

# Generate llama_tiny.onnx: a Llama-style decoder with one small layer and random weights.
# It uses the same structure as the SmolLM-135M export tested in tests/llama.rs.
#
#   input_ids, position_ids: [batch, seq] (i64)
#   attention_mask: [batch, past + seq] (i64)
#   past_key_values.0.{key,value}: [batch, KV_HEADS, past, HEAD] (f32)
#
#   h = Embedding(input_ids)
#   h = h + SelfAttention(RMSNorm(h), mask, cos, sin, past)
#   h = h + Linear(SiLU(Linear(RMSNorm(h))) * Linear(RMSNorm(h)))
#   logits = RMSNorm(h) * transpose(Embedding)                     -> logits: [batch, seq, VOCAB]
#   present.0.{key,value}: [batch, KV_HEADS, past + seq, HEAD]

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET_VERSION = 14
VOCAB, HIDDEN, HEADS, KV_HEADS, INNER = 16, 8, 2, 1, 16
HEAD = HIDDEN // HEADS
FLOAT_MIN = float(np.finfo(np.float32).min)


class Builder:
    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.nodes = []
        self.initializers = []

    def const(self, value, dtype=np.float32):
        name = f"c{len(self.initializers)}"
        self.initializers.append(numpy_helper.from_array(np.asarray(value, dtype), name))
        return name

    def int64s(self, value):
        return self.const(value, np.int64)

    def weight(self, *shape):
        return self.const(self.rng.normal(0.0, 0.5, shape))

    def op(self, op_type, *inputs, output=None, **attributes):
        output = output or f"v{len(self.nodes)}"
        self.nodes.append(helper.make_node(op_type, list(inputs), [output], **attributes))
        return output

    def size(self, tensor, dim):
        """The size of `dim` of `tensor`, as a scalar."""
        return self.op("Gather", self.op("Shape", tensor), self.int64s(dim), axis=0)

    def vector(self, scalar):
        return self.op("Unsqueeze", scalar, self.int64s([0]))

    def shape_of(self, x, *dims):
        """A shape with an element for each of `dims`: the size of `dim` of `x` for `(dim,)`,
        and the constant size `dim` for an int."""
        sizes = [
            self.vector(self.size(x, dim[0])) if isinstance(dim, tuple) else self.int64s([dim])
            for dim in dims
        ]
        return self.op("Concat", *sizes, axis=0)

    def slice(self, x, start, end, axis):
        """`x[start:end]` along `axis`, where `start` and `end` are tensor names."""
        return self.op("Slice", x, start, end, self.int64s([axis]), self.int64s([1]))

    def resolve_shape(self, shape, rank):
        """Replace each -1 of `shape` by 1, as the export does for the target of an Expand."""
        is_unknown = self.op("Equal", shape, self.int64s([-1] * rank))
        return self.op("Where", is_unknown, self.int64s([1] * rank), shape)

    def rms_norm(self, x):
        variance = self.op("ReduceMean", self.op("Pow", x, self.const(2.0)), axes=[-1])
        std_dev = self.op("Sqrt", self.op("Add", variance, self.const(1e-5)))
        normalized = self.op("Mul", x, self.op("Div", self.const(1.0), std_dev))
        return self.op("Mul", self.weight(HIDDEN), normalized)

    def causal_mask(self, h, attention_mask):
        """The [batch, 1, seq, past + seq] mask: 0 where a token is seen, and FLOAT_MIN where
        it is in the future or a padding token."""
        past = self.size("past_key_values.0.key", 2)
        seq = self.size(h, 1)
        total = self.op("Add", past, seq)
        mask_len = self.size(attention_mask, 1)
        mask_shape = self.op("Concat", self.vector(seq), self.vector(mask_len), axis=0)
        future = self.op(
            "ConstantOfShape",
            mask_shape,
            value=helper.make_tensor("value", TensorProto.FLOAT, [1], [FLOAT_MIN]),
        )
        future = self.op("Trilu", future, self.int64s(1), upper=1)
        cache_position = self.op("Range", past, total, self.int64s(1))
        positions = self.op("Range", self.int64s(0), mask_len, self.int64s(1))
        is_future = self.op(
            "Greater", positions, self.op("Reshape", cache_position, self.int64s([-1, 1]))
        )
        future = self.op("Mul", future, self.op("Cast", is_future, to=TensorProto.FLOAT))
        future = self.op("Unsqueeze", future, self.int64s([0, 1]))
        target = self.op(
            "Concat",
            self.vector(self.size(h, 0)),
            self.int64s([1]),
            self.int64s([-1]),
            self.int64s([-1]),
            axis=0,
        )
        causal = self.op("Expand", future, self.resolve_shape(target, 4))

        # Mask the padding tokens of `attention_mask`.
        causal_slice = self.slice(causal, self.int64s([0]), self.vector(mask_len), 3)
        padding = self.op("Unsqueeze", attention_mask, self.int64s([1, 2]))
        padding = self.op("Add", causal_slice, self.op("Cast", padding, to=TensorProto.FLOAT))
        is_padding = self.op("Equal", padding, self.const(0.0))
        masked = self.op("Where", is_padding, self.const(FLOAT_MIN), causal_slice)

        # Scatter the masked slice back into the mask, with the index of each element.
        causal_shape = self.op("Shape", causal)
        ranges = [
            self.op(
                "Range",
                self.int64s(0),
                self.op("Gather", causal_shape, self.int64s(dim), axis=0),
                self.int64s(1),
            )
            for dim in [0, 2, 3]
        ]
        batch_index = self.op("Reshape", ranges[0], self.int64s([-1, 1, 1, 1]))
        head_index = self.int64s([[[0]]])
        row_index = self.op("Reshape", ranges[1], self.int64s([-1, 1]))
        col_index = self.slice(ranges[2], self.int64s([0]), self.vector(mask_len), 0)
        grid = self.op("Add", self.op("Add", batch_index, row_index), col_index)
        grid_shape = self.resolve_shape(self.op("Shape", grid), 4)
        indices = [
            self.op("Unsqueeze", self.op("Expand", index, grid_shape), self.int64s([-1]))
            for index in [batch_index, head_index, row_index, col_index]
        ]
        indices = self.op("Concat", *indices, axis=-1)
        updates = self.op("Expand", masked, self.op("Shape", causal_slice))
        return self.op("ScatterND", causal, indices, updates)

    def rotary(self, h):
        """The cos and sin of the rotation angles, of shape [batch, 1, seq, HEAD]."""
        inv_freq = 1.0 / (10000.0 ** (np.arange(0, HEAD, 2) / HEAD))
        inv_freq = self.const(inv_freq.reshape(1, HEAD // 2, 1))
        target = self.op(
            "Concat", self.vector(self.size(h, 0)), self.int64s([-1]), self.int64s([1]), axis=0
        )
        inv_freq = self.op("Expand", inv_freq, self.resolve_shape(target, 3))
        positions = self.op("Unsqueeze", "position_ids", self.int64s([1]))
        positions = self.op("Cast", positions, to=TensorProto.FLOAT)
        freqs = self.op("Transpose", self.op("MatMul", inv_freq, positions), perm=[0, 2, 1])
        angles = self.op("Concat", freqs, freqs, axis=-1)
        cos = self.op("Unsqueeze", self.op("Cos", angles), self.int64s([1]))
        sin = self.op("Unsqueeze", self.op("Sin", angles), self.int64s([1]))
        return cos, sin

    def split_heads(self, x, inputs, heads):
        x = self.op("MatMul", x, self.weight(inputs, heads * HEAD))
        x = self.op("Reshape", x, self.shape_of(x, (0,), (1,), -1, HEAD))
        return self.op("Transpose", x, perm=[0, 2, 1, 3])

    def rotate(self, x, cos, sin):
        """`x * cos + rotate_half(x) * sin`."""
        half = HEAD // 2
        first = self.slice(x, self.int64s([0]), self.int64s([half]), 3)
        second = self.slice(x, self.int64s([half]), self.int64s([np.iinfo(np.int64).max]), 3)
        rotated = self.op("Concat", self.op("Neg", second), first, axis=-1)
        return self.op("Add", self.op("Mul", x, cos), self.op("Mul", rotated, sin))

    def repeat_kv(self, x):
        """Repeat each of the KV_HEADS heads of `x` for HEADS // KV_HEADS query heads."""
        target = self.shape_of(x, (0,), KV_HEADS, HEADS // KV_HEADS, (2,), HEAD)
        shape = self.shape_of(x, (0,), HEADS, (2,), HEAD)
        x = self.op("Unsqueeze", x, self.int64s([2]))
        x = self.op("Expand", x, self.resolve_shape(target, 5))
        return self.op("Reshape", x, shape)

    def attention(self, x, mask, cos, sin):
        query = self.rotate(self.split_heads(x, HIDDEN, HEADS), cos, sin)
        key = self.rotate(self.split_heads(x, HIDDEN, KV_HEADS), cos, sin)
        value = self.split_heads(x, HIDDEN, KV_HEADS)
        key = self.op("Concat", "past_key_values.0.key", key, axis=-2, output="present.0.key")
        value = self.op(
            "Concat", "past_key_values.0.value", value, axis=-2, output="present.0.value"
        )
        key, value = self.repeat_kv(key), self.repeat_kv(value)

        mask = self.slice(mask, self.int64s([0]), self.vector(self.size(key, 2)), 3)
        # The export scales both the query and the key by the square root of the scale.
        scale = self.const(1.0 / np.sqrt(np.sqrt(HEAD)))
        query = self.op("Mul", query, scale)
        key = self.op("Mul", self.op("Transpose", key, perm=[0, 1, 3, 2]), scale)
        scores = self.op("Add", self.op("MatMul", query, key), mask)
        context = self.op("MatMul", self.op("Softmax", scores, axis=-1), value)
        context = self.op("Transpose", context, perm=[0, 2, 1, 3])
        context = self.op("Reshape", context, self.shape_of(context, (0,), (1,), -1))
        return self.op("MatMul", context, self.weight(HIDDEN, HIDDEN))

    def mlp(self, x):
        gate = self.op("MatMul", x, self.weight(HIDDEN, INNER))
        gate = self.op("Mul", gate, self.op("Sigmoid", gate))
        up = self.op("MatMul", x, self.weight(HIDDEN, INNER))
        return self.op("MatMul", self.op("Mul", gate, up), self.weight(INNER, HIDDEN))


def build_model():
    b = Builder()
    embedding = b.weight(VOCAB, HIDDEN)
    h = b.op("Gather", embedding, "input_ids")
    mask = b.causal_mask(h, "attention_mask")
    cos, sin = b.rotary(h)
    h = b.op("Add", h, b.attention(b.rms_norm(h), mask, cos, sin))
    h = b.op("Add", h, b.mlp(b.rms_norm(h)))
    b.op("MatMul", b.rms_norm(h), b.op("Transpose", embedding, perm=[1, 0]), output="logits")

    int64_input = lambda name, dims: helper.make_tensor_value_info(name, TensorProto.INT64, dims)
    cache = lambda name, length: helper.make_tensor_value_info(
        name, TensorProto.FLOAT, ["batch", KV_HEADS, length, HEAD]
    )
    graph = helper.make_graph(
        b.nodes,
        "llama_tiny",
        [
            int64_input("input_ids", ["batch", "seq"]),
            int64_input("attention_mask", ["batch", "total"]),
            int64_input("position_ids", ["batch", "seq"]),
            cache("past_key_values.0.key", "past"),
            cache("past_key_values.0.value", "past"),
        ],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "seq", VOCAB]),
            cache("present.0.key", "total"),
            cache("present.0.value", "total"),
        ],
        initializer=b.initializers,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", OPSET_VERSION)]
    )


if __name__ == "__main__":
    onnx_model = build_model()
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, "llama_tiny.onnx")
    print("Finished exporting model to llama_tiny.onnx")
