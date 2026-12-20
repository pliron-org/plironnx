#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.23.2",
#   "numpy",
# ]
# ///

# Generate bert_tiny.onnx: a BERT-style encoder with one small layer and random weights.
# Its structure is the same as the all-MiniLM-L6-v2 export in tests/bert.rs.
#
#   input_ids, attention_mask, token_type_ids: [batch, seq] (i64)
#
#   embeddings = word[input_ids] + type[token_type_ids] + position[position_ids[:, 0:seq]]
#   h = LayerNorm(embeddings)
#   h = LayerNorm(h + SelfAttention(h, attention_mask))
#   h = LayerNorm(h + Linear(Gelu(Linear(h))))           -> last_hidden_state: [batch, seq, 8]

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET_VERSION = 13
VOCAB, POSITIONS, HIDDEN, HEADS, INNER = 16, 8, 8, 2, 16
HEAD = HIDDEN // HEADS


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
        size = self.op("Gather", self.op("Shape", tensor), self.int64s(dim), axis=0)
        return self.op("Unsqueeze", size, self.int64s([0]))

    def linear(self, x, inputs, outputs):
        product = self.op("MatMul", x, self.weight(inputs, outputs))
        return self.op("Add", self.weight(outputs), product)

    def layer_norm(self, x, output=None):
        centered = self.op("Sub", x, self.op("ReduceMean", x, axes=[-1]))
        squared = self.op("Pow", centered, self.const(2.0))
        variance = self.op("ReduceMean", squared, axes=[-1])
        std_dev = self.op("Sqrt", self.op("Add", variance, self.const(1e-12)))
        scaled = self.op("Mul", self.op("Div", centered, std_dev), self.weight(HIDDEN))
        return self.op("Add", scaled, self.weight(HIDDEN), output=output)

    def gelu(self, x):
        erf = self.op("Erf", self.op("Div", x, self.const(np.sqrt(2.0))))
        product = self.op("Mul", x, self.op("Add", erf, self.const(1.0)))
        return self.op("Mul", product, self.const(0.5))

    def split_heads(self, x, perm):
        shape = [self.size(x, 0), self.size(x, 1), self.int64s([HEADS]), self.int64s([HEAD])]
        heads = self.op("Reshape", x, self.op("Concat", *shape, axis=0))
        return self.op("Transpose", heads, perm=perm)

    def attention(self, x, mask):
        query = self.split_heads(self.linear(x, HIDDEN, HIDDEN), [0, 2, 1, 3])
        key = self.split_heads(self.linear(x, HIDDEN, HIDDEN), [0, 2, 3, 1])
        value = self.split_heads(self.linear(x, HIDDEN, HIDDEN), [0, 2, 1, 3])
        scores = self.op("MatMul", query, key)
        scores = self.op("Div", scores, self.const(np.sqrt(HEAD)))
        weights = self.op("Softmax", self.op("Add", scores, mask), axis=-1)
        context = self.op("Transpose", self.op("MatMul", weights, value), perm=[0, 2, 1, 3])
        shape = [self.size(context, 0), self.size(context, 1), self.int64s([HIDDEN])]
        context = self.op("Reshape", context, self.op("Concat", *shape, axis=0))
        return self.linear(context, HIDDEN, HIDDEN)


def build_model():
    b = Builder()
    mask = b.op("Unsqueeze", "attention_mask", b.int64s([1]))
    mask = b.op("Unsqueeze", mask, b.int64s([2]))
    mask = b.op("Cast", mask, to=TensorProto.FLOAT)
    mask = b.op("Sub", b.const(1.0), mask)
    mask = b.op("Mul", mask, b.const(np.finfo(np.float32).min))

    seq = b.size("input_ids", 1)
    position_ids = b.int64s([np.arange(POSITIONS)])
    position_ids = b.op("Slice", position_ids, b.int64s([0]), seq, b.int64s([1]))
    words = b.op("Gather", b.weight(VOCAB, HIDDEN), "input_ids")
    types = b.op("Gather", b.weight(2, HIDDEN), "token_type_ids")
    positions = b.op("Gather", b.weight(POSITIONS, HIDDEN), position_ids)
    h = b.op("Add", b.op("Add", words, types), positions)

    h = b.layer_norm(h)
    h = b.layer_norm(b.op("Add", b.attention(h, mask), h))
    inner = b.gelu(b.linear(h, HIDDEN, INNER))
    b.layer_norm(b.op("Add", b.linear(inner, INNER, HIDDEN), h), output="last_hidden_state")

    graph = helper.make_graph(
        b.nodes,
        "bert_tiny",
        [
            helper.make_tensor_value_info(name, TensorProto.INT64, ["batch", "seq"])
            for name in ["input_ids", "attention_mask", "token_type_ids"]
        ],
        [
            helper.make_tensor_value_info(
                "last_hidden_state", TensorProto.FLOAT, ["batch", "seq", HIDDEN]
            )
        ],
        initializer=b.initializers,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", OPSET_VERSION)]
    )


if __name__ == "__main__":
    onnx_model = build_model()
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, "bert_tiny.onnx")
    print("Finished exporting model to bert_tiny.onnx")
