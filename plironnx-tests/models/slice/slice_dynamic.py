#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.23.2",
#   "numpy",
# ]
# ///

# Generate slice_dynamic.onnx: slices whose result sizes depend on a dynamic dimension.
#
#   x: [batch, seq, 4], table: constant of shape [1, 8, 4]
#
#   table[:, 0:seq]         -> y0: [1, min(seq, 8), 4]
#   x[:, 0:3]               -> y1: [batch, min(seq, 3), 4]
#   x[:, ::2, -3:-1]        -> y2: [batch, ceil(seq / 2), 2]

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET_VERSION = 16


def int64s(name, values):
    return numpy_helper.from_array(np.array(values, dtype=np.int64), name)


def build_model():
    table = np.arange(32, dtype=np.float32).reshape(1, 8, 4) * 0.5
    initializers = [
        numpy_helper.from_array(table, "table"),
        int64s("one", 1),
        int64s("axis0", [0]),
        int64s("starts", [0]),
        int64s("axis1", [1]),
        int64s("ends1", [3]),
        int64s("starts2", [0, -3]),
        int64s("ends2", [np.iinfo(np.int64).max, -1]),
        int64s("axes2", [1, 2]),
        int64s("steps2", [2, 1]),
    ]
    nodes = [
        helper.make_node("Shape", ["x"], ["x_shape"]),
        helper.make_node("Gather", ["x_shape", "one"], ["seq"], axis=0),
        helper.make_node("Unsqueeze", ["seq", "axis0"], ["ends0"]),
        helper.make_node("Slice", ["table", "starts", "ends0", "axis1"], ["y0"]),
        helper.make_node("Slice", ["x", "starts", "ends1", "axis1"], ["y1"]),
        helper.make_node("Slice", ["x", "starts2", "ends2", "axes2", "steps2"], ["y2"]),
    ]
    graph = helper.make_graph(
        nodes,
        "slice_dynamic",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "seq", 4])],
        [
            helper.make_tensor_value_info("y0", TensorProto.FLOAT, [1, "seq0", 4]),
            helper.make_tensor_value_info("y1", TensorProto.FLOAT, ["batch", "seq1", 4]),
            helper.make_tensor_value_info("y2", TensorProto.FLOAT, ["batch", "seq2", 2]),
        ],
        initializer=initializers,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", OPSET_VERSION)]
    )


if __name__ == "__main__":
    onnx_model = build_model()
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, "slice_dynamic.onnx")
    print("Finished exporting model to slice_dynamic.onnx")
