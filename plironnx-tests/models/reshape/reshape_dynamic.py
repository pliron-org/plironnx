#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.23.2",
#   "numpy",
# ]
# ///

# Generate reshape_dynamic.onnx: a tensor with two dynamic dimensions is reshaped
# to shapes whose dynamic dimensions are products of the input dimensions:
#
#   x: [batch, seq, 4, 6]
#     -> Reshape(x, [0, -1, 6]) -> y0: [batch, seq * 4, 6]
#     -> Flatten(x, axis=2)     -> y1: [batch * seq, 24]
#     -> Reshape(x, [-1, 2, 3]) -> y2: [batch * seq * 4, 2, 3]

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET_VERSION = 16


def build_model():
    initializers = [
        numpy_helper.from_array(np.array([0, -1, 6], dtype=np.int64), "shape0"),
        numpy_helper.from_array(np.array([-1, 2, 3], dtype=np.int64), "shape2"),
    ]
    nodes = [
        helper.make_node("Reshape", ["x", "shape0"], ["y0"]),
        helper.make_node("Flatten", ["x"], ["y1"], axis=2),
        helper.make_node("Reshape", ["x", "shape2"], ["y2"]),
    ]
    graph = helper.make_graph(
        nodes,
        "reshape_dynamic",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "seq", 4, 6])],
        [
            helper.make_tensor_value_info("y0", TensorProto.FLOAT, ["batch", "rows", 6]),
            helper.make_tensor_value_info("y1", TensorProto.FLOAT, ["items", 24]),
            helper.make_tensor_value_info("y2", TensorProto.FLOAT, ["pairs", 2, 3]),
        ],
        initializer=initializers,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", OPSET_VERSION)]
    )


if __name__ == "__main__":
    onnx_model = build_model()
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, "reshape_dynamic.onnx")
    print("Finished exporting model to reshape_dynamic.onnx")
