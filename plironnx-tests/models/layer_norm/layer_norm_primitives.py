#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.23.2",
#   "numpy",
# ]
# ///

# Generate layer_norm_primitives.onnx: a layer normalization built from primitive operators,
# as exported by PyTorch below opset 17, and means over dynamic dimensions.
#
#   x: [batch, seq, 8]
#
#   centered = x - ReduceMean(x, axis -1)
#   centered / Sqrt(ReduceMean(Pow(centered, 2), axis -1) + 1e-12) -> y0: [batch, seq, 8]
#   ReduceMean(x, axis 1, keepdims=0)                              -> y1: [batch, 8]
#   ReduceMean(x, axes [0, 1, 2], keepdims=1)                      -> y2: [1, 1, 1]

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET_VERSION = 16


def build_model():
    initializers = [
        numpy_helper.from_array(np.array(2.0, dtype=np.float32), "two"),
        numpy_helper.from_array(np.array(1e-12, dtype=np.float32), "epsilon"),
    ]
    nodes = [
        helper.make_node("ReduceMean", ["x"], ["mean"], axes=[-1]),
        helper.make_node("Sub", ["x", "mean"], ["centered"]),
        helper.make_node("Pow", ["centered", "two"], ["squared"]),
        helper.make_node("ReduceMean", ["squared"], ["variance"], axes=[-1]),
        helper.make_node("Add", ["variance", "epsilon"], ["stable_variance"]),
        helper.make_node("Sqrt", ["stable_variance"], ["std_dev"]),
        helper.make_node("Div", ["centered", "std_dev"], ["y0"]),
        helper.make_node("ReduceMean", ["x"], ["y1"], axes=[1], keepdims=0),
        helper.make_node("ReduceMean", ["x"], ["y2"], axes=[0, 1, 2]),
    ]
    graph = helper.make_graph(
        nodes,
        "layer_norm_primitives",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "seq", 8])],
        [
            helper.make_tensor_value_info("y0", TensorProto.FLOAT, ["batch", "seq", 8]),
            helper.make_tensor_value_info("y1", TensorProto.FLOAT, ["batch", 8]),
            helper.make_tensor_value_info("y2", TensorProto.FLOAT, [1, 1, 1]),
        ],
        initializer=initializers,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", OPSET_VERSION)]
    )


if __name__ == "__main__":
    onnx_model = build_model()
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, "layer_norm_primitives.onnx")
    print("Finished exporting model to layer_norm_primitives.onnx")
