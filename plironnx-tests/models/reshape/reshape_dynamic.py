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
#
# The other shapes are computed from the shapes of tensors:
#
#   b, s = Gather(Shape(x), 0), Gather(Shape(x), 1)
#   x  -> Reshape(x, Concat([b], [s], [12], [2]))             -> y3: [batch, seq, 12, 2]
#   y1 -> Reshape(y1, Shape(x))                               -> y4: [batch, seq, 4, 6]
#   x  -> Reshape(x, Concat(Gather(Shape(x), [-3, 0]), [-1])) -> y5: [seq, batch, 24]
#   x  -> Unsqueeze(x, [1, -1])                               -> y6: [batch, 1, seq, 4, 6, 1]
#
# The sizes of the last dimensions of y3, y4 and y5 are not declared.
# The importer must compute them.

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET_VERSION = 16


def build_model():
    initializers = [
        numpy_helper.from_array(np.array([0, -1, 6], dtype=np.int64), "shape0"),
        numpy_helper.from_array(np.array([-1, 2, 3], dtype=np.int64), "shape2"),
        numpy_helper.from_array(np.array(0, dtype=np.int64), "zero"),
        numpy_helper.from_array(np.array(1, dtype=np.int64), "one"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "axes"),
        numpy_helper.from_array(np.array([12], dtype=np.int64), "twelve"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "two"),
        numpy_helper.from_array(np.array([-3, 0], dtype=np.int64), "seq_batch"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), "rest"),
        numpy_helper.from_array(np.array([1, -1], dtype=np.int64), "new_axes"),
    ]
    nodes = [
        helper.make_node("Reshape", ["x", "shape0"], ["y0"]),
        helper.make_node("Flatten", ["x"], ["y1"], axis=2),
        helper.make_node("Reshape", ["x", "shape2"], ["y2"]),
        helper.make_node("Shape", ["x"], ["x_shape"]),
        helper.make_node("Gather", ["x_shape", "zero"], ["b"], axis=0),
        helper.make_node("Gather", ["x_shape", "one"], ["s"], axis=0),
        helper.make_node("Unsqueeze", ["b", "axes"], ["b1"]),
        helper.make_node("Unsqueeze", ["s", "axes"], ["s1"]),
        helper.make_node("Concat", ["b1", "s1", "twelve", "two"], ["shape3"], axis=0),
        helper.make_node("Reshape", ["x", "shape3"], ["y3"]),
        helper.make_node("Reshape", ["y1", "x_shape"], ["y4"]),
        helper.make_node("Gather", ["x_shape", "seq_batch"], ["sb"], axis=0),
        helper.make_node("Concat", ["sb", "rest"], ["shape5"], axis=0),
        helper.make_node("Reshape", ["x", "shape5"], ["y5"]),
        helper.make_node("Unsqueeze", ["x", "new_axes"], ["y6"]),
    ]
    graph = helper.make_graph(
        nodes,
        "reshape_dynamic",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "seq", 4, 6])],
        [
            helper.make_tensor_value_info("y0", TensorProto.FLOAT, ["batch", "rows", 6]),
            helper.make_tensor_value_info("y1", TensorProto.FLOAT, ["items", 24]),
            helper.make_tensor_value_info("y2", TensorProto.FLOAT, ["pairs", 2, 3]),
            helper.make_tensor_value_info("y3", TensorProto.FLOAT, ["batch", "seq", "y3_2", "y3_3"]),
            helper.make_tensor_value_info("y4", TensorProto.FLOAT, ["batch", "seq", "y4_2", "y4_3"]),
            helper.make_tensor_value_info("y5", TensorProto.FLOAT, ["seq", "batch", "y5_2"]),
            helper.make_tensor_value_info("y6", TensorProto.FLOAT, ["batch", 1, "seq", 4, 6, 1]),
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
