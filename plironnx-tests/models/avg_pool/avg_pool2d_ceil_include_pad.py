#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.23.2",
#   "numpy",
# ]
# ///

# Generate avg_pool2d_ceil_include_pad.onnx: an average pooling of a dynamic batch, with
# both `ceil_mode` and `count_include_pad`:
#
#   x: [batch, 2, 6, 7]
#     -> AveragePool(x, kernel [3, 2], strides [2, 2], pads [1, 1, 1, 1]) -> y: [batch, 2, 4, 4]
#
# `ceil_mode` adds a last, partial window along the height. The part of that window that is
# outside the padded input is not counted.

import onnx
from onnx import TensorProto, helper

OPSET_VERSION = 19


def build_model():
    node = helper.make_node(
        "AveragePool",
        ["x"],
        ["y"],
        kernel_shape=[3, 2],
        strides=[2, 2],
        pads=[1, 1, 1, 1],
        ceil_mode=1,
        count_include_pad=1,
    )
    graph = helper.make_graph(
        [node],
        "avg_pool2d_ceil_include_pad",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 2, 6, 7])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 2, "h", "w"])],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", OPSET_VERSION)]
    )


if __name__ == "__main__":
    onnx_model = build_model()
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, "avg_pool2d_ceil_include_pad.onnx")
    print("Finished exporting model to avg_pool2d_ceil_include_pad.onnx")
