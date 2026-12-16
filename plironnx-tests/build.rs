// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

use burn_onnx::ModelGen;

#[path = "tests/common/mod.rs"]
mod common;

fn main() {
    let models = [
        "add/add.onnx",
        "add/add_broadcast.onnx",
        "sub/sub.onnx",
        "sub/sub_broadcast.onnx",
        "sub/sub_int.onnx",
        "mul/mul.onnx",
        "mul/mul_broadcast.onnx",
        "div/div.onnx",
        "div/div_broadcast.onnx",
        "matmul/matmul.onnx",
        "matmul/matmul_ranks.onnx",
        "linear/linear.onnx",
        "gemm/gemm.onnx",
        "gemm/gemm_no_c.onnx",
        "gemm/gemm_non_unit_alpha_beta.onnx",
        "relu/relu.onnx",
        "constant/constant_f32.onnx",
        "constant/constant_tensor_f32.onnx",
        "cast/cast.onnx",
        "initializer_to_const/initializer_to_const.onnx",
        "identity/identity_only.onnx",
        "reshape/reshape.onnx",
        "flatten/flatten.onnx",
        "flatten/flatten_2d.onnx",
        "flatten/flatten_rank1.onnx",
        "exp/exp.onnx",
        "log/log.onnx",
        "sqrt/sqrt.onnx",
        "reduce/reduce_max.onnx",
        "reduce/reduce_sum.onnx",
        "softmax/softmax.onnx",
        "batch_norm/batch_norm.onnx",
        "batch_norm/batch_norm_partial_constant.onnx",
        "batch_norm/batch_norm_runtime.onnx",
        "log_softmax/log_softmax.onnx",
        "transpose/transpose.onnx",
        "conv1d/conv1d.onnx",
        "conv2d/conv2d.onnx",
        "conv/conv1d_asymmetric_padding.onnx",
        "conv/conv2d_asymmetric_padding.onnx",
        "maxpool1d/maxpool1d.onnx",
        "maxpool2d/maxpool2d.onnx",
        "maxpool1d_ceil_mode/maxpool1d_ceil_mode.onnx",
        "maxpool2d_ceil_mode/maxpool2d_ceil_mode.onnx",
        "maxpool/maxpool1d_asymmetric_padding.onnx",
        "maxpool/maxpool2d_asymmetric_padding.onnx",
        "avg_pool1d/avg_pool1d.onnx",
        "avg_pool2d/avg_pool2d.onnx",
        "avg_pool1d_ceil_mode/avg_pool1d_ceil_mode.onnx",
        "avg_pool2d_ceil_mode/avg_pool2d_ceil_mode.onnx",
        "avg_pool/avg_pool1d_asymmetric_padding.onnx",
        "avg_pool/avg_pool2d_asymmetric_padding.onnx",
        "concat/concat.onnx",
        "../../../examples/onnx-inference/src/model/mnist.onnx",
        "../../../examples/image-classification-web/src/model/squeezenet1_opset16.onnx",
    ]
    .map(|model| common::onnx_tests_dir().join(model));
    let local_models = [
        "mlp/mlp.onnx",
        "mlp/mlp_softmax.onnx",
        "mlp/mlp_dynamic_batch.onnx",
        "mlp/mlp_softmax_dynamic_batch.onnx",
        "reshape/reshape_dynamic.onnx",
        "softmax/softmax_middle_axis.onnx",
        "avg_pool/avg_pool2d_ceil_include_pad.onnx",
    ]
    .map(|model| common::local_models_dir().join(model));

    let mut model_gen = ModelGen::new();
    for model in models.iter().chain(&local_models) {
        println!("cargo:rerun-if-changed={}", model.display());
        model_gen.input(model.to_str().expect("non-utf8 path"));
    }
    model_gen.out_dir("model/").run_from_script();
}
