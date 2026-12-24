// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

use std::{
    env, fs,
    path::{Path, PathBuf},
};

use burn_onnx::ModelGen;

#[path = "tests/common/mod.rs"]
mod common;

/// Models that are not in this repository:
/// `(environment variable for its path, generated model name, cfg set if it is present)`.
/// - `all-MiniLM-L6-v2`. See tests/bert.rs.
/// - `SmolLM-135M`. See tests/llama.rs.
const OPTIONAL_MODELS: [(&str, &str, &str); 2] = [
    ("MINILM_ONNX", "minilm", "has_minilm"),
    ("SMOLLM_ONNX", "smollm", "has_smollm"),
];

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
        "erf/erf.onnx",
        "exp/exp.onnx",
        "log/log.onnx",
        "sqrt/sqrt.onnx",
        "reduce/reduce_max.onnx",
        "reduce/reduce_mean.onnx",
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
        "gather/gather_1d_idx.onnx",
        "gather/gather_2d_idx.onnx",
        "gather/gather_negative_idx.onnx",
        "gather/gather_scalar.onnx",
        "gather/gather_scalar_out.onnx",
        "gather/gather_static_shape_indices.onnx",
        "slice/slice.onnx",
        "slice/slice_shape_runtime.onnx",
        "unsqueeze/unsqueeze_like.onnx",
        "neg/neg.onnx",
        "sigmoid/sigmoid.onnx",
        "sin/sin.onnx",
        "cos/cos.onnx",
        "equal/equal.onnx",
        "greater/greater.onnx",
        "where_op/where_op.onnx",
        "where_op/where_op_broadcast.onnx",
        "where_op/where_op_scalar_x.onnx",
        "trilu/trilu_upper.onnx",
        "trilu/trilu_lower.onnx",
        "range/range_static.onnx",
        "constant_of_shape/constant_of_shape_with_constant_input.onnx",
        "expand/expand.onnx",
        "scatter_nd/scatter_nd.onnx",
        "scatter_nd/scatter_nd_2d.onnx",
        "scatter_nd/scatter_nd_neg_idx.onnx",
        "attention/attention_4d.onnx",
        "attention/attention_attn_mask_float.onnx",
        "attention/attention_attn_mask_bool.onnx",
        "../../../examples/onnx-inference/src/model/mnist.onnx",
        "../../../examples/image-classification-web/src/model/squeezenet1_opset16.onnx",
    ]
    .map(|model| common::onnx_tests_dir().join(model));
    let local_models = [
        "bert/bert_tiny.onnx",
        "llama/llama_tiny.onnx",
        "mlp/mlp.onnx",
        "mlp/mlp_softmax.onnx",
        "mlp/mlp_dynamic_batch.onnx",
        "mlp/mlp_softmax_dynamic_batch.onnx",
        "reshape/reshape_dynamic.onnx",
        "layer_norm/layer_norm_primitives.onnx",
        "slice/slice_dynamic.onnx",
        "softmax/softmax_middle_axis.onnx",
        "avg_pool/avg_pool2d_ceil_include_pad.onnx",
    ]
    .map(|model| common::local_models_dir().join(model));

    let mut model_gen = ModelGen::new();
    for model in models.iter().chain(&local_models) {
        println!("cargo:rerun-if-changed={}", model.display());
        model_gen.input(model.to_str().expect("non-utf8 path"));
    }

    // The generated code has the name of the model file.
    for (env_var, name, cfg) in OPTIONAL_MODELS {
        println!("cargo:rerun-if-env-changed={env_var}");
        println!("cargo:rustc-check-cfg=cfg({cfg})");
        if let Some(model) = env::var_os(env_var).map(PathBuf::from) {
            println!("cargo:rerun-if-changed={}", model.display());
            println!("cargo:rustc-cfg={cfg}");
            let out_dir = env::var_os("OUT_DIR").expect("cargo sets OUT_DIR");
            let copy = Path::new(&out_dir).join(format!("{name}.onnx"));
            fs::copy(&model, &copy).expect("failed to copy an optional model");
            model_gen.input(copy.to_str().expect("non-utf8 path"));
        }
    }
    model_gen.out_dir("model/").run_from_script();
}
