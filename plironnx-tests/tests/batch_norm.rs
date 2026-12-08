// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from onnx-tests' tests/batch_norm/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod batch_norm_model {
    include!(concat!(env!("OUT_DIR"), "/model/batch_norm.rs"));
}

#[allow(dead_code)]
mod batch_norm_partial_constant_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/batch_norm_partial_constant.rs"
    ));
}

#[allow(dead_code)]
mod batch_norm_runtime_model {
    include!(concat!(env!("OUT_DIR"), "/model/batch_norm_runtime.rs"));
}

use burn::tensor::{Device, Tensor, TensorData, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn batch_norm_ir() {
    utils::assert_ir_snapshots(
        "batch_norm/batch_norm.onnx",
        [
            "batch_norm_onnx.expect.plir",
            "batch_norm_tensor.expect.plir",
            "batch_norm_llvm.expect.plir",
        ],
    );
}

/// Run `model_path` with the f32 tensor `inputs`, and return its f32 tensor output.
fn run_f32_inputs<const D: usize>(
    model_path: &str,
    inputs: &[TensorData],
    output_shape: [usize; D],
) -> Tensor<D> {
    let descriptors: Vec<Vec<u8>> = inputs
        .iter()
        .map(jit::build_input_descriptor::<f32>)
        .collect();
    let input_ptrs: Vec<*const u8> = descriptors.iter().map(|d| d.as_ptr()).collect();
    let mut output = jit::build_empty_output_descriptor(D);
    jit::compile(model_path).call(&input_ptrs, &[output.as_mut_ptr()]);
    jit::read_f32_output(&output, output_shape)
}

/// The rank-4 input of the runtime tests.
fn runtime_input(device: &Device) -> Tensor<4> {
    Tensor::<4>::from_floats(
        [[
            [[0.4967, -0.1383], [0.6477, 1.5230]],
            [[-0.2342, -0.2341], [1.5792, 0.7674]],
            [[-0.4695, 0.5426], [-0.4634, -0.4657]],
        ]],
        device,
    )
}

/// Check that a rank-3 and then a rank-4 batch normalization, with constant statistics,
/// match Burn.
#[test]
fn batch_norm() {
    let device: Device = Default::default();
    let input = Tensor::<3>::ones([1, 20, 1], &device);
    let expected = batch_norm_model::Model::default().forward(input.clone());
    let actual = jit::run_single_f32("batch_norm/batch_norm.onnx", &input, [1, 5, 2, 2]);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

/// Check that a batch normalization whose scale, bias, mean and variance are graph inputs
/// matches Burn.
#[test]
fn batch_norm_runtime() {
    let device: Device = Default::default();
    let input = runtime_input(&device);
    let scale = Tensor::<1>::from_floats([1.0, 2.0, 0.5], &device);
    let bias = Tensor::<1>::from_floats([0.0, 1.0, -1.0], &device);
    let mean = Tensor::<1>::from_floats([0.0, 0.5, -0.5], &device);
    let var = Tensor::<1>::from_floats([1.0, 2.0, 0.5], &device);
    let expected = batch_norm_runtime_model::Model::default().forward(
        input.clone(),
        scale.clone(),
        bias.clone(),
        mean.clone(),
        var.clone(),
    );
    let inputs = [
        input.to_data(),
        scale.to_data(),
        bias.to_data(),
        mean.to_data(),
        var.to_data(),
    ];
    let actual = run_f32_inputs("batch_norm/batch_norm_runtime.onnx", &inputs, [1, 3, 2, 2]);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

/// Check that a batch normalization with a constant scale and bias, and a mean and variance
/// that are graph inputs, matches Burn.
#[test]
fn batch_norm_partial_constant() {
    let device: Device = Default::default();
    let input = runtime_input(&device);
    let mean = Tensor::<1>::from_floats([0.0, 0.5, -0.5], &device);
    let var = Tensor::<1>::from_floats([1.0, 2.0, 0.5], &device);
    let expected = batch_norm_partial_constant_model::Model::default().forward(
        input.clone(),
        mean.clone(),
        var.clone(),
    );
    let inputs = [input.to_data(), mean.to_data(), var.to_data()];
    let actual = run_f32_inputs(
        "batch_norm/batch_norm_partial_constant.onnx",
        &inputs,
        [1, 3, 2, 2],
    );
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}
