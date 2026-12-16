// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from onnx-tests' tests/conv/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod conv1d_model {
    include!(concat!(env!("OUT_DIR"), "/model/conv1d.rs"));
}

#[allow(dead_code)]
mod conv2d_model {
    include!(concat!(env!("OUT_DIR"), "/model/conv2d.rs"));
}

#[allow(dead_code)]
mod conv1d_asymmetric_padding_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/conv1d_asymmetric_padding.rs"
    ));
}

#[allow(dead_code)]
mod conv2d_asymmetric_padding_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/conv2d_asymmetric_padding.rs"
    ));
}

use burn::tensor::{Device, Tensor, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn conv2d_ir() {
    utils::assert_ir_snapshots(
        "conv2d/conv2d.onnx",
        [
            "conv2d_onnx.expect.plir",
            "conv2d_tensor.expect.plir",
            "conv2d_llvm.expect.plir",
        ],
    );
}

/// Check that a convolution matches Burn.
fn check_conv<const D: usize>(
    model_path: &str,
    forward: impl Fn(Tensor<D>) -> Tensor<D>,
    input_shape: [usize; D],
) {
    let device: Device = Default::default();
    let input = jit::varied(input_shape, &device);
    let expected = forward(input.clone());
    let output_shape: [usize; D] = expected.shape().dims();
    let actual = jit::run_single_f32(model_path, &input, output_shape);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

/// Check a 1-D convolution with 2 groups, a stride, padding and a dilation.
#[test]
fn conv1d() {
    let model = conv1d_model::Model::default();
    check_conv("conv1d/conv1d.onnx", |x| model.forward(x), [6, 4, 10]);
}

/// Check a 2-D convolution without padding.
#[test]
fn conv2d() {
    let model = conv2d_model::Model::default();
    check_conv("conv2d/conv2d.onnx", |x| model.forward(x), [2, 4, 10, 15]);
}

/// Check a 1-D convolution with more padding at the end than at the start.
#[test]
fn conv1d_asymmetric_padding() {
    let model = conv1d_asymmetric_padding_model::Model::default();
    check_conv(
        "conv/conv1d_asymmetric_padding.onnx",
        |x| model.forward(x),
        [2, 4, 10],
    );
}

/// Check a 2-D convolution with more padding at the end than at the start.
#[test]
fn conv2d_asymmetric_padding() {
    let model = conv2d_asymmetric_padding_model::Model::default();
    check_conv(
        "conv/conv2d_asymmetric_padding.onnx",
        |x| model.forward(x),
        [2, 4, 10, 15],
    );
}
