// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from onnx-tests' tests/maxpool/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod maxpool1d_model {
    include!(concat!(env!("OUT_DIR"), "/model/maxpool1d.rs"));
}

#[allow(dead_code)]
mod maxpool2d_model {
    include!(concat!(env!("OUT_DIR"), "/model/maxpool2d.rs"));
}

#[allow(dead_code)]
mod maxpool1d_ceil_mode_model {
    include!(concat!(env!("OUT_DIR"), "/model/maxpool1d_ceil_mode.rs"));
}

#[allow(dead_code)]
mod maxpool2d_ceil_mode_model {
    include!(concat!(env!("OUT_DIR"), "/model/maxpool2d_ceil_mode.rs"));
}

#[allow(dead_code)]
mod maxpool1d_asymmetric_padding_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/maxpool1d_asymmetric_padding.rs"
    ));
}

#[allow(dead_code)]
mod maxpool2d_asymmetric_padding_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/maxpool2d_asymmetric_padding.rs"
    ));
}

use burn::tensor::{Device, Int, Tensor};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn maxpool2d_ir() {
    utils::assert_ir_snapshots(
        "maxpool2d/maxpool2d.onnx",
        [
            "maxpool2d_onnx.expect.plir",
            "maxpool2d_tensor.expect.plir",
            "maxpool2d_llvm.expect.plir",
        ],
    );
}

/// Create a `shape`d tensor with `sin(i)` as the element at row-major position `i`.
/// The upstream tests have all-ones inputs, making them less effective for tests.
fn varied<const D: usize>(shape: [usize; D], device: &Device) -> Tensor<D> {
    let num_elements = shape.iter().product::<usize>() as i64;
    Tensor::<1, Int>::arange(0..num_elements, device)
        .float()
        .sin()
        .reshape(shape)
}

/// Check that a max pooling matches Burn.
fn check_max_pool<const D: usize>(
    model_path: &str,
    forward: impl Fn(Tensor<D>) -> Tensor<D>,
    input_shape: [usize; D],
) {
    let device: Device = Default::default();
    let input = varied(input_shape, &device);
    let expected = forward(input.clone());
    let output_shape: [usize; D] = expected.shape().dims();
    let actual = jit::run_single_f32(model_path, &input, output_shape);
    actual.to_data().assert_eq(&expected.to_data(), true);
}

/// Check a 1-D max pooling with a stride and padding.
#[test]
fn maxpool1d() {
    let model = maxpool1d_model::Model::default();
    check_max_pool("maxpool1d/maxpool1d.onnx", |x| model.forward(x), [1, 5, 5]);
}

/// Check a 2-D max pooling with strides, padding and dilations.
#[test]
fn maxpool2d() {
    let model = maxpool2d_model::Model::default();
    check_max_pool(
        "maxpool2d/maxpool2d.onnx",
        |x| model.forward(x),
        [1, 1, 5, 5],
    );
}

/// Check that a 1-D max pooling with `ceil_mode` includes the last, partial window.
#[test]
fn maxpool1d_ceil_mode() {
    let model = maxpool1d_ceil_mode_model::Model::default();
    check_max_pool(
        "maxpool1d_ceil_mode/maxpool1d_ceil_mode.onnx",
        |x| model.forward(x),
        [1, 1, 6],
    );
}

/// Check that a 2-D max pooling with `ceil_mode` includes the last, partial windows.
#[test]
fn maxpool2d_ceil_mode() {
    let model = maxpool2d_ceil_mode_model::Model::default();
    check_max_pool(
        "maxpool2d_ceil_mode/maxpool2d_ceil_mode.onnx",
        |x| model.forward(x),
        [1, 1, 6, 6],
    );
}

/// Check a 1-D max pooling with more padding at the end than at the start.
#[test]
fn maxpool1d_asymmetric_padding() {
    let model = maxpool1d_asymmetric_padding_model::Model::default();
    check_max_pool(
        "maxpool/maxpool1d_asymmetric_padding.onnx",
        |x| model.forward(x),
        [2, 4, 10],
    );
}

/// Check a 2-D max pooling with more padding at the end than at the start.
#[test]
fn maxpool2d_asymmetric_padding() {
    let model = maxpool2d_asymmetric_padding_model::Model::default();
    check_max_pool(
        "maxpool/maxpool2d_asymmetric_padding.onnx",
        |x| model.forward(x),
        [2, 4, 10, 15],
    );
}
