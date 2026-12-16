// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from onnx-tests' tests/avg_pool/mod.rs (burn-onnx repo), and a test of
//! models/avg_pool/avg_pool2d_ceil_include_pad.onnx.

#[allow(dead_code)]
mod avg_pool1d_model {
    include!(concat!(env!("OUT_DIR"), "/model/avg_pool1d.rs"));
}

#[allow(dead_code)]
mod avg_pool2d_model {
    include!(concat!(env!("OUT_DIR"), "/model/avg_pool2d.rs"));
}

#[allow(dead_code)]
mod avg_pool1d_ceil_mode_model {
    include!(concat!(env!("OUT_DIR"), "/model/avg_pool1d_ceil_mode.rs"));
}

#[allow(dead_code)]
mod avg_pool2d_ceil_mode_model {
    include!(concat!(env!("OUT_DIR"), "/model/avg_pool2d_ceil_mode.rs"));
}

#[allow(dead_code)]
mod avg_pool1d_asymmetric_padding_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/avg_pool1d_asymmetric_padding.rs"
    ));
}

#[allow(dead_code)]
mod avg_pool2d_asymmetric_padding_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/avg_pool2d_asymmetric_padding.rs"
    ));
}

#[allow(dead_code)]
mod avg_pool2d_ceil_include_pad_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/avg_pool2d_ceil_include_pad.rs"
    ));
}

use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn avg_pool2d_ir() {
    utils::assert_ir_snapshots(
        "avg_pool2d/avg_pool2d.onnx",
        [
            "avg_pool2d_onnx.expect.plir",
            "avg_pool2d_tensor.expect.plir",
            "avg_pool2d_llvm.expect.plir",
        ],
    );
}

/// Check that an average pooling matches Burn.
fn check_average_pool<const D: usize>(
    model_path: impl AsRef<Path>,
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

/// Check 1-D average poolings: without padding, with counted padding, and with uncounted padding.
#[test]
fn avg_pool1d() {
    let device: Device = Default::default();
    let input = jit::varied([1, 5, 5], &device);
    let (no_pad, counted_pad, uncounted_pad) =
        avg_pool1d_model::Model::default().forward(input.clone());
    let expected = [no_pad, counted_pad, uncounted_pad];
    let shapes = expected.each_ref().map(|output| output.dims());
    let actual = jit::run_f32_outputs(
        "avg_pool1d/avg_pool1d.onnx",
        &input,
        &shapes.each_ref().map(|shape| &shape[..]),
    );
    for ((actual, expected), shape) in actual.into_iter().zip(expected).zip(shapes) {
        TensorData::new(actual, shape)
            .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
    }
}

/// Check 2-D average poolings: without padding, with counted padding, and with uncounted padding.
#[test]
fn avg_pool2d() {
    let device: Device = Default::default();
    let input = jit::varied([1, 1, 5, 5], &device);
    let (no_pad, counted_pad, uncounted_pad) =
        avg_pool2d_model::Model::default().forward(input.clone());
    let expected = [no_pad, counted_pad, uncounted_pad];
    let shapes = expected.each_ref().map(|output| output.dims());
    let actual = jit::run_f32_outputs(
        "avg_pool2d/avg_pool2d.onnx",
        &input,
        &shapes.each_ref().map(|shape| &shape[..]),
    );
    for ((actual, expected), shape) in actual.into_iter().zip(expected).zip(shapes) {
        TensorData::new(actual, shape)
            .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
    }
}

/// Check that a 1-D average pooling with `ceil_mode` averages the input part of the last window.
#[test]
fn avg_pool1d_ceil_mode() {
    let model = avg_pool1d_ceil_mode_model::Model::default();
    check_average_pool(
        "avg_pool1d_ceil_mode/avg_pool1d_ceil_mode.onnx",
        |x| model.forward(x),
        [1, 1, 6],
    );
}

/// Check that a 2-D average pooling with `ceil_mode` averages the input part of the last windows.
#[test]
fn avg_pool2d_ceil_mode() {
    let model = avg_pool2d_ceil_mode_model::Model::default();
    check_average_pool(
        "avg_pool2d_ceil_mode/avg_pool2d_ceil_mode.onnx",
        |x| model.forward(x),
        [1, 1, 6, 6],
    );
}

/// Check a 1-D average pooling with more padding at the end than at the start.
#[test]
fn avg_pool1d_asymmetric_padding() {
    let model = avg_pool1d_asymmetric_padding_model::Model::default();
    check_average_pool(
        "avg_pool/avg_pool1d_asymmetric_padding.onnx",
        |x| model.forward(x),
        [2, 4, 10],
    );
}

/// Check a 2-D average pooling with more padding at the end than at the start.
#[test]
fn avg_pool2d_asymmetric_padding() {
    let model = avg_pool2d_asymmetric_padding_model::Model::default();
    check_average_pool(
        "avg_pool/avg_pool2d_asymmetric_padding.onnx",
        |x| model.forward(x),
        [2, 4, 10, 15],
    );
}

/// Check a 2-D average pooling of a dynamic batch with `ceil_mode` and `count_include_pad`.
#[test]
fn avg_pool2d_ceil_include_pad() {
    // `count` must include the `pads` of the ONNX node.
    // It must not include the extra end padding added for `ceil_mode`.
    let model = avg_pool2d_ceil_include_pad_model::Model::default();
    check_average_pool(
        common::local_models_dir().join("avg_pool/avg_pool2d_ceil_include_pad.onnx"),
        |x| model.forward(x),
        [3, 2, 6, 7],
    );
}
