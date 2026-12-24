// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from onnx-tests' tests/trilu/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod trilu_upper_model {
    include!(concat!(env!("OUT_DIR"), "/model/trilu_upper.rs"));
}

#[allow(dead_code)]
mod trilu_lower_model {
    include!(concat!(env!("OUT_DIR"), "/model/trilu_lower.rs"));
}

use burn::tensor::Device;

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn trilu_upper_ir() {
    utils::assert_ir_snapshots(
        "trilu/trilu_upper.onnx",
        [
            "trilu_upper_onnx.expect.plir",
            "trilu_upper_tensor.expect.plir",
            "trilu_upper_llvm.expect.plir",
        ],
    );
}

/// Check that the upper triangular part of each matrix matches Burn.
#[test]
fn trilu_upper() {
    let device: Device = Default::default();
    let input = jit::varied([2, 4, 4], &device) + 2.0;
    let expected = trilu_upper_model::Model::new(&device).forward(input.clone());
    let actual = jit::run_single_f32("trilu/trilu_upper.onnx", &input, [2, 4, 4]);
    actual.to_data().assert_eq(&expected.to_data(), true);
}

/// Check that the lower triangular part of each matrix matches Burn.
#[test]
fn trilu_lower() {
    let device: Device = Default::default();
    let input = jit::varied([2, 4, 4], &device) + 2.0;
    let expected = trilu_lower_model::Model::new(&device).forward(input.clone());
    let actual = jit::run_single_f32("trilu/trilu_lower.onnx", &input, [2, 4, 4]);
    actual.to_data().assert_eq(&expected.to_data(), true);
}
