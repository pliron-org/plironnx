// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/sin/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod sin_model {
    include!(concat!(env!("OUT_DIR"), "/model/sin.rs"));
}

use burn::tensor::{Device, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn sin_ir() {
    utils::assert_ir_snapshots(
        "sin/sin.onnx",
        [
            "sin_onnx.expect.plir",
            "sin_tensor.expect.plir",
            "sin_llvm.expect.plir",
        ],
    );
}

/// Check that the sine of each element matches Burn.
#[test]
fn sin() {
    let device: Device = Default::default();
    let input = jit::varied([1, 1, 1, 4], &device) * 10.0;
    let expected = sin_model::Model::new(&device).forward(input.clone());
    let actual = jit::run_single_f32("sin/sin.onnx", &input, [1, 1, 1, 4]);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}
