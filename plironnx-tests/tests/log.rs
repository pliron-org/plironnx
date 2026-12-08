// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/log/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod log_model {
    include!(concat!(env!("OUT_DIR"), "/model/log.rs"));
}

use burn::tensor::{Device, Tensor, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn log_ir() {
    utils::assert_ir_snapshots(
        "log/log.onnx",
        [
            "log_onnx.expect.plir",
            "log_tensor.expect.plir",
            "log_llvm.expect.plir",
        ],
    );
}

/// Check that the natural logarithm of each element matches Burn.
#[test]
fn log() {
    let device: Device = Default::default();
    let input = Tensor::<4>::from_floats([[[[1.0, 4.0, 9.0, 25.0]]]], &device);
    let expected = log_model::Model::default().forward(input.clone());
    let actual = jit::run_single_f32("log/log.onnx", &input, [1, 1, 1, 4]);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}
