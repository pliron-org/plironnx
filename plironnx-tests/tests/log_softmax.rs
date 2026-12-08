// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/log_softmax/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod log_softmax_model {
    include!(concat!(env!("OUT_DIR"), "/model/log_softmax.rs"));
}

use burn::tensor::{Device, Tensor, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn log_softmax_ir() {
    utils::assert_ir_snapshots(
        "log_softmax/log_softmax.onnx",
        [
            "log_softmax_onnx.expect.plir",
            "log_softmax_tensor.expect.plir",
            "log_softmax_llvm.expect.plir",
        ],
    );
}

/// Check that the log-softmax along dimension 1 matches Burn.
#[test]
fn log_softmax() {
    let device: Device = Default::default();
    let input = Tensor::<2>::from_floats(
        [
            [0.33669037, 0.128_809_4, 0.23446237],
            [0.23033303, -1.122_856_4, -0.18632829],
        ],
        &device,
    );
    let expected = log_softmax_model::Model::default().forward(input.clone());
    let actual = jit::run_single_f32("log_softmax/log_softmax.onnx", &input, [2, 3]);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}
