// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/sigmoid/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod sigmoid_model {
    include!(concat!(env!("OUT_DIR"), "/model/sigmoid.rs"));
}

use burn::tensor::{Device, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Check that the sigmoid of each element matches Burn.
#[test]
fn sigmoid() {
    let device: Device = Default::default();
    let input = jit::varied([2, 3], &device) * 4.0;
    let expected = sigmoid_model::Model::new(&device).forward(input.clone());
    let actual = jit::run_single_f32("sigmoid/sigmoid.onnx", &input, [2, 3]);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}
