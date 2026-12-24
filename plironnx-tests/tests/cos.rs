// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/cos/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod cos_model {
    include!(concat!(env!("OUT_DIR"), "/model/cos.rs"));
}

use burn::tensor::{Device, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Check that the cosine of each element matches Burn.
#[test]
fn cos() {
    let device: Device = Default::default();
    let input = jit::varied([1, 1, 1, 4], &device) * 10.0;
    let expected = cos_model::Model::new(&device).forward(input.clone());
    let actual = jit::run_single_f32("cos/cos.onnx", &input, [1, 1, 1, 4]);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}
