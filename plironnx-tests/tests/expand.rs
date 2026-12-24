// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/expand/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod expand_model {
    include!(concat!(env!("OUT_DIR"), "/model/expand.rs"));
}

use burn::tensor::Device;

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Check that the expansion of a column to two columns matches Burn.
#[test]
fn expand() {
    let device: Device = Default::default();
    let input = jit::varied([2, 1], &device) + 1.0;
    let expected = expand_model::Model::new(&device).forward(input.clone());
    let actual = jit::run_single_f32("expand/expand.onnx", &input, [2, 2]);
    actual.to_data().assert_eq(&expected.to_data(), true);
}
