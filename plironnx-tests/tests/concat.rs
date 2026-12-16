// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from onnx-tests' tests/concat/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod concat_model {
    include!(concat!(env!("OUT_DIR"), "/model/concat.rs"));
}

use burn::tensor::Device;

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn concat_ir() {
    utils::assert_ir_snapshots(
        "concat/concat.onnx",
        [
            "concat_onnx.expect.plir",
            "concat_tensor.expect.plir",
            "concat_llvm.expect.plir",
        ],
    );
}

/// Check that concatenations along the channels match Burn.
#[test]
fn concat() {
    let device: Device = Default::default();
    let input = jit::varied([1, 2, 3, 5], &device);
    let expected = concat_model::Model::default().forward(input.clone());
    let actual = jit::run_single_f32("concat/concat.onnx", &input, [1, 18, 3, 5]);
    actual.to_data().assert_eq(&expected.to_data(), true);
}
