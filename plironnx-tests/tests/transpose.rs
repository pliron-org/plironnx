// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/transpose/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod transpose_model {
    include!(concat!(env!("OUT_DIR"), "/model/transpose.rs"));
}

use burn::tensor::{Device, Int, Tensor};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn transpose_ir() {
    utils::assert_ir_snapshots(
        "transpose/transpose.onnx",
        [
            "transpose_onnx.expect.plir",
            "transpose_tensor.expect.plir",
            "transpose_llvm.expect.plir",
        ],
    );
}

/// Check that the elements are permuted with `perm = [2, 0, 1]`, as in Burn.
#[test]
fn transpose() {
    let device: Device = Default::default();
    let input = Tensor::<1, Int>::arange(0..24, &device)
        .float()
        .reshape([2, 3, 4]);
    let expected = transpose_model::Model::new(&device).forward(input.clone());
    let actual = jit::run_single_f32("transpose/transpose.onnx", &input, [4, 2, 3]);
    actual.to_data().assert_eq(&expected.to_data(), true);
}
