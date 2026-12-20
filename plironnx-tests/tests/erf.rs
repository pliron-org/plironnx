// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/erf/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod erf_model {
    include!(concat!(env!("OUT_DIR"), "/model/erf.rs"));
}

use burn::tensor::{Device, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn erf_ir() {
    utils::assert_ir_snapshots(
        "erf/erf.onnx",
        [
            "erf_onnx.expect.plir",
            "erf_tensor.expect.plir",
            "erf_llvm.expect.plir",
        ],
    );
}

/// Check that the error function of each element matches Burn.
#[test]
fn erf() {
    let device: Device = Default::default();
    let input = jit::varied([1, 2, 3, 4], &device) * 2.0;
    let expected = erf_model::Model::default().forward(input.clone());
    let actual = jit::run_single_f32("erf/erf.onnx", &input, [1, 2, 3, 4]);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}
