// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/range/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod range_static_model {
    include!(concat!(env!("OUT_DIR"), "/model/range_static.rs"));
}

use burn::tensor::Device;

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn range_static_ir() {
    utils::assert_ir_snapshots(
        "range/range_static.onnx",
        [
            "range_static_onnx.expect.plir",
            "range_static_tensor.expect.plir",
            "range_static_llvm.expect.plir",
        ],
    );
}

/// Check that a range with constant start, limit and delta matches Burn.
#[test]
fn range_static() {
    let device: Device = Default::default();
    let expected = range_static_model::Model::new(&device).forward();
    let mut output = jit::build_empty_output_descriptor(1);
    jit::run_packed("range/range_static.onnx", &[], &[output.as_mut_ptr()]);
    assert_eq!(
        jit::read_output::<i64>(&output, &expected.dims()),
        expected.to_data().as_slice::<i64>().unwrap()
    );
}
