// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/constant_of_shape/mod.rs (burn-onnx repo).

#[allow(dead_code, clippy::unnecessary_cast)]
mod constant_of_shape_with_constant_input_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/constant_of_shape_with_constant_input.rs"
    ));
}

use burn::tensor::Device;

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Check that a tensor of a constant shape, filled with an int64 value, matches Burn.
#[test]
fn constant_of_shape_with_constant_input() {
    let device: Device = Default::default();
    let expected = constant_of_shape_with_constant_input_model::Model::new(&device).forward();
    let mut output = jit::build_empty_output_descriptor(3);
    jit::run_packed(
        "constant_of_shape/constant_of_shape_with_constant_input.onnx",
        &[],
        &[output.as_mut_ptr()],
    );
    assert_eq!(
        jit::read_output::<i64>(&output, &expected.dims()),
        expected.to_data().as_slice::<i64>().unwrap()
    );
}
