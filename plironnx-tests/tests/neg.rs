// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/neg/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod neg_model {
    include!(concat!(env!("OUT_DIR"), "/model/neg.rs"));
}

use burn::tensor::Device;

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Check that the negation of a tensor and of a scalar matches Burn.
#[test]
fn neg() {
    let device: Device = Default::default();
    let input = jit::varied([1, 1, 1, 4], &device) * 3.0;
    let scalar = 99f64;
    let (expected, expected_scalar) = neg_model::Model::new(&device).forward(input.clone(), scalar);

    let input_data = input.to_data();
    let input_descriptor = jit::build_input_descriptor::<f32>(&input_data);
    let mut output = jit::build_empty_output_descriptor(4);
    let mut scalar_output = 0f64;
    jit::run_packed(
        "neg/neg.onnx",
        &[input_descriptor.as_ptr(), (&raw const scalar).cast()],
        &[output.as_mut_ptr(), (&raw mut scalar_output).cast()],
    );

    let actual = jit::read_f32_output(&output, [1, 1, 1, 4]);
    actual.to_data().assert_eq(&expected.to_data(), true);
    assert_eq!(scalar_output, expected_scalar);
}
