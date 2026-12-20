// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/unsqueeze/mod.rs (burn-onnx repo).

#[allow(dead_code, clippy::unnecessary_cast)]
mod unsqueeze_like_model {
    include!(concat!(env!("OUT_DIR"), "/model/unsqueeze_like.rs"));
}

use burn::tensor::Device;

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Check that
/// - a tensor gets a last dimension of size 1
/// - a scalar becomes a tensor of shape `[1]`.
#[test]
fn unsqueeze_like() {
    let device: Device = Default::default();
    let input = jit::varied([3, 4, 5], &device);
    let scalar = 1.5f64;
    let (expected, _) = unsqueeze_like_model::Model::new(&device).forward(input.clone(), scalar);

    let input_data = input.to_data();
    let input_descriptor = jit::build_input_descriptor::<f32>(&input_data);
    let mut tensor_output = jit::build_empty_output_descriptor(4);
    let mut scalar_output = jit::build_empty_output_descriptor(1);
    jit::run_packed(
        "unsqueeze/unsqueeze_like.onnx",
        &[input_descriptor.as_ptr(), (&raw const scalar).cast()],
        &[tensor_output.as_mut_ptr(), scalar_output.as_mut_ptr()],
    );

    let actual = jit::read_f32_output(&tensor_output, [3, 4, 5, 1]);
    actual.to_data().assert_eq(&expected.to_data(), true);
    assert_eq!(jit::read_output::<f64>(&scalar_output, &[1]), vec![scalar]);
}
