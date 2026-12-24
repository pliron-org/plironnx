// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/equal/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod equal_model {
    include!(concat!(env!("OUT_DIR"), "/model/equal.rs"));
}

use burn::tensor::{Device, Tensor};

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Check that the equality of two tensors and of two scalars matches Burn.
#[test]
fn equal() {
    let device: Device = Default::default();
    let input = Tensor::<4>::from_floats([[[[1., 2., 1., -1.]]]], &device);
    for scalar in [2f64, 1f64] {
        let (expected, expected_scalar) =
            equal_model::Model::default().forward(input.clone(), scalar);

        let input_data = input.to_data();
        let input_descriptor = jit::build_input_descriptor::<f32>(&input_data);
        let mut output = jit::build_empty_output_descriptor(4);
        let mut scalar_output = 2u8;
        jit::run_packed(
            "equal/equal.onnx",
            &[input_descriptor.as_ptr(), (&raw const scalar).cast()],
            &[output.as_mut_ptr(), (&raw mut scalar_output).cast()],
        );

        assert_eq!(
            jit::read_output::<bool>(&output, &[1, 1, 1, 4]),
            expected.to_data().as_slice::<bool>().unwrap(),
            "tensors, with the scalar {scalar}"
        );
        assert_eq!(scalar_output == 1, expected_scalar, "the scalar {scalar}");
    }
}
