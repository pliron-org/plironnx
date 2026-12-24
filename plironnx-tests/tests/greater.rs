// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/greater/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod greater_model {
    include!(concat!(env!("OUT_DIR"), "/model/greater.rs"));
}

use burn::tensor::{Device, Tensor};

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Check that `lhs > rhs` for each pair of elements matches Burn, for less, equal and
/// greater elements.
#[test]
fn greater() {
    let device: Device = Default::default();
    let lhs = Tensor::<2>::from_floats(
        [
            [1.0, 4.0, 9.0, 25.0],
            [0.0, -1.0, 2.0, 3.0],
            [5.0, 5.0, 5.0, 5.0],
            [-2.0, -3.0, 7.0, 8.0],
        ],
        &device,
    );
    let rhs = Tensor::<2>::from_floats(
        [
            [1.0, 5.0, 8.0, -25.0],
            [0.0, 0.0, 0.0, 0.0],
            [5.0, 4.0, 6.0, 5.0],
            [-2.0, -4.0, 8.0, 7.0],
        ],
        &device,
    );
    let expected = greater_model::Model::new(&device).forward(lhs.clone(), rhs.clone());

    let input_data = [lhs.to_data(), rhs.to_data()];
    let input_descriptors = input_data
        .each_ref()
        .map(jit::build_input_descriptor::<f32>);
    let mut output = jit::build_empty_output_descriptor(2);
    jit::run_packed(
        "greater/greater.onnx",
        &input_descriptors
            .each_ref()
            .map(|descriptor| descriptor.as_ptr()),
        &[output.as_mut_ptr()],
    );

    assert_eq!(
        jit::read_output::<bool>(&output, &[4, 4]),
        expected.to_data().as_slice::<bool>().unwrap()
    );
}
