// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from onnx-tests' tests/sqrt/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod sqrt_model {
    include!(concat!(env!("OUT_DIR"), "/model/sqrt.rs"));
}

use burn::tensor::{Device, Tensor};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn sqrt_ir() {
    utils::assert_ir_snapshots(
        "sqrt/sqrt.onnx",
        [
            "sqrt_onnx.expect.plir",
            "sqrt_tensor.expect.plir",
            "sqrt_llvm.expect.plir",
        ],
    );
}

/// Check that the square roots of a tensor and of an f64 scalar match Burn.
#[test]
fn sqrt() {
    let device: Device = Default::default();
    let input_tensor = Tensor::<4>::from_floats([[[[1.0, 4.0, 9.0, 25.0]]]], &device);
    let input_scalar = 36f64;
    let expected = sqrt_model::Model::default().forward(input_tensor.clone(), input_scalar);

    let input_data = input_tensor.to_data();
    let input_descriptor = jit::build_input_descriptor::<f32>(&input_data);
    let mut output_descriptor = jit::build_empty_output_descriptor(4);
    let mut output_scalar = f64::NAN;
    jit::run_packed(
        "sqrt/sqrt.onnx",
        &[
            input_descriptor.as_ptr(),
            (&raw const input_scalar).cast::<u8>(),
        ],
        &[
            output_descriptor.as_mut_ptr(),
            (&raw mut output_scalar).cast::<u8>(),
        ],
    );
    assert_eq!(
        jit::read_output::<f32>(&output_descriptor, &[1, 1, 1, 4]),
        expected.0.to_data().as_slice::<f32>().unwrap()
    );
    assert_eq!(output_scalar, expected.1);
}
