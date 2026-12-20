// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from onnx-tests' tests/slice/mod.rs (burn-onnx repo), and a test of
//! models/slice/slice_dynamic.onnx.

#[allow(dead_code)]
mod slice_model {
    include!(concat!(env!("OUT_DIR"), "/model/slice.rs"));
}

#[allow(dead_code)]
mod slice_shape_runtime_model {
    include!(concat!(env!("OUT_DIR"), "/model/slice_shape_runtime.rs"));
}

#[allow(dead_code, clippy::unnecessary_cast)]
mod slice_dynamic_model {
    include!(concat!(env!("OUT_DIR"), "/model/slice_dynamic.rs"));
}

use burn::tensor::{Device, Tensor};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn slice_dynamic_ir() {
    utils::assert_ir_snapshots(
        common::local_models_dir().join("slice/slice_dynamic.onnx"),
        [
            "slice_dynamic_onnx.expect.plir",
            "slice_dynamic_tensor.expect.plir",
            "slice_dynamic_llvm.expect.plir",
        ],
    );
}

/// Check that a slice with negative constant bounds matches Burn.
#[test]
fn slice() {
    let device: Device = Default::default();
    let input = jit::varied([5, 10], &device);
    let expected = slice_model::Model::default().forward(input.clone());
    let actual = jit::run_single_f32("slice/slice.onnx", &input, [3, 5]);
    actual.to_data().assert_eq(&expected.to_data(), true);
}

/// Check that a slice with the shape of another tensor as its ends matches Burn.
#[test]
fn slice_shape_runtime() {
    let device: Device = Default::default();
    let input = jit::varied([10, 8, 6], &device);
    let shape_input = jit::varied([3, 4], &device);
    let expected =
        slice_shape_runtime_model::Model::default().forward(input.clone(), shape_input.clone());

    let input_data = [input.to_data(), shape_input.to_data()];
    let input_descriptors = input_data
        .each_ref()
        .map(jit::build_input_descriptor::<f32>);
    let mut output = jit::build_empty_output_descriptor(3);
    jit::run_packed(
        "slice/slice_shape_runtime.onnx",
        &input_descriptors
            .each_ref()
            .map(|descriptor| descriptor.as_ptr()),
        &[output.as_mut_ptr()],
    );
    let actual = jit::read_f32_output(&output, [3, 4, 6]);
    actual.to_data().assert_eq(&expected.to_data(), true);
}

/// Check that one compilation gives the same output shapes and elements as Burn for several
/// sizes of the two dynamic input dimensions. The sizes include:
/// - a `seq` smaller than the constant end 3, and larger than it
/// - a `seq` larger than the dimension of size 8 that has `seq` as its end
/// - an odd and an even `seq` for the step 2
#[test]
fn slice_dynamic() {
    let device: Device = Default::default();
    let model = slice_dynamic_model::Model::default();
    let compiled = jit::compile(common::local_models_dir().join("slice/slice_dynamic.onnx"));
    for (batch, seq) in [(1, 1), (2, 6), (3, 11)] {
        let input: Tensor<3> = jit::varied([batch, seq, 4], &device);
        let (y0, y1, y2) = model.forward(input.clone());
        let actual = compiled.run_f32_outputs(
            &input,
            &[
                &[1, seq.min(8), 4],
                &[batch, seq.min(3), 4],
                &[batch, seq.div_ceil(2), 2],
            ],
        );
        let expected = [y0.to_data(), y1.to_data(), y2.to_data()].map(|data| {
            data.try_into_vec::<f32>()
                .expect("Burn output must hold f32 elements")
        });
        assert_eq!(actual, expected, "batch = {batch}, seq = {seq}");
    }
}
