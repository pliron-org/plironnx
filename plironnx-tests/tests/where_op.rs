// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from onnx-tests' tests/where_op/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod where_op_model {
    include!(concat!(env!("OUT_DIR"), "/model/where_op.rs"));
}

#[allow(dead_code)]
mod where_op_broadcast_model {
    include!(concat!(env!("OUT_DIR"), "/model/where_op_broadcast.rs"));
}

#[allow(dead_code)]
mod where_op_scalar_x_model {
    include!(concat!(env!("OUT_DIR"), "/model/where_op_scalar_x.rs"));
}

use burn::tensor::{Bool, Device, Tensor, TensorData};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn where_op_ir() {
    utils::assert_ir_snapshots(
        "where_op/where_op.onnx",
        [
            "where_op_onnx.expect.plir",
            "where_op_tensor.expect.plir",
            "where_op_llvm.expect.plir",
        ],
    );
}

/// Condition of each test.
fn mask(device: &Device) -> Tensor<2, Bool> {
    Tensor::from_bool(TensorData::from([[true, false], [false, true]]), device)
}

/// Run a Where model with a `[2, 2]` condition and the operand descriptors `operands`.
fn run_where(model: &str, operands: [*const u8; 2]) -> Vec<f32> {
    let mask_data = mask(&Default::default()).to_data();
    let mask_descriptor = jit::build_input_descriptor::<bool>(&mask_data);
    let mut output = jit::build_empty_output_descriptor(2);
    jit::run_packed(
        model,
        &[mask_descriptor.as_ptr(), operands[0], operands[1]],
        &[output.as_mut_ptr()],
    );
    jit::read_output::<f32>(&output, &[2, 2])
}

/// Check that the selection of the elements of two tensors of the result shape matches Burn.
#[test]
fn where_op() {
    let device: Device = Default::default();
    let x = jit::varied([2, 2], &device);
    let y = jit::varied([2, 2], &device) + 5.0;
    let expected = where_op_model::Model::new(&device).forward(mask(&device), x.clone(), y.clone());

    let operand_data = [x.to_data(), y.to_data()];
    let descriptors = operand_data
        .each_ref()
        .map(jit::build_input_descriptor::<f32>);
    let actual = run_where(
        "where_op/where_op.onnx",
        descriptors.each_ref().map(|d| d.as_ptr()),
    );
    assert_eq!(actual, expected.to_data().as_slice::<f32>().unwrap());
}

/// Check that the selection of the elements of two broadcast rows matches Burn.
#[test]
fn where_op_broadcast() {
    let device: Device = Default::default();
    let x = jit::varied([2], &device);
    let y = jit::varied([2], &device) + 5.0;
    let expected =
        where_op_broadcast_model::Model::new(&device).forward(mask(&device), x.clone(), y.clone());

    let operand_data = [x.to_data(), y.to_data()];
    let descriptors = operand_data
        .each_ref()
        .map(jit::build_input_descriptor::<f32>);
    let actual = run_where(
        "where_op/where_op_broadcast.onnx",
        descriptors.each_ref().map(|d| d.as_ptr()),
    );
    assert_eq!(actual, expected.to_data().as_slice::<f32>().unwrap());
}

/// Check that the selection of a scalar and the elements of a tensor matches Burn.
#[test]
fn where_op_scalar_x() {
    let device: Device = Default::default();
    let x = 1.5f32;
    let y = jit::varied([2, 2], &device);
    let expected =
        where_op_scalar_x_model::Model::new(&device).forward(mask(&device), x, y.clone());

    let y_data = y.to_data();
    let y_descriptor = jit::build_input_descriptor::<f32>(&y_data);
    let actual = run_where(
        "where_op/where_op_scalar_x.onnx",
        [(&raw const x).cast(), y_descriptor.as_ptr()],
    );
    assert_eq!(actual, expected.to_data().as_slice::<f32>().unwrap());
}
