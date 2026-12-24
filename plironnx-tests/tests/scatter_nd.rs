// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from onnx-tests' tests/scatter_nd/mod.rs (burn-onnx repo).

#[allow(dead_code, clippy::identity_op)]
mod scatter_nd_model {
    include!(concat!(env!("OUT_DIR"), "/model/scatter_nd.rs"));
}

#[allow(dead_code, clippy::identity_op)]
mod scatter_nd_2d_model {
    include!(concat!(env!("OUT_DIR"), "/model/scatter_nd_2d.rs"));
}

#[allow(dead_code, clippy::identity_op)]
mod scatter_nd_neg_idx_model {
    include!(concat!(env!("OUT_DIR"), "/model/scatter_nd_neg_idx.rs"));
}

use burn::tensor::{Device, Tensor};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn scatter_nd_ir() {
    utils::assert_ir_snapshots(
        "scatter_nd/scatter_nd.onnx",
        [
            "scatter_nd_onnx.expect.plir",
            "scatter_nd_tensor.expect.plir",
            "scatter_nd_llvm.expect.plir",
        ],
    );
}

/// Run a ScatterND model with the f32 tensors `data` and `updates`.
fn run_scatter_nd<const D: usize, const U: usize>(
    model: &str,
    data: &Tensor<D>,
    updates: &Tensor<U>,
) -> Vec<f32> {
    let input_data = [data.to_data(), updates.to_data()];
    let descriptors = input_data
        .each_ref()
        .map(jit::build_input_descriptor::<f32>);
    let mut output = jit::build_empty_output_descriptor(D);
    jit::run_packed(
        model,
        &descriptors.each_ref().map(|descriptor| descriptor.as_ptr()),
        &[output.as_mut_ptr()],
    );
    jit::read_output::<f32>(&output, &data.dims())
}

/// Check that the update of single elements matches Burn.
#[test]
fn scatter_nd() {
    let device: Device = Default::default();
    let data = jit::varied([8], &device);
    let updates = Tensor::<1>::from_floats([9., 10., 11., 12.], &device);
    let expected = scatter_nd_model::Model::default().forward(data.clone(), updates.clone());
    let actual = run_scatter_nd("scatter_nd/scatter_nd.onnx", &data, &updates);
    assert_eq!(actual, expected.to_data().as_slice::<f32>().unwrap());
}

/// Check that the update of rows matches Burn.
#[test]
fn scatter_nd_2d() {
    let device: Device = Default::default();
    let data = jit::varied([4, 4], &device);
    let updates = jit::varied([2, 4], &device) + 5.0;
    let expected = scatter_nd_2d_model::Model::default().forward(data.clone(), updates.clone());
    let actual = run_scatter_nd("scatter_nd/scatter_nd_2d.onnx", &data, &updates);
    assert_eq!(actual, expected.to_data().as_slice::<f32>().unwrap());
}

/// Check that the update of elements at negative indices matches Burn.
#[test]
fn scatter_nd_neg_idx() {
    let device: Device = Default::default();
    let data = jit::varied([8], &device);
    let updates = Tensor::<1>::from_floats([99., 88., 77.], &device);
    let expected =
        scatter_nd_neg_idx_model::Model::default().forward(data.clone(), updates.clone());
    let actual = run_scatter_nd("scatter_nd/scatter_nd_neg_idx.onnx", &data, &updates);
    assert_eq!(actual, expected.to_data().as_slice::<f32>().unwrap());
}
