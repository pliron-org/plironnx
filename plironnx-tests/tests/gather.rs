// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from onnx-tests' tests/gather/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod gather_1d_idx_model {
    include!(concat!(env!("OUT_DIR"), "/model/gather_1d_idx.rs"));
}

#[allow(dead_code)]
mod gather_2d_idx_model {
    include!(concat!(env!("OUT_DIR"), "/model/gather_2d_idx.rs"));
}

#[allow(dead_code)]
mod gather_negative_idx_model {
    include!(concat!(env!("OUT_DIR"), "/model/gather_negative_idx.rs"));
}

#[allow(dead_code)]
mod gather_scalar_model {
    include!(concat!(env!("OUT_DIR"), "/model/gather_scalar.rs"));
}

#[allow(dead_code)]
mod gather_scalar_out_model {
    include!(concat!(env!("OUT_DIR"), "/model/gather_scalar_out.rs"));
}

#[allow(dead_code)]
mod gather_static_shape_indices_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/gather_static_shape_indices.rs"
    ));
}

use burn::tensor::{DType, Device, Int, Tensor, TensorData};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn gather_2d_idx_ir() {
    utils::assert_ir_snapshots(
        "gather/gather_2d_idx.onnx",
        [
            "gather_2d_idx_onnx.expect.plir",
            "gather_2d_idx_tensor.expect.plir",
            "gather_2d_idx_llvm.expect.plir",
        ],
    );
}

/// Check that a gather from a `[2, 3]` tensor with an i64 tensor of indices matches Burn.
fn check_gather<const I: usize, const O: usize>(
    model_path: &str,
    forward: impl Fn(Tensor<2>, Tensor<I, Int>) -> Tensor<O>,
    indices: TensorData,
) {
    let device: Device = Default::default();
    let input = jit::varied([2, 3], &device);
    let expected = forward(
        input.clone(),
        Tensor::from_data(indices.clone(), (&device, DType::I64)),
    );

    let input_data = input.to_data();
    let mut output = jit::build_empty_output_descriptor(O);
    jit::run_packed(
        model_path,
        &[
            jit::build_input_descriptor::<f32>(&input_data).as_ptr(),
            jit::build_input_descriptor::<i64>(&indices).as_ptr(),
        ],
        &[output.as_mut_ptr()],
    );
    let actual = jit::read_f32_output(&output, expected.dims());
    actual.to_data().assert_eq(&expected.to_data(), true);
}

/// Check a 1-D tensor of indices into the last dimension.
#[test]
fn gather_1d_idx() {
    let model = gather_1d_idx_model::Model::default();
    check_gather(
        "gather/gather_1d_idx.onnx",
        |x, indices| model.forward(x, indices),
        TensorData::from([2i64, 0]),
    );
}

/// Check a 2-D tensor of indices into the first dimension.
#[test]
fn gather_2d_idx() {
    let model = gather_2d_idx_model::Model::default();
    check_gather(
        "gather/gather_2d_idx.onnx",
        |x, indices| model.forward(x, indices),
        TensorData::from([[0i64, 1], [1, 0]]),
    );
}

/// Check that a constant scalar index `-1` selects the last row, as in Burn.
#[test]
fn gather_negative_idx() {
    let device: Device = Default::default();
    let input = jit::varied([4, 3], &device);
    let expected = gather_negative_idx_model::Model::default().forward(input.clone());
    let actual = jit::run_single_f32("gather/gather_negative_idx.onnx", &input, [3]);
    actual.to_data().assert_eq(&expected.to_data(), true);
}

/// Check that a runtime scalar index removes the indexed dimension, as in Burn.
#[test]
fn gather_scalar() {
    let device: Device = Default::default();
    let input = jit::varied([2, 3], &device);
    let index = 1i64;
    let expected = gather_scalar_model::Model::default().forward(input.clone(), index);

    let input_data = input.to_data();
    let mut output = jit::build_empty_output_descriptor(1);
    jit::run_packed(
        "gather/gather_scalar.onnx",
        &[
            jit::build_input_descriptor::<f32>(&input_data).as_ptr(),
            (&raw const index).cast(),
        ],
        &[output.as_mut_ptr()],
    );
    let actual = jit::read_f32_output(&output, [3]);
    actual.to_data().assert_eq(&expected.to_data(), true);
}

/// Check that a runtime scalar index into a 1-D tensor gives one element, as in Burn.
#[test]
fn gather_scalar_out() {
    let device: Device = Default::default();
    let input = jit::varied([1], &device) + 1.5;
    let index = 0i64;
    let expected = gather_scalar_out_model::Model::default().forward(input.clone(), index);

    let input_data = input.to_data();
    let mut output = jit::build_empty_output_descriptor(1);
    jit::run_packed(
        "gather/gather_scalar_out.onnx",
        &[
            jit::build_input_descriptor::<f32>(&input_data).as_ptr(),
            (&raw const index).cast(),
        ],
        &[output.as_mut_ptr()],
    );
    assert_eq!(jit::read_output::<f32>(&output, &[1]), vec![expected]);
}

/// Check that constant indices of rank 0, 1 and 2 match Burn.
#[test]
fn gather_static_shape_indices() {
    let device: Device = Default::default();
    let input = jit::varied([3, 4, 5], &device);
    let (y0, y1, y2) = gather_static_shape_indices_model::Model::default().forward(input.clone());
    let actual = jit::run_f32_outputs(
        "gather/gather_static_shape_indices.onnx",
        &input,
        &[&[4, 5], &[1, 4, 5], &[1, 2, 4, 5]],
    );
    let expected = [y0.to_data(), y1.to_data(), y2.to_data()].map(|data| {
        data.try_into_vec::<f32>()
            .expect("Burn output must hold f32 elements")
    });
    assert_eq!(actual, expected);
}
