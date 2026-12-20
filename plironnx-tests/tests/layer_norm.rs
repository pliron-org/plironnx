// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from models/layer_norm/layer_norm_primitives.onnx:
//! a layer normalization built from primitive operators,
//! and means over dynamic dimensions.
//!
//! The model: models/layer_norm/layer_norm_primitives.py.

#[allow(dead_code)]
mod layer_norm_primitives_model {
    include!(concat!(env!("OUT_DIR"), "/model/layer_norm_primitives.rs"));
}

use burn::tensor::{Device, Tensor, TensorData, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn layer_norm_primitives_ir() {
    utils::assert_ir_snapshots(
        common::local_models_dir().join("layer_norm/layer_norm_primitives.onnx"),
        [
            "layer_norm_primitives_onnx.expect.plir",
            "layer_norm_primitives_tensor.expect.plir",
            "layer_norm_primitives_llvm.expect.plir",
        ],
    );
}

/// Check that one compilation matches Burn for several sizes of the two dynamic dimensions:
/// - layer normalization, with `ReduceMean` over a static dimension
/// - `ReduceMean` over a dynamic dimension, and over all dimensions
#[test]
fn layer_norm_primitives() {
    let device: Device = Default::default();
    let model = layer_norm_primitives_model::Model::default();
    let compiled =
        jit::compile(common::local_models_dir().join("layer_norm/layer_norm_primitives.onnx"));
    for (batch, seq) in [(1, 1), (2, 5), (3, 4)] {
        let input: Tensor<3> = jit::varied([batch, seq, 8], &device);
        let (y0, y1, y2) = model.forward(input.clone());
        let actual = compiled.run_f32_outputs(&input, &[&[batch, seq, 8], &[batch, 8], &[1, 1, 1]]);
        let expected = [y0.to_data(), y1.to_data(), y2.to_data()];
        for (actual, expected) in actual.into_iter().zip(expected) {
            TensorData::new(actual, expected.shape().clone())
                .assert_approx_eq::<f32>(&expected, Tolerance::default());
        }
    }
}
