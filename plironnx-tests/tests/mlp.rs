// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from
//! - models/mlp/mlp.onnx, producing logits
//! - models/mlp/mlp_softmax.onnx, with an additional Softmax classifier head
//! - the variants of both models with a dynamic batch dimension
//!
//! See models/mlp/mlp.py for the models.

#[allow(dead_code)]
mod mlp_model {
    include!(concat!(env!("OUT_DIR"), "/model/mlp.rs"));
}

#[allow(dead_code)]
mod mlp_softmax_model {
    include!(concat!(env!("OUT_DIR"), "/model/mlp_softmax.rs"));
}

#[allow(dead_code)]
mod mlp_dynamic_batch_model {
    include!(concat!(env!("OUT_DIR"), "/model/mlp_dynamic_batch.rs"));
}

#[allow(dead_code)]
mod mlp_softmax_dynamic_batch_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/mlp_softmax_dynamic_batch.rs"
    ));
}

use burn::tensor::{Device, Int, Tensor, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;

/// A batch of `batch` 28x28 images.
fn images(device: &Device, batch: usize) -> Tensor<4> {
    let len = (batch * 28 * 28) as i64;
    Tensor::<1, Int>::arange(0..len, device)
        .float()
        .mul_scalar(0.37)
        .sin()
        .reshape([batch, 1, 28, 28])
}

/// Check that the logits of a batch of three 28x28 images match Burn.
#[test]
fn mlp() {
    let device: Device = Default::default();
    let input = images(&device, 3);
    let expected = mlp_model::Model::default().forward(input.clone());
    let actual = jit::run_single_f32(
        common::local_models_dir().join("mlp/mlp.onnx"),
        &input,
        [3, 10],
    );
    actual
        .to_data()
        .assert_approx_eq(&expected.to_data(), Tolerance::<f32>::default());
}

/// Check that the class probabilities of a batch of three 28x28 images match Burn.
#[test]
fn mlp_softmax() {
    let device: Device = Default::default();
    let input = images(&device, 3);
    let expected = mlp_softmax_model::Model::default().forward(input.clone());
    let actual = jit::run_single_f32(
        common::local_models_dir().join("mlp/mlp_softmax.onnx"),
        &input,
        [3, 10],
    );
    actual
        .to_data()
        .assert_approx_eq(&expected.to_data(), Tolerance::<f32>::default());
}

/// Batch sizes for the models with a dynamic batch dimension.
const BATCH_SIZES: [usize; 3] = [1, 3, 7];

/// Check that one compilation of the logits model with a dynamic batch dimension
/// matches Burn for several batch sizes.
#[test]
fn mlp_dynamic_batch() {
    let device: Device = Default::default();
    let model = mlp_dynamic_batch_model::Model::default();
    let compiled = jit::compile(common::local_models_dir().join("mlp/mlp_dynamic_batch.onnx"));
    for batch in BATCH_SIZES {
        let input = images(&device, batch);
        let expected = model.forward(input.clone());
        let actual = compiled.run_single_f32(&input, [batch, 10]);
        actual
            .to_data()
            .assert_approx_eq(&expected.to_data(), Tolerance::<f32>::default());
    }
}

/// Check that one compilation of the class probabilities model with a dynamic
/// batch dimension matches Burn for several batch sizes.
#[test]
fn mlp_softmax_dynamic_batch() {
    let device: Device = Default::default();
    let model = mlp_softmax_dynamic_batch_model::Model::default();
    let compiled =
        jit::compile(common::local_models_dir().join("mlp/mlp_softmax_dynamic_batch.onnx"));
    for batch in BATCH_SIZES {
        let input = images(&device, batch);
        let expected = model.forward(input.clone());
        let actual = compiled.run_single_f32(&input, [batch, 10]);
        actual
            .to_data()
            .assert_approx_eq(&expected.to_data(), Tolerance::<f32>::default());
    }
}
