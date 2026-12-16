// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from examples/image-classification-web/src/model/squeezenet1_opset16.onnx (burn-onnx repo):
//! SqueezeNet 1.0, a CNN that classifies images into the 1000 ImageNet classes.

#[allow(dead_code)]
mod squeezenet_model {
    include!(concat!(env!("OUT_DIR"), "/model/squeezenet1_opset16.rs"));
}

use burn::tensor::{Device, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;

/// The model's path relative to the upstream `onnx-tests/tests` directory.
const SQUEEZENET: &str =
    "../../../examples/image-classification-web/src/model/squeezenet1_opset16.onnx";

/// Check that the class scores of an image match Burn.
#[test]
fn squeezenet() {
    let device: Device = Default::default();
    let image = jit::varied([1, 3, 224, 224], &device);
    let expected = squeezenet_model::Model::default().forward(image.clone());
    let output_shape: [usize; 2] = expected.dims();
    let actual = jit::run_single_f32(SQUEEZENET, &image, output_shape);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}
