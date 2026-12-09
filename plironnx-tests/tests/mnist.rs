// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from examples/onnx-inference/src/model/mnist.onnx (burn-onnx repo):
//! a CNN for MNIST, with convolutions, batch normalizations, linear layers and a log-softmax.

#[allow(dead_code)]
mod mnist_model {
    include!(concat!(env!("OUT_DIR"), "/model/mnist.rs"));
}

use burn::tensor::{Device, Int, Tensor, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;

/// The model's path relative to the upstream `onnx-tests/tests` directory.
const MNIST: &str = "../../../examples/onnx-inference/src/model/mnist.onnx";

/// Check that the class log-probabilities of an image match Burn.
#[test]
fn mnist() {
    let device: Device = Default::default();
    // An image with pixels in [0, 1].
    let image = Tensor::<1, Int>::arange(0..28 * 28, &device)
        .float()
        .div_scalar(7.0)
        .sin()
        .abs()
        .reshape([1, 1, 28, 28]);
    let expected = mnist_model::Model::default().forward(image.clone());
    let actual = jit::run_single_f32(MNIST, &image, [1, 10]);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}
