// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test from models/reshape/reshape_dynamic.onnx: reshapes to shapes with dynamic dimensions.
//!
//! See models/reshape/reshape_dynamic.py for the model.

#[allow(dead_code, clippy::unnecessary_cast)]
mod reshape_dynamic_model {
    include!(concat!(env!("OUT_DIR"), "/model/reshape_dynamic.rs"));
}

use burn::tensor::{Device, Int, Tensor};

mod common;
#[path = "common/jit.rs"]
mod jit;
mod utils;

#[test]
fn reshape_dynamic_ir() {
    utils::assert_ir_snapshots(
        common::local_models_dir().join("reshape/reshape_dynamic.onnx"),
        [
            "reshape_dynamic_onnx.expect.plir",
            "reshape_dynamic_tensor.expect.plir",
            "reshape_dynamic_llvm.expect.plir",
        ],
    );
}

/// Check that one compilation gives the same output shapes and elements as Burn
/// for several sizes of the two dynamic input dimensions.
#[test]
fn reshape_dynamic() {
    let device: Device = Default::default();
    let model = reshape_dynamic_model::Model::default();
    let compiled = jit::compile(common::local_models_dir().join("reshape/reshape_dynamic.onnx"));
    for (batch, seq) in [(1, 1), (2, 3), (3, 2)] {
        let len = (batch * seq * 24) as i64;
        let input = Tensor::<1, Int>::arange(0..len, &device)
            .float()
            .reshape([batch, seq, 4, 6]);
        let (y0, y1, y2, y3, y4, y5, y6) = model.forward(input.clone());
        let actual = compiled.run_f32_outputs(
            &input,
            &[
                &[batch, seq * 4, 6],
                &[batch * seq, 24],
                &[batch * seq * 4, 2, 3],
                &[batch, seq, 12, 2],
                &[batch, seq, 4, 6],
                &[seq, batch, 24],
                &[batch, 1, seq, 4, 6, 1],
            ],
        );
        let expected = [
            y0.to_data(),
            y1.to_data(),
            y2.to_data(),
            y3.to_data(),
            y4.to_data(),
            y5.to_data(),
            y6.to_data(),
        ]
        .map(|data| {
            data.try_into_vec::<f32>()
                .expect("Burn output must hold f32 elements")
        });
        assert_eq!(actual, expected, "batch = {batch}, seq = {seq}");
    }
}
