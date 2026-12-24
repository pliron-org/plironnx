// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Tests from onnx-tests' tests/attention/mod.rs (burn-onnx repo).

#[allow(dead_code)]
mod attention_4d_model {
    include!(concat!(env!("OUT_DIR"), "/model/attention_4d.rs"));
}

#[allow(dead_code)]
mod attention_attn_mask_float_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/attention_attn_mask_float.rs"
    ));
}

#[allow(dead_code)]
mod attention_attn_mask_bool_model {
    include!(concat!(
        env!("OUT_DIR"),
        "/model/attention_attn_mask_bool.rs"
    ));
}

use burn::tensor::{Bool, Device, Tensor, TensorData, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Query, key and value of each test, of shape `[1, 1, 2, 2]`.
fn qkv(device: &Device) -> [Tensor<4>; 3] {
    [0.0, 1.0, 2.0].map(|offset| jit::varied([1, 1, 2, 2], device) * 2.0 + offset)
}

/// Run an Attention model with `qkv` and the `mask` descriptor, if there is one.
fn run_attention(model: &str, qkv: &[Tensor<4>; 3], mask: Option<&[u8]>) -> Tensor<4> {
    let qkv_data = qkv.each_ref().map(Tensor::to_data);
    let descriptors = qkv_data.each_ref().map(jit::build_input_descriptor::<f32>);
    let inputs: Vec<*const u8> = descriptors
        .iter()
        .map(|descriptor| descriptor.as_ptr())
        .chain(mask.map(<[u8]>::as_ptr))
        .collect();
    let mut output = jit::build_empty_output_descriptor(4);
    jit::run_packed(model, &inputs, &[output.as_mut_ptr()]);
    jit::read_f32_output(&output, [1, 1, 2, 2])
}

/// Check that attention with the default scale and without a mask matches Burn.
#[test]
fn attention_4d() {
    let device: Device = Default::default();
    let [q, k, v] = qkv(&device);
    let expected = attention_4d_model::Model::new(&device).forward(q.clone(), k.clone(), v.clone());
    let actual = run_attention("attention/attention_4d.onnx", &[q, k, v], None);
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

/// Check that attention with a float mask added to the scores matches Burn.
#[test]
fn attention_attn_mask_float() {
    let device: Device = Default::default();
    let [q, k, v] = qkv(&device);
    let mask = Tensor::<2>::from_floats([[0.0, -1.5], [2.0, 0.0]], &device);
    let expected = attention_attn_mask_float_model::Model::new(&device).forward(
        q.clone(),
        k.clone(),
        v.clone(),
        mask.clone(),
    );
    let mask_data = mask.to_data();
    let mask_descriptor = jit::build_input_descriptor::<f32>(&mask_data);
    let actual = run_attention(
        "attention/attention_attn_mask_float.onnx",
        &[q, k, v],
        Some(&mask_descriptor),
    );
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

/// Check that attention with a boolean mask matches Burn.
#[test]
fn attention_attn_mask_bool() {
    let device: Device = Default::default();
    let [q, k, v] = qkv(&device);
    let mask =
        Tensor::<2, Bool>::from_bool(TensorData::from([[true, false], [true, true]]), &device);
    let expected = attention_attn_mask_bool_model::Model::new(&device).forward(
        q.clone(),
        k.clone(),
        v.clone(),
        mask.clone(),
    );
    let mask_data = mask.to_data();
    let mask_descriptor = jit::build_input_descriptor::<bool>(&mask_data);
    let actual = run_attention(
        "attention/attention_attn_mask_bool.onnx",
        &[q, k, v],
        Some(&mask_descriptor),
    );
    actual
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}
