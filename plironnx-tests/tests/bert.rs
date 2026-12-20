// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test BERT-style transformer encoders:
//! - models/bert/bert_tiny.onnx, with one small layer and random weights.
//!   The model is in models/bert/bert_tiny.py.
//! - all-MiniLM-L6-v2, a sentence embedding model with 6 layers.
//!
//! The all-MiniLM-L6-v2 model is not in this repository. To test it:
//!
//! ```sh
//! curl -L -o /tmp/minilm.onnx \
//!     https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx
//! MINILM_ONNX=/tmp/minilm.onnx cargo test --test bert
//! ```

#[allow(dead_code, clippy::unnecessary_cast)]
mod bert_tiny_model {
    include!(concat!(env!("OUT_DIR"), "/model/bert_tiny.rs"));
}

#[cfg(has_minilm)]
#[allow(dead_code, clippy::unnecessary_cast)]
mod minilm_model {
    include!(concat!(env!("OUT_DIR"), "/model/minilm.rs"));
}

use std::path::Path;

use burn::tensor::{DType, Device, Int, Tensor, TensorData, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Check that the hidden states of an encoder match Burn, with one compilation for all the
/// `[batch, seq]` shapes in `shapes`.
///
/// The last tokens of every row (except the first) are masked out.
fn check_encoder(
    model_path: &Path,
    forward: impl Fn(
        /* token IDs, each less than `vocab_size` */
        Tensor<2, Int>,
        /* attention mask */
        Tensor<2, Int>,
        /* token type IDs */
        Tensor<2, Int>,
    ) -> Tensor<3>,
    vocab_size: usize,
    shapes: &[[usize; 2]],
) {
    let device: Device = Default::default();
    let compiled = jit::compile(model_path);
    for &[batch, seq] in shapes {
        let input = |element: &dyn Fn(usize, usize) -> usize| {
            let elements: Vec<i64> = (0..batch)
                .flat_map(|row| (0..seq).map(move |col| element(row, col) as i64))
                .collect();
            TensorData::new(elements, [batch, seq])
        };
        let inputs = [
            input(&|row, col| (row * seq + col) * 7919 % vocab_size),
            input(&|row, col| usize::from(col == 0 || col + row < seq)),
            input(&|_, col| usize::from(2 * col >= seq)),
        ];
        let [ids, mask, types] = inputs
            .clone()
            .map(|data| Tensor::from_data(data, (&device, DType::I64)));
        let expected = forward(ids, mask, types);

        let descriptors = inputs.each_ref().map(jit::build_input_descriptor::<i64>);
        let mut output = jit::build_empty_output_descriptor(3);
        compiled.call(
            &descriptors.each_ref().map(|descriptor| descriptor.as_ptr()),
            &[output.as_mut_ptr()],
        );
        let actual = jit::read_f32_output(&output, expected.dims());
        actual
            .to_data()
            .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
    }
}

/// Check a small encoder with one layer.
#[test]
fn bert_tiny() {
    let model = bert_tiny_model::Model::default();
    check_encoder(
        &common::local_models_dir().join("bert/bert_tiny.onnx"),
        |ids, mask, types| model.forward(ids, mask, types),
        16,
        &[[1, 1], [2, 5], [3, 8]],
    );
}

/// Check all-MiniLM-L6-v2.
#[test]
#[cfg_attr(
    not(has_minilm),
    ignore = "set MINILM_ONNX to the path of the model to build this test"
)]
fn minilm() {
    #[cfg(has_minilm)]
    {
        let check = || {
            let model = minilm_model::Model::default();
            check_encoder(
                Path::new(concat!(env!("OUT_DIR"), "/minilm.onnx")),
                |ids, mask, types| model.forward(ids, mask, types),
                30522,
                &[[1, 7], [3, 16]],
            );
        };
        // LLVM's scalar evolution analysis recurses deeply for a function of this size, and
        // overflows the default stack of a test thread (2 MiB).
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(check)
            .expect("failed to start the test thread")
            .join()
            .expect("the MiniLM test failed");
    }
}
