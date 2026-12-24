// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Test Llama-style decoders with a key-value cache:
//! - models/llama/llama_tiny.onnx, with one small layer and random weights.
//!   The model is in models/llama/llama_tiny.py.
//! - SmolLM-135M, a language model with 30 layers.
//!
//! The SmolLM-135M model is not in this repository. To test it:
//!
//! ```sh
//! curl -L -o /tmp/smollm.onnx \
//!     https://huggingface.co/HuggingFaceTB/SmolLM-135M/resolve/main/onnx/model.onnx
//! SMOLLM_ONNX=/tmp/smollm.onnx cargo test --release --test llama
//! ```

#[allow(dead_code, clippy::unnecessary_cast, clippy::identity_op)]
mod llama_tiny_model {
    include!(concat!(env!("OUT_DIR"), "/model/llama_tiny.rs"));
}

#[cfg(has_smollm)]
#[allow(dead_code, clippy::unnecessary_cast, clippy::identity_op)]
mod smollm_model {
    include!(concat!(env!("OUT_DIR"), "/model/smollm.rs"));
}

use std::path::Path;

use burn::tensor::{DType, Device, Int, Tensor, TensorData, Tolerance};

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Sizes of a decoder.
struct DecoderSizes {
    vocab: usize,
    layers: usize,
    kv_heads: usize,
    head: usize,
}

/// Logits and the key and value of each layer, in the order of the model outputs.
type DecoderOutputs = (Tensor<3>, Vec<Tensor<4>>);

/// Check that the logits and the key-value cache of a decoder match Burn within `tolerance`,
/// with one compilation for all the `[batch, seq, past]` shapes in `shapes`.
///
/// For each row `r` of a batch, the first `min(r, past)` cached tokens are padding.
fn check_decoder(
    model_path: &Path,
    sizes: DecoderSizes,
    forward: impl Fn(
        /* token IDs, each less than `sizes.vocab` */
        Tensor<2, Int>,
        /* attention mask */
        Tensor<2, Int>,
        /* position IDs */
        Tensor<2, Int>,
        /* key and value cache of each layer */
        Vec<Tensor<4>>,
    ) -> DecoderOutputs,
    shapes: &[[usize; 3]],
    tolerance: Tolerance<f32>,
) {
    let device: Device = Default::default();
    let compiled = jit::compile(model_path);
    for &[batch, seq, past] in shapes {
        let total = past + seq;
        let input = |cols: usize, element: &dyn Fn(usize, usize) -> usize| {
            let elements: Vec<i64> = (0..batch)
                .flat_map(|row| (0..cols).map(move |col| element(row, col) as i64))
                .collect();
            TensorData::new(elements, [batch, cols])
        };
        let inputs = [
            input(seq, &|row, col| (row * seq + col) * 7919 % sizes.vocab),
            input(total, &|row, col| usize::from(col >= row.min(past))),
            input(seq, &|_, col| past + col),
        ];
        // Varied elements, as in `jit::varied`, which cannot build a tensor without elements.
        let cache_shape = [batch, sizes.kv_heads, past, sizes.head];
        let cache: Vec<Tensor<4>> = (0..2 * sizes.layers)
            .map(|i| {
                let scale = 1.0 + i as f32 / 10.0;
                let elements: Vec<f32> = (0..cache_shape.iter().product())
                    .map(|position| (position as f32).sin() * scale)
                    .collect();
                Tensor::from_data(TensorData::new(elements, cache_shape), &device)
            })
            .collect();
        let [ids, mask, positions] = inputs
            .clone()
            .map(|data| Tensor::from_data(data, (&device, DType::I64)));
        let (expected_logits, expected_cache) = forward(ids, mask, positions, cache.clone());

        let cache_data: Vec<TensorData> = cache.iter().map(Tensor::to_data).collect();
        let descriptors: Vec<Vec<u8>> = inputs
            .iter()
            .map(jit::build_input_descriptor::<i64>)
            .chain(cache_data.iter().map(jit::build_input_descriptor::<f32>))
            .collect();
        let mut outputs: Vec<Vec<u8>> = std::iter::once(3)
            .chain(std::iter::repeat_n(4, 2 * sizes.layers))
            .map(jit::build_empty_output_descriptor)
            .collect();
        compiled.call(
            &descriptors.iter().map(|d| d.as_ptr()).collect::<Vec<_>>(),
            &outputs
                .iter_mut()
                .map(|o| o.as_mut_ptr())
                .collect::<Vec<_>>(),
        );

        let actual_logits = jit::read_f32_output(&outputs[0], expected_logits.dims());
        actual_logits
            .to_data()
            .assert_approx_eq::<f32>(&expected_logits.to_data(), tolerance);
        for (output, expected) in outputs[1..].iter().zip(&expected_cache) {
            let actual = jit::read_f32_output(output, expected.dims());
            actual
                .to_data()
                .assert_approx_eq::<f32>(&expected.to_data(), tolerance);
        }
    }
}

/// Check a small decoder with one layer:
/// - with an empty cache
/// - with a cache and padding
/// - for one new token.
#[test]
fn llama_tiny() {
    let model = llama_tiny_model::Model::default();
    check_decoder(
        &common::local_models_dir().join("llama/llama_tiny.onnx"),
        DecoderSizes {
            vocab: 16,
            layers: 1,
            kv_heads: 1,
            head: 4,
        },
        |ids, mask, positions, cache| {
            let [key, value] = <[Tensor<4>; 2]>::try_from(cache).expect("one layer");
            let (logits, key, value) = model.forward(ids, mask, positions, key, value);
            (logits, vec![key, value])
        },
        &[[1, 3, 0], [2, 4, 3], [3, 1, 5]],
        Tolerance::default(),
    );
}

/// Call the SmolLM-135M `model` with the key and value cache tensors `cache[i]` for each `i`
/// of the first list, and return the logits and the output cache tensors with the tuple
/// indices of the second list.
#[cfg(has_smollm)]
macro_rules! smollm_forward {
    ($model:expr, $ids:expr, $mask:expr, $positions:expr, $cache:expr;
        [$($input:tt)*]; [$($output:tt)*]) => {{
        let cache = $cache;
        let outputs = $model.forward($ids, $mask, $positions, $(cache[$input].clone()),*);
        (outputs.0, vec![$(outputs.$output),*])
    }};
}

/// Check SmolLM-135M:
/// - with an empty cache
/// - with a cache and padding, for one new token.
///
/// Rounding differences add up over the 30 layers: the logits, of magnitude up to about 30,
/// differ from Burn's by up to about 2e-4. So near-zero logits need an absolute tolerance
/// larger than the default.
#[test]
#[cfg_attr(
    not(has_smollm),
    ignore = "set SMOLLM_ONNX to the path of the model to build this test"
)]
fn smollm() {
    #[cfg(has_smollm)]
    {
        let check = || {
            let model = smollm_model::Model::default();
            check_decoder(
                Path::new(concat!(env!("OUT_DIR"), "/smollm.onnx")),
                DecoderSizes {
                    vocab: 49152,
                    layers: 30,
                    kv_heads: 3,
                    head: 64,
                },
                |ids, mask, positions, cache| {
                    smollm_forward!(model, ids, mask, positions, cache;
                        [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27
                         28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51
                         52 53 54 55 56 57 58 59];
                        [1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27
                         28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51
                         52 53 54 55 56 57 58 59 60])
                },
                &[[1, 5, 0], [2, 1, 4]],
                Tolerance::default().set_absolute(1e-3),
            );
        };
        // As for MiniLM in tests/bert.rs, LLVM needs a larger stack than the default stack
        // of a test thread for a function of this size.
        std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn(check)
            .expect("failed to start the test thread")
            .join()
            .expect("the SmolLM-135M test failed");
    }
}
