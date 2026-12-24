// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! `onnx` dialect IR tests.

use burn::tensor::{Device, Int, Tensor, TensorData};

mod common;
#[path = "common/jit.rs"]
mod jit;

/// Check that the product of two vectors gives a rank-0 tensor with their dot product.
#[test]
fn matmul_vector_vector() {
    let ir = r#"
builtin.module @onnx_module
{
  ^block1():
    builtin.func @model: builtin.function <(tensor.ranked <4 : builtin.fp32 >, tensor.ranked <4 : builtin.fp32 >) -> (tensor.ranked < : builtin.fp32 >)>
    {
      ^entry(a: tensor.ranked <4 : builtin.fp32 >, b: tensor.ranked <4 : builtin.fp32 >):
        dot = onnx.matmul a, b : tensor.ranked < : builtin.fp32 >;
        onnx.return dot
    }
}
"#;
    let device: Device = Default::default();
    let a = Tensor::<1, Int>::arange(0..4, &device).float();
    let b = Tensor::<1, Int>::arange(1..5, &device).float();
    let expected: f32 = (a.clone() * b.clone()).sum().into_scalar();

    let input_data = [a.to_data(), b.to_data()];
    let input_descriptors = input_data
        .each_ref()
        .map(jit::build_input_descriptor::<f32>);
    let mut output = jit::build_empty_output_descriptor(0);
    jit::run_packed_ir(
        ir,
        &input_descriptors
            .each_ref()
            .map(|descriptor| descriptor.as_ptr()),
        &[output.as_mut_ptr()],
    );

    assert_eq!(jit::read_output::<f32>(&output, &[]), vec![expected]);
}

/// Check that integer division of tensors and of scalars truncates toward zero.
#[test]
fn div_integer() {
    let ir = r#"
builtin.module @onnx_module
{
  ^block1():
    builtin.func @model: builtin.function <(tensor.ranked <6 : builtin.integer i32>, tensor.ranked <6 : builtin.integer i32>, builtin.integer i32, builtin.integer i32) -> (tensor.ranked <6 : builtin.integer i32>, builtin.integer i32)>
    {
      ^entry(a: tensor.ranked <6 : builtin.integer i32>, b: tensor.ranked <6 : builtin.integer i32>, s: builtin.integer i32, t: builtin.integer i32):
        q = onnx.div a, b : tensor.ranked <6 : builtin.integer i32>;
        r = onnx.div s, t : builtin.integer i32;
        onnx.return q, r
    }
}
"#;
    let a = [7, -7, 7, -7, 0, 9];
    let b = [2, 2, -2, -2, 3, 3];
    let (s, t) = (-9i32, 4i32);

    let a_data = TensorData::new(a.to_vec(), [6]);
    let b_data = TensorData::new(b.to_vec(), [6]);
    let a_descriptor = jit::build_input_descriptor::<i32>(&a_data);
    let b_descriptor = jit::build_input_descriptor::<i32>(&b_data);
    let mut q = jit::build_empty_output_descriptor(1);
    let mut r = 0i32;
    jit::run_packed_ir(
        ir,
        &[
            a_descriptor.as_ptr(),
            b_descriptor.as_ptr(),
            (&raw const s).cast(),
            (&raw const t).cast(),
        ],
        &[q.as_mut_ptr(), (&raw mut r).cast()],
    );

    // Rust integer division also truncates toward zero.
    let expected: Vec<i32> = a.iter().zip(&b).map(|(a, b)| a / b).collect();
    assert_eq!(jit::read_output::<i32>(&q, &[6]), expected);
    assert_eq!(r, s / t);
}

/// Check that Relu of tensors and of scalars gives `max(x, 0)` for each element:
/// - NaN must give NaN
/// - `-0.0` and `-inf` must give `+0.0`
/// - signed integers must be compared as signed values
#[test]
fn relu_special_values() {
    let ir = r#"
builtin.module @onnx_module
{
  ^block1():
    builtin.func @model: builtin.function <(tensor.ranked <8 : builtin.fp32 >, tensor.ranked <4 : builtin.integer i32>, builtin.fp32, builtin.integer i32) -> (tensor.ranked <8 : builtin.fp32 >, tensor.ranked <4 : builtin.integer i32>, builtin.fp32, builtin.integer i32)>
    {
      ^entry(f: tensor.ranked <8 : builtin.fp32 >, i: tensor.ranked <4 : builtin.integer i32>, s: builtin.fp32, t: builtin.integer i32):
        rf = onnx.relu f : tensor.ranked <8 : builtin.fp32 >;
        ri = onnx.relu i : tensor.ranked <4 : builtin.integer i32>;
        rs = onnx.relu s : builtin.fp32;
        rt = onnx.relu t : builtin.integer i32;
        onnx.return rf, ri, rs, rt
    }
}
"#;
    let f = [
        f32::NAN,
        -0.0,
        0.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -1.5,
        2.5,
        -f32::NAN,
    ];
    let i = [-5, 0, 7, i32::MIN];
    let (s, t) = (-3.5f32, 9i32);

    let f_data = TensorData::new(f.to_vec(), [8]);
    let i_data = TensorData::new(i.to_vec(), [4]);
    let f_descriptor = jit::build_input_descriptor::<f32>(&f_data);
    let i_descriptor = jit::build_input_descriptor::<i32>(&i_data);
    let mut rf = jit::build_empty_output_descriptor(1);
    let mut ri = jit::build_empty_output_descriptor(1);
    let (mut rs, mut rt) = (f32::NAN, 0i32);
    jit::run_packed_ir(
        ir,
        &[
            f_descriptor.as_ptr(),
            i_descriptor.as_ptr(),
            (&raw const s).cast(),
            (&raw const t).cast(),
        ],
        &[
            rf.as_mut_ptr(),
            ri.as_mut_ptr(),
            (&raw mut rs).cast(),
            (&raw mut rt).cast(),
        ],
    );

    let actual = jit::read_output::<f32>(&rf, &[8]);
    let expected = [f32::NAN, 0.0, 0.0, 0.0, f32::INFINITY, 0.0, 2.5, f32::NAN];
    for (idx, (a, e)) in actual.iter().zip(&expected).enumerate() {
        // NaN must match NaN, and every other element must match bit for bit.
        assert!(
            (a.is_nan() && e.is_nan()) || a.to_bits() == e.to_bits(),
            "element {idx}: got {a:?}, expected {e:?}"
        );
    }
    assert_eq!(jit::read_output::<i32>(&ri, &[4]), [0, 0, 7, 0]);
    assert_eq!(rs.to_bits(), 0.0f32.to_bits());
    assert_eq!(rt, 9);
}

/// Check Exp, Log, Sqrt and the reductions of tensors and of scalars:
/// - Exp must give 0 for `-inf`, `inf` for `inf`, NaN for NaN and 1 for `-0.0`
/// - Log must give NaN for `-inf`, `inf` for `inf`, NaN for NaN and `-inf` for `-0.0`
/// - Sqrt must give NaN for `-inf`, `inf` for `inf`, NaN for NaN and `-0.0` for `-0.0`
/// - Erf must give `-1` for `-inf`, `1` for `inf`, NaN for NaN and `-0.0` for `-0.0`
/// - a maximum of signed integers must start from the lowest value, so that a row
///   of only negative values gives its largest value
/// - a maximum of unsigned integers must start from 0 and compare unsigned values,
///   so that a row of values below 2^31 gives its largest value
/// - an integer sum must wrap.
#[test]
fn float_unary_and_reduce_special_values() {
    let ir = r#"
        builtin.module @onnx_module
        {
        ^block1():
            builtin.func @model: builtin.function <(tensor.ranked <4 : builtin.fp32 >, builtin.fp32, tensor.ranked <2x3 : builtin.integer i32>, tensor.ranked <2x3 : builtin.integer ui32>) -> (tensor.ranked <4 : builtin.fp32 >, builtin.fp32, tensor.ranked <4 : builtin.fp32 >, builtin.fp32, tensor.ranked <4 : builtin.fp32 >, tensor.ranked <2 : builtin.integer i32>, tensor.ranked <1x3 : builtin.integer i32>, tensor.ranked <2 : builtin.integer ui32>, tensor.ranked <4 : builtin.fp32 >, builtin.fp32)>
            {
            ^entry(f: tensor.ranked <4 : builtin.fp32 >, s: builtin.fp32, i: tensor.ranked <2x3 : builtin.integer i32>, u: tensor.ranked <2x3 : builtin.integer ui32>):
                ef = onnx.exp f : tensor.ranked <4 : builtin.fp32 >;
                es = onnx.exp s : builtin.fp32;
                lf = onnx.log f : tensor.ranked <4 : builtin.fp32 >;
                ls = onnx.log s : builtin.fp32;
                qf = onnx.sqrt f : tensor.ranked <4 : builtin.fp32 >;
                mi = onnx.reduce_max i [1] keepdims=false : tensor.ranked <2 : builtin.integer i32>;
                si = onnx.reduce_sum i [0] keepdims=true : tensor.ranked <1x3 : builtin.integer i32>;
                mu = onnx.reduce_max u [1] keepdims=false : tensor.ranked <2 : builtin.integer ui32>;
                rf = onnx.erf f : tensor.ranked <4 : builtin.fp32 >;
                rs = onnx.erf s : builtin.fp32;
                onnx.return ef, es, lf, ls, qf, mi, si, mu, rf, rs
            }
        }
        "#;
    let f = [f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -0.0];
    let s = 1.0f32;
    let i = [i32::MIN, 4, 2, -1, -3, -2];
    let u = [1u32, 7, 3, 5, u32::MAX, 2];

    let f_data = TensorData::new(f.to_vec(), [4]);
    let i_data = TensorData::new(i.to_vec(), [2, 3]);
    let f_descriptor = jit::build_input_descriptor::<f32>(&f_data);
    let i_descriptor = jit::build_input_descriptor::<i32>(&i_data);
    let u_data = TensorData::new(u.to_vec(), [2, 3]);
    let u_descriptor = jit::build_input_descriptor::<u32>(&u_data);
    let mut ef = jit::build_empty_output_descriptor(1);
    let mut es = f32::NAN;
    let mut lf = jit::build_empty_output_descriptor(1);
    let mut ls = f32::NAN;
    let mut qf = jit::build_empty_output_descriptor(1);
    let mut mi = jit::build_empty_output_descriptor(1);
    let mut si = jit::build_empty_output_descriptor(2);
    let mut mu = jit::build_empty_output_descriptor(1);
    let mut rf = jit::build_empty_output_descriptor(1);
    let mut rs = f32::NAN;
    jit::run_packed_ir(
        ir,
        &[
            f_descriptor.as_ptr(),
            (&raw const s).cast(),
            i_descriptor.as_ptr(),
            u_descriptor.as_ptr(),
        ],
        &[
            ef.as_mut_ptr(),
            (&raw mut es).cast(),
            lf.as_mut_ptr(),
            (&raw mut ls).cast(),
            qf.as_mut_ptr(),
            mi.as_mut_ptr(),
            si.as_mut_ptr(),
            mu.as_mut_ptr(),
            rf.as_mut_ptr(),
            (&raw mut rs).cast(),
        ],
    );

    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let unary_cases = [
        ("exp", &ef, [0.0, inf, nan, 1.0]),
        ("log", &lf, [nan, inf, nan, -inf]),
        ("sqrt", &qf, [nan, inf, nan, -0.0]),
        ("erf", &rf, [-1.0, 1.0, nan, -0.0]),
    ];
    for (name, output, expected) in unary_cases {
        let actual = jit::read_output::<f32>(output, &[4]);
        for (idx, (a, e)) in actual.iter().zip(&expected).enumerate() {
            // NaN must match NaN, and every other element must match bit for bit.
            assert!(
                (a.is_nan() && e.is_nan()) || a.to_bits() == e.to_bits(),
                "{name}, element {idx}: got {a:?}, expected {e:?}"
            );
        }
    }
    assert_eq!(es, 1.0f32.exp());
    assert_eq!(ls.to_bits(), 0.0f32.to_bits());
    // erf(1) to f32 precision.
    assert!((rs - 0.842_700_8).abs() <= f32::EPSILON, "got {rs}");
    assert_eq!(jit::read_output::<i32>(&mi, &[2]), [4, -1]);
    assert_eq!(jit::read_output::<i32>(&si, &[1, 3]), [i32::MAX, 1, 0]);
    assert_eq!(jit::read_output::<u32>(&mu, &[2]), [7, u32::MAX]);
}

/// Row-major `[m, k] x [k, n]` matrix product.
fn matmul_reference(lhs: &[f32], rhs: &[f32], (m, k, n): (usize, usize, usize)) -> Vec<f32> {
    (0..m)
        .flat_map(|i| (0..n).map(move |j| (0..k).map(|l| lhs[i * k + l] * rhs[l * n + j]).sum()))
        .collect()
}

/// Check that one compilation of matrix products with a dynamic batch dimension
/// gives the product of each batch for several batch sizes:
/// - a batched lhs with an unbatched rhs to broadcast
/// - a vector lhs to broadcast and reshape, with a batched rhs
/// - a batched lhs with a batched rhs, with equal dynamic batch sizes
#[test]
fn matmul_dynamic_batch() {
    let ir = r#"
    builtin.module @onnx_module
    {
    ^block1():
        builtin.func @model: builtin.function <(tensor.ranked <?x2x3 : builtin.fp32 >, tensor.ranked <3x4 : builtin.fp32 >, tensor.ranked <3 : builtin.fp32 >, tensor.ranked <?x3x4 : builtin.fp32 >) -> (tensor.ranked <?x2x4 : builtin.fp32 >, tensor.ranked <?x4 : builtin.fp32 >, tensor.ranked <?x2x4 : builtin.fp32 >)>
        {
        ^entry(a: tensor.ranked <?x2x3 : builtin.fp32 >, w: tensor.ranked <3x4 : builtin.fp32 >, v: tensor.ranked <3 : builtin.fp32 >, b: tensor.ranked <?x3x4 : builtin.fp32 >):
            p = onnx.matmul a, w : tensor.ranked <?x2x4 : builtin.fp32 >;
            q = onnx.matmul v, b : tensor.ranked <?x4 : builtin.fp32 >;
            r = onnx.matmul a, b : tensor.ranked <?x2x4 : builtin.fp32 >;
            onnx.return p, q, r
        }
    }
    "#;
    let compiled = jit::compile_ir(ir);
    let values = |len: usize, scale: f32| (0..len).map(|i| (i as f32 - 5.0) * scale).collect();
    let w: Vec<f32> = values(12, 0.25);
    let v: Vec<f32> = values(3, 1.5);
    for batch in [1, 3] {
        let a: Vec<f32> = values(batch * 6, 0.5);
        let b: Vec<f32> = values(batch * 12, -0.75);
        let data = [
            TensorData::new(a.clone(), [batch, 2, 3]),
            TensorData::new(w.clone(), [3, 4]),
            TensorData::new(v.clone(), [3]),
            TensorData::new(b.clone(), [batch, 3, 4]),
        ];
        let descriptors = data.each_ref().map(jit::build_input_descriptor::<f32>);
        let mut outputs = [3, 2, 3].map(jit::build_empty_output_descriptor);
        let [p, q, r] = &mut outputs;
        compiled.call(
            &descriptors.each_ref().map(|descriptor| descriptor.as_ptr()),
            &[p.as_mut_ptr(), q.as_mut_ptr(), r.as_mut_ptr()],
        );

        let a_batches = a.chunks(6);
        let b_batches = b.chunks(12);
        let expected_p: Vec<f32> = a_batches
            .clone()
            .flat_map(|a| matmul_reference(a, &w, (2, 3, 4)))
            .collect();
        let expected_q: Vec<f32> = b_batches
            .clone()
            .flat_map(|b| matmul_reference(&v, b, (1, 3, 4)))
            .collect();
        let expected_r: Vec<f32> = a_batches
            .zip(b_batches)
            .flat_map(|(a, b)| matmul_reference(a, b, (2, 3, 4)))
            .collect();
        assert_eq!(jit::read_output::<f32>(p, &[batch, 2, 4]), expected_p);
        assert_eq!(jit::read_output::<f32>(q, &[batch, 4]), expected_q);
        assert_eq!(jit::read_output::<f32>(r, &[batch, 2, 4]), expected_r);
    }
}

/// Check that one compilation with a dynamic number of rows gives the expected results
/// for several numbers of rows:
/// - a scalar to splat to the rows
/// - a row vector lhs to broadcast to the rows
/// - a column with a dynamic number of rows to broadcast along the row
/// - a sum along each row without `keepdims`, with a result to reshape
/// - a concatenation along the dynamic dimension, and one along the static dimension
/// - a dynamic number of indices, some of them negative, into the rows and into the columns
#[test]
fn dynamic_rows() {
    let ir = r#"
    builtin.module @onnx_module
    {
    ^block1():
        builtin.func @model: builtin.function <(tensor.ranked <?x3 : builtin.fp32 >, builtin.fp32, tensor.ranked <3 : builtin.fp32 >, tensor.ranked <?x1 : builtin.fp32 >, tensor.ranked <?x2 : builtin.integer i32>) -> (tensor.ranked <?x3 : builtin.fp32 >, tensor.ranked <?x3 : builtin.fp32 >, tensor.ranked <?x3 : builtin.fp32 >, tensor.ranked <? : builtin.fp32 >, tensor.ranked <?x3 : builtin.fp32 >, tensor.ranked <?x4 : builtin.fp32 >, tensor.ranked <?x2x3 : builtin.fp32 >, tensor.ranked <?x?x2 : builtin.fp32 >)>
        {
        ^entry(x: tensor.ranked <?x3 : builtin.fp32 >, s: builtin.fp32, row: tensor.ranked <3 : builtin.fp32 >, column: tensor.ranked <?x1 : builtin.fp32 >, i: tensor.ranked <?x2 : builtin.integer i32>):
            shifted = onnx.add x, s : tensor.ranked <?x3 : builtin.fp32 >;
            difference = onnx.sub row, x : tensor.ranked <?x3 : builtin.fp32 >;
            scaled = onnx.mul x, column : tensor.ranked <?x3 : builtin.fp32 >;
            sums = onnx.reduce_sum x [1] keepdims=false : tensor.ranked <? : builtin.fp32 >;
            stacked = onnx.concat x, shifted, x dim 0 : tensor.ranked <?x3 : builtin.fp32 >;
            widened = onnx.concat x, column dim 1 : tensor.ranked <?x4 : builtin.fp32 >;
            picked_rows = onnx.gather x, i dim 0 : tensor.ranked <?x2x3 : builtin.fp32 >;
            picked_columns = onnx.gather x, i dim 1 : tensor.ranked <?x?x2 : builtin.fp32 >;
            onnx.return shifted, difference, scaled, sums, stacked, widened, picked_rows, picked_columns
        }
    }
    "#;
    let compiled = jit::compile_ir(ir);
    let s = 0.5f32;
    let row = [10.0f32, 20.0, 30.0];
    // Negative indices must be relative to the end.
    let indices = [0i32, -1, -1, 0, 0, 0];
    let indices_data = TensorData::new(indices.to_vec(), [3, 2]);
    let indices_descriptor = jit::build_input_descriptor::<i32>(&indices_data);
    for rows in [1, 4] {
        let x: Vec<f32> = (0..rows * 3).map(|i| i as f32 * 1.25).collect();
        let column: Vec<f32> = (0..rows).map(|i| i as f32 + 2.0).collect();
        let x_data = TensorData::new(x.clone(), [rows, 3]);
        let row_data = TensorData::new(row.to_vec(), [3]);
        let column_data = TensorData::new(column.clone(), [rows, 1]);
        let x_descriptor = jit::build_input_descriptor::<f32>(&x_data);
        let row_descriptor = jit::build_input_descriptor::<f32>(&row_data);
        let column_descriptor = jit::build_input_descriptor::<f32>(&column_data);
        let mut outputs = [2, 2, 2, 1, 2, 2, 3, 3].map(jit::build_empty_output_descriptor);
        let [
            shifted,
            difference,
            scaled,
            sums,
            stacked,
            widened,
            picked_rows,
            picked_columns,
        ] = &mut outputs;
        compiled.call(
            &[
                x_descriptor.as_ptr(),
                (&raw const s).cast(),
                row_descriptor.as_ptr(),
                column_descriptor.as_ptr(),
                indices_descriptor.as_ptr(),
            ],
            &[
                shifted.as_mut_ptr(),
                difference.as_mut_ptr(),
                scaled.as_mut_ptr(),
                sums.as_mut_ptr(),
                stacked.as_mut_ptr(),
                widened.as_mut_ptr(),
                picked_rows.as_mut_ptr(),
                picked_columns.as_mut_ptr(),
            ],
        );

        let expected_shifted: Vec<f32> = x.iter().map(|x| x + s).collect();
        let expected_difference: Vec<f32> =
            x.iter().enumerate().map(|(i, x)| row[i % 3] - x).collect();
        let expected_scaled: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, x)| x * column[i / 3])
            .collect();
        let expected_sums: Vec<f32> = x.chunks(3).map(|row| row.iter().sum()).collect();
        let expected_stacked = [&x[..], &expected_shifted, &x].concat();
        let expected_widened: Vec<f32> = x
            .chunks(3)
            .zip(&column)
            .flat_map(|(row, c)| [row[0], row[1], row[2], *c])
            .collect();
        assert_eq!(
            jit::read_output::<f32>(shifted, &[rows, 3]),
            expected_shifted
        );
        assert_eq!(
            jit::read_output::<f32>(difference, &[rows, 3]),
            expected_difference
        );
        assert_eq!(jit::read_output::<f32>(scaled, &[rows, 3]), expected_scaled);
        assert_eq!(jit::read_output::<f32>(sums, &[rows]), expected_sums);
        assert_eq!(
            jit::read_output::<f32>(stacked, &[3 * rows, 3]),
            expected_stacked,
            "stacked"
        );
        assert_eq!(
            jit::read_output::<f32>(widened, &[rows, 4]),
            expected_widened,
            "widened"
        );
        let position = |index: i32, size: usize| {
            if index < 0 {
                size - index.unsigned_abs() as usize
            } else {
                index as usize
            }
        };
        let expected_picked_rows: Vec<f32> = indices
            .iter()
            .flat_map(|index| x[position(*index, rows) * 3..][..3].iter().copied())
            .collect();
        let expected_picked_columns: Vec<f32> = x
            .chunks(3)
            .flat_map(|row| indices.map(|index| row[position(index, 3)]))
            .collect();
        assert_eq!(
            jit::read_output::<f32>(picked_rows, &[3, 2, 3]),
            expected_picked_rows,
            "picked_rows"
        );
        assert_eq!(
            jit::read_output::<f32>(picked_columns, &[rows, 3, 2]),
            expected_picked_columns,
            "picked_columns"
        );
    }
}
