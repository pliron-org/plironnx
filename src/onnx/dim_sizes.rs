// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Runtime dimension sizes of ranked tensors, as `index` values

use std::ops::Mul;

use pliron::{
    builtin::op_interfaces::OneResultInterface,
    context::Context,
    irbuild::inserter::Inserter,
    r#type::{Typed, TypedHandle},
    value::Value,
};
use pliron_common_dialects::index::ops::{
    IndexAddOp, IndexConstantOp, IndexDivUOp, IndexMinUOp, IndexMulOp,
};
use pliron_tensor::{
    memref::{
        ops::SliceParam,
        type_interfaces::{Dimension, Shape, ShapedType},
    },
    tensor::{ops::DimOp as TensorDimOp, types::RankedTensorType},
};

/// Greatest common divisor of `a` and `b`, with `gcd(0, 0) = 0`.
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Shape of the ranked `tensor`.
fn tensor_shape(ctx: &Context, tensor: Value) -> Shape {
    TypedHandle::<RankedTensorType>::from_handle(tensor.get_type(ctx), ctx)
        .expect("a dimension size query needs a ranked tensor")
        .deref(ctx)
        .shape()
        .clone()
}

/// Generate `index.constant value` and return its result.
pub fn gen_index_constant(ctx: &mut Context, ins: &mut dyn Inserter, value: usize) -> Value {
    let op = IndexConstantOp::new(ctx, value);
    ins.append_op(ctx, &op);
    op.get_result(ctx)
}

/// Generate `lhs + rhs` and return its result.
pub fn gen_add(ctx: &mut Context, ins: &mut dyn Inserter, lhs: Value, rhs: Value) -> Value {
    let op = IndexAddOp::new(ctx, lhs, rhs);
    ins.append_op(ctx, &op);
    op.get_result(ctx)
}

/// Generate `lhs * rhs` and return its result.
fn gen_mul(ctx: &mut Context, ins: &mut dyn Inserter, lhs: Value, rhs: Value) -> Value {
    let op = IndexMulOp::new(ctx, lhs, rhs);
    ins.append_op(ctx, &op);
    op.get_result(ctx)
}

/// Generate `min(lhs, rhs)` and return its result.
pub fn gen_min(ctx: &mut Context, ins: &mut dyn Inserter, lhs: Value, rhs: Value) -> Value {
    let op = IndexMinUOp::new(ctx, lhs, rhs);
    ins.append_op(ctx, &op);
    op.get_result(ctx)
}

/// Generate code for `dividend / divisor`, rounded up, and return its value.
/// `divisor` must not be 0.
pub fn gen_div_ceil(
    ctx: &mut Context,
    ins: &mut dyn Inserter,
    dividend: Value,
    divisor: usize,
) -> Value {
    if divisor == 1 {
        return dividend;
    }
    let round_up = gen_index_constant(ctx, ins, divisor - 1);
    let sum = IndexAddOp::new(ctx, dividend, round_up);
    ins.append_op(ctx, &sum);
    let sum = sum.get_result(ctx);
    let divisor = gen_index_constant(ctx, ins, divisor);
    let op = IndexDivUOp::new(ctx, sum, divisor);
    ins.append_op(ctx, &op);
    op.get_result(ctx)
}

/// Generate code for the size of the ranked `tensor`'s dimension `dim` and return its value:
/// - an `index.constant` for a static size
/// - a `tensor.dim` for a dynamic size
pub fn gen_dim_size(ctx: &mut Context, ins: &mut dyn Inserter, tensor: Value, dim: usize) -> Value {
    match tensor_shape(ctx, tensor)[dim] {
        Dimension::Static(size) => gen_index_constant(ctx, ins, size),
        Dimension::Dynamic => {
            let index = gen_index_constant(ctx, ins, dim);
            let op = TensorDimOp::new(ctx, tensor, index);
            ins.append_op(ctx, &op);
            op.get_result(ctx)
        }
    }
}

/// Generate code for the size of each dimension of the ranked `tensor`, as [SliceParam]s.
pub fn gen_slice_sizes(
    ctx: &mut Context,
    ins: &mut dyn Inserter,
    tensor: Value,
) -> Vec<SliceParam> {
    tensor_shape(ctx, tensor)
        .iter()
        .enumerate()
        .map(|(dim, size)| match size {
            Dimension::Static(size) => SliceParam::Static(*size),
            Dimension::Dynamic => SliceParam::Dynamic(gen_dim_size(ctx, ins, tensor, dim)),
        })
        .collect()
}

/// Generate code for the dimension size of a broadcast result and return its value.
///
/// `candidate_opd_dims` are operand dimensions that align with the result dimension.
///
/// The result dimension size is computed from the first (most useful) of:
/// - a static operand dimension size other than 1
/// - a dynamic operand dimension size (dynamic dimensions are not broadcast)
/// - 1
pub fn gen_broadcast_dim_size(
    ctx: &mut Context,
    ins: &mut dyn Inserter,
    // [(tensor, dimension)]
    candidate_opd_dims: &[(Value, usize)],
) -> Value {
    // Gather each candidate dimension's static or dynamic size.
    let dims = candidate_opd_dims
        .iter()
        .map(|&(tensor, dim)| (tensor, dim, tensor_shape(ctx, tensor)[dim].clone()))
        .collect::<Vec<_>>();

    // Find a static size != 1.
    // The broadcasting op's verifier checks that all non-1 static sizes are equal.
    if let Some((_, _, Dimension::Static(size))) = dims
        .iter()
        .find(|(_, _, size)| matches!(size, Dimension::Static(size) if *size != 1))
    {
        return gen_index_constant(ctx, ins, *size);
    }

    // If not, use a dynamic size.
    if let Some(&(tensor, dim, _)) = dims
        .iter()
        .find(|(_, _, size)| matches!(size, Dimension::Dynamic))
    {
        return gen_dim_size(ctx, ins, tensor, dim);
    }

    // We couldn't find a non-1 static or a dynamic dimension size. So use 1.
    gen_index_constant(ctx, ins, 1)
}

/// Generate code for the dynamic dimension sizes of a broadcast result and return them.
///
/// - `opds` shapes align with `result_shape`'s trailing dimensions.
/// - `result_shape` dimensions are broadcasts of their `opds` counterparts.
///
/// Each size is computed from the first (most useful) of:
/// - a static size other than 1 of an aligned operand dimension
/// - a dynamic size of an aligned operand dimension (dynamic dimensions are not broadcast)
/// - 1
pub fn gen_broadcast_dynamic_dim_sizes(
    ctx: &mut Context,
    ins: &mut dyn Inserter,
    result_shape: &[Dimension],
    opds: &[Value],
) -> Vec<Value> {
    let opd_ranks = opds
        .iter()
        .map(|opd| tensor_shape(ctx, *opd).rank())
        .collect::<Vec<_>>();
    let result_rank = result_shape.len();
    result_shape
        .iter()
        .enumerate()
        .filter(|(_, dim)| matches!(dim, Dimension::Dynamic))
        .map(|(dim, _)| {
            // The operand dimensions aligned with `dim`. A lower-rank operand
            // does not have any dimension aligned with a leading result dimension.
            let candidate_opd_dims = opds
                .iter()
                .zip(&opd_ranks)
                .filter_map(|(opd, opd_rank)| {
                    (dim + opd_rank)
                        .checked_sub(result_rank)
                        .map(|opd_dim| (*opd, opd_dim))
                })
                .collect::<Vec<_>>();
            gen_broadcast_dim_size(ctx, ins, &candidate_opd_dims)
        })
        .collect()
}

/// Product of a static factor and the sizes of dynamic tensor dimensions.
///
/// Code for the dynamic sizes is generated only by [DimSizeProduct::gen_value] and
/// [DimSizeProduct::gen_quotient], so that a quotient can cancel the dimensions
/// shared by the dividend and the divisor.
#[derive(Debug, Clone)]
pub struct DimSizeProduct {
    static_factor: usize,
    /// `(tensor, dimension)` pairs of dynamic dimensions.
    dynamic_dims: Vec<(Value, usize)>,
}

impl DimSizeProduct {
    /// Product of the sizes of the dimensions `dims` of the ranked `tensor`.
    pub fn of_dims(ctx: &Context, tensor: Value, dims: impl IntoIterator<Item = usize>) -> Self {
        let shape = tensor_shape(ctx, tensor);
        let mut product = DimSizeProduct {
            static_factor: 1,
            dynamic_dims: vec![],
        };
        for dim in dims {
            match shape[dim] {
                Dimension::Static(size) => product.static_factor *= size,
                Dimension::Dynamic => product.dynamic_dims.push((tensor, dim)),
            }
        }
        product
    }

    /// Product of a static `size`.
    pub fn of_static(size: usize) -> Self {
        DimSizeProduct {
            static_factor: size,
            dynamic_dims: vec![],
        }
    }

    /// The static value of `self`.
    pub fn static_value(&self) -> Option<usize> {
        self.dynamic_dims.is_empty().then_some(self.static_factor)
    }

    /// Generate code to realize `self` and return its value.
    pub fn gen_value(&self, ctx: &mut Context, ins: &mut dyn Inserter) -> Value {
        let mut product = None;
        for &(tensor, dim) in &self.dynamic_dims {
            let size = gen_dim_size(ctx, ins, tensor, dim);
            product = Some(match product {
                None => size,
                Some(product) => gen_mul(ctx, ins, product, size),
            });
        }
        match product {
            None => gen_index_constant(ctx, ins, self.static_factor),
            Some(product) => {
                if self.static_factor == 1 {
                    product
                } else {
                    let factor = gen_index_constant(ctx, ins, self.static_factor);
                    gen_mul(ctx, ins, product, factor)
                }
            }
        }
    }

    /// Generate code for `self / divisor` and return its value.
    /// `self % divisor` must be 0.
    ///
    /// Factors common to `self` and `divisor` are cancelled before the division:
    /// - each `(tensor, dimension)` pair common to both is removed from both
    /// - both static factors are divided by their greatest common divisor
    ///
    /// Example: `(dim(t, 0) * 784) / 784` generates only `tensor.dim t, 0`, without the division.
    pub fn gen_quotient(
        mut self,
        mut divisor: Self,
        ctx: &mut Context,
        ins: &mut dyn Inserter,
    ) -> Value {
        divisor.dynamic_dims.retain(|dim| {
            match self.dynamic_dims.iter().position(|other| other == dim) {
                Some(position) => {
                    self.dynamic_dims.swap_remove(position);
                    false
                }
                None => true,
            }
        });
        // `max` keeps two static factors of zero unchanged.
        let common = gcd(self.static_factor, divisor.static_factor).max(1);
        self.static_factor /= common;
        divisor.static_factor /= common;
        let dividend = self.gen_value(ctx, ins);
        if divisor.dynamic_dims.is_empty() && divisor.static_factor == 1 {
            return dividend;
        }
        let divisor = divisor.gen_value(ctx, ins);
        let op = IndexDivUOp::new(ctx, dividend, divisor);
        ins.append_op(ctx, &op);
        op.get_result(ctx)
    }
}

impl Mul for DimSizeProduct {
    type Output = Self;

    fn mul(mut self, other: Self) -> Self {
        self.static_factor *= other.static_factor;
        self.dynamic_dims.extend(other.dynamic_dims);
        self
    }
}
