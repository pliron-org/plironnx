// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! ONNX dialect operations.

use core::cell::Ref;
use pliron::{
    attribute::{AttrObj, attr_cast},
    builtin::{
        attr_interfaces::TypedAttrInterface,
        attributes::BoolAttr,
        op_interfaces::{
            AtLeastNOpdsInterface, IsTerminatorInterface, NOpdsInterface, NResultsInterface,
            OneOpdInterface, OneResultInterface, OperandNOfType, ResultNImplsTy, ResultNOfType,
            SameOperandsAndResultType, SameOperandsType, SameResultsType,
        },
        type_interfaces::FloatTypeInterface,
    },
    common_traits::Verify,
    context::Context,
    derive::{op_interface, op_interface_impl, pliron_attr, pliron_op},
    dict_key,
    op::{Op, op_cast},
    operation::Operation,
    printable::Printable,
    result::Result,
    r#type::{TypeHandle, Typed, TypedHandle, type_impls},
    value::Value,
    verify_err, verify_error,
};
use pliron_tensor::{
    memref::{
        attributes::{PermutationAttr, ReductionDimsAttr},
        layout::permute,
        op_interfaces::{
            DynamicDimensionOperandsOp, ReshapeOpInterface, TransposeOpInterface, reduced_shape,
        },
        type_interfaces::{Dimension, MultiDimensionalType, ShapedType},
    },
    tensor::{
        attributes::{CastSignednessAttr, ConvParamsAttr, PoolParamsAttr, WindowParamsAttr},
        ops::window_counts,
        types::{RankedTensorType, broadcast_shapes},
    },
};

use crate::onnx::types::{value_element_type, value_shape};

/// ONNX constant or initializer with a typed tensor or scalar value attribute.
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The constant tensor or scalar. |
#[pliron_op(
    name = "onnx.constant",
    format = "`<` $onnx_constant_value `>` ` : ` type($0)",
    interfaces = [NOpdsInterface<0>, OneResultInterface],
    attributes = (onnx_constant_value),
)]
pub struct ConstantOp;

#[derive(Debug, thiserror::Error)]
pub enum ConstantOpVerifyErr {
    #[error("onnx.constant does not have a value attribute")]
    MissingValue,
    #[error("The value attribute {0} of onnx.constant does not implement TypedAttrInterface")]
    ValueNotTyped(String),
    #[error("onnx.constant of type {result} has a value attribute of type {value}")]
    ValueTypeMismatch { result: String, value: String },
}

impl ConstantOp {
    /// Create a new ONNX constant.
    pub fn new(ctx: &mut Context, value: Box<dyn TypedAttrInterface>) -> Self {
        let result_type = value.get_type(ctx);
        let op = Operation::new_op::<Self>(ctx, vec![result_type], vec![], vec![], 0);
        op.set_attr_onnx_constant_value(ctx, value);
        op
    }

    /// Get the constant value that this operation defines.
    /// The [Ref] is a borrow of the containing [Operation] object.
    ///
    /// Use [`pliron::dyn_clone::clone_box`] to clone the value if required.
    pub fn get_value<'a>(&self, ctx: &'a Context) -> Ref<'a, dyn TypedAttrInterface> {
        Ref::map(
            self.get_attr_onnx_constant_value(ctx)
                .expect("onnx.constant must have a value attribute"),
            |attr| {
                attr_cast::<dyn TypedAttrInterface>(&**attr)
                    .expect("onnx.constant value attribute must implement TypedAttrInterface")
            },
        )
    }

    /// Move the value attribute out of this constant.
    ///
    /// **WARNING**: `self` will fail to verify after this operation.
    pub fn take_value(&self, ctx: &Context) -> AttrObj {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .0
            .remove(&constant_op_attr_names::ATTR_KEY_ONNX_CONSTANT_VALUE)
            .expect("onnx.constant must have a value attribute")
    }
}

impl Verify for ConstantOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let result_type = self.result_type(ctx);

        let Some(value) = self.get_attr_onnx_constant_value(ctx) else {
            return verify_err!(loc, ConstantOpVerifyErr::MissingValue);
        };
        let Some(typed_value) = attr_cast::<dyn TypedAttrInterface>(&**value) else {
            return verify_err!(
                loc,
                ConstantOpVerifyErr::ValueNotTyped(value.get_attr_id().to_string())
            );
        };

        if typed_value.get_type(ctx) != result_type {
            return verify_err!(
                loc,
                ConstantOpVerifyErr::ValueTypeMismatch {
                    result: result_type.disp(ctx).to_string(),
                    value: typed_value.get_type(ctx).disp(ctx).to_string(),
                }
            );
        }
        Ok(())
    }
}

/// Element-wise addition with implicit ONNX broadcasting, including host scalars.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `lhs` | The left tensor or scalar. |
/// | `rhs` | The right tensor or scalar. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The sum. Its shape is the broadcast shape of the operands. |
#[pliron_op(
    name = "onnx.add",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        NOpdsInterface<2>,
        OneResultInterface,
        BroadcastableBinaryOpInterface,
    ],
    verifier = "succ"
)]
pub struct AddOp;

impl AddOp {
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, result_type: TypeHandle) -> Self {
        Operation::new_op::<Self>(ctx, vec![result_type], vec![lhs, rhs], vec![], 0)
    }
}

/// Element-wise subtraction with implicit ONNX broadcasting, including host scalars.
#[pliron_op(
    name = "onnx.sub",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        NOpdsInterface<2>,
        OneResultInterface,
        BroadcastableBinaryOpInterface,
    ],
    verifier = "succ",
)]
pub struct SubOp;

impl SubOp {
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, result_type: TypeHandle) -> Self {
        Operation::new_op::<Self>(ctx, vec![result_type], vec![lhs, rhs], vec![], 0)
    }
}

/// Element-wise multiplication with implicit ONNX broadcasting, including host scalars.
#[pliron_op(
    name = "onnx.mul",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        NOpdsInterface<2>,
        OneResultInterface,
        BroadcastableBinaryOpInterface,
    ],
    verifier = "succ",
)]
pub struct MulOp;

impl MulOp {
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, result_type: TypeHandle) -> Self {
        Operation::new_op::<Self>(ctx, vec![result_type], vec![lhs, rhs], vec![], 0)
    }
}

/// Element-wise division with implicit ONNX broadcasting, including host scalars.
/// Integer division truncates toward zero.
#[pliron_op(
    name = "onnx.div",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        NOpdsInterface<2>,
        OneResultInterface,
        BroadcastableBinaryOpInterface,
    ],
    verifier = "succ",
)]
pub struct DivOp;

impl DivOp {
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, result_type: TypeHandle) -> Self {
        Operation::new_op::<Self>(ctx, vec![result_type], vec![lhs, rhs], vec![], 0)
    }
}

/// Rectified linear unit. Elementwise `max(x, 0)`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | The tensor or scalar, of a float or signed integer type. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The rectified value, with the type of `input`. |
#[pliron_op(
    name = "onnx.relu",
    format = "$0 ` : ` type($0)",
    interfaces = [OneOpdInterface, OneResultInterface],
)]
pub struct ReluOp;

#[derive(Debug, thiserror::Error)]
pub enum ReluOpVerifyErr {
    #[error(
        "The operand of onnx.relu has the type {operand}, but the result has the type {result}"
    )]
    TypeMismatch { operand: String, result: String },
    #[error("{0} is not a valid operand type for onnx.relu")]
    UnsupportedType(String),
}

impl ReluOp {
    /// Create a new ReluOp. The result type is set to `input`'s type.
    pub fn new(ctx: &mut Context, input: Value) -> Self {
        let result_type = input.get_type(ctx);
        Operation::new_op::<Self>(ctx, vec![result_type], vec![input], vec![], 0)
    }
}

impl Verify for ReluOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let operand_type = self.get_operand(ctx).get_type(ctx);
        let result_type = self.result_type(ctx);
        if operand_type != result_type {
            return verify_err!(
                loc,
                ReluOpVerifyErr::TypeMismatch {
                    operand: operand_type.disp(ctx).to_string(),
                    result: result_type.disp(ctx).to_string(),
                }
            );
        }
        if value_element_type(ctx, operand_type).is_none() {
            return verify_err!(
                loc,
                ReluOpVerifyErr::UnsupportedType(operand_type.disp(ctx).to_string())
            );
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum FloatUnaryOpVerifyErr {
    #[error("{ty} is not a valid operand type for {op}")]
    UnsupportedType { op: String, ty: String },
}

/// Elementwise unary operations on a float tensor or scalar.
#[op_interface]
pub trait FloatUnaryOpInterface:
    OneOpdInterface + OneResultInterface + SameOperandsAndResultType
{
    /// Create a new op. The result type is set to `input`'s type.
    fn new(ctx: &mut Context, input: Value) -> Self
    where
        Self: Sized,
    {
        let result_type = input.get_type(ctx);
        Operation::new_op::<Self>(ctx, vec![result_type], vec![input], vec![], 0)
    }

    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let loc = op.loc(ctx);
        let operand_type = op.get_operation().deref(ctx).get_operand(0).get_type(ctx);
        let is_float = value_element_type(ctx, operand_type)
            .is_some_and(|ty| type_impls::<dyn FloatTypeInterface>(&*ty.deref(ctx)));
        if !is_float {
            return verify_err!(
                loc,
                FloatUnaryOpVerifyErr::UnsupportedType {
                    op: op.get_opid().to_string(),
                    ty: operand_type.disp(ctx).to_string(),
                }
            );
        }
        Ok(())
    }
}

/// Elementwise base-e exponential, as defined by ONNX `Exp`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | The tensor or scalar, of a float type. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The exponential, with the type of `input`. |
#[pliron_op(
    name = "onnx.exp",
    format = "$0 ` : ` type($0)",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        SameOperandsType,
        SameResultsType,
        SameOperandsAndResultType,
        FloatUnaryOpInterface,
    ],
    verifier = "succ",
)]
pub struct ExpOp;

/// Elementwise natural logarithm, as defined by ONNX `Log`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | The tensor or scalar, of a float type. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The logarithm, with the type of `input`. |
#[pliron_op(
    name = "onnx.log",
    format = "$0 ` : ` type($0)",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        SameOperandsType,
        SameResultsType,
        SameOperandsAndResultType,
        FloatUnaryOpInterface,
    ],
    verifier = "succ",
)]
pub struct LogOp;

/// Elementwise square root, as defined by ONNX `Sqrt`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | The tensor or scalar, of a float type. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The square root, with the type of `input`. |
#[pliron_op(
    name = "onnx.sqrt",
    format = "$0 ` : ` type($0)",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        SameOperandsType,
        SameResultsType,
        SameOperandsAndResultType,
        FloatUnaryOpInterface,
    ],
    verifier = "succ",
)]
pub struct SqrtOp;

dict_key!(
    /// Attribute key for the [ReductionDimsAttr] of a [ReduceOpInterface] op.
    ATTR_KEY_REDUCE_DIMS,
    "onnx_reduce_dims"
);

dict_key!(
    /// Attribute key for the `keepdims` [BoolAttr] of a [ReduceOpInterface] op.
    ATTR_KEY_REDUCE_KEEPDIMS,
    "onnx_reduce_keepdims"
);

#[derive(Debug, thiserror::Error)]
pub enum ReduceOpVerifyErr {
    #[error("The reduction has no {ATTR_KEY_REDUCE_DIMS} attribute")]
    MissingDims,
    #[error("The reduction has no {ATTR_KEY_REDUCE_KEEPDIMS} attribute")]
    MissingKeepdims,
    #[error("The dims {dims:?} must be strictly increasing dimensions of the rank {rank} input")]
    InvalidDims { dims: Vec<usize>, rank: usize },
    #[error("The input and the result element types are different: {input} and {result}")]
    ElementTypeMismatch { input: String, result: String },
    #[error("The reduction gives the result shape {expected}, but the result has the shape {got}")]
    ResultShapeMismatch { expected: String, got: String },
}

/// Compute the result shape when `input_shape` is reduced over `reduced_dims`.
///
/// Each dimension of `input_shape` that is in `reduced_dims` is set to 1 if `keepdims`
/// is set, and is removed otherwise.
pub fn onnx_reduced_shape(
    input_shape: &[Dimension],
    reduced_dims: &[usize],
    keepdims: bool,
) -> Vec<Dimension> {
    if keepdims {
        return reduced_shape(input_shape, reduced_dims);
    }
    input_shape
        .iter()
        .enumerate()
        .filter(|(dim, _)| !reduced_dims.contains(dim))
        .map(|(_, size)| size.clone())
        .collect()
}

/// ONNX reductions of a tensor over `reduced_dims`.
///
/// ONNX's convention for an empty `axes` is to reduce along all dimensions.
/// Because our convention is to not reduce at all on an empty `reduced_dims`,
/// the import translates an empty `axes` into a full `reduced_dims`.
#[op_interface]
pub trait ReduceOpInterface:
    OneOpdInterface
    + OneResultInterface
    + OperandNOfType<0, RankedTensorType>
    + ResultNOfType<0, RankedTensorType>
{
    /// Reduced dimensions, in strictly increasing order.
    fn reduced_dims(&self, ctx: &Context) -> Vec<usize> {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<ReductionDimsAttr>(&ATTR_KEY_REDUCE_DIMS)
            .expect("the verifier checks that a reduction has reduced dims")
            .0
            .clone()
    }

    /// Are reduced dimensions retained with size one or removed entirely?
    fn keepdims(&self, ctx: &Context) -> bool {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<BoolAttr>(&ATTR_KEY_REDUCE_KEEPDIMS)
            .expect("the verifier checks that a reduction has keepdims")
            .clone()
            .into()
    }

    /// Set reduced dimensions and `keepdims`.
    fn set_reduction(&self, ctx: &Context, reduced_dims: Vec<usize>, keepdims: bool) {
        let attributes = &mut self.get_operation().deref_mut(ctx).attributes;
        attributes.set(
            ATTR_KEY_REDUCE_DIMS.clone(),
            ReductionDimsAttr(reduced_dims),
        );
        attributes.set(ATTR_KEY_REDUCE_KEEPDIMS.clone(), BoolAttr::new(keepdims));
    }

    // Check reduced dims, element types and the result shape.
    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let loc = op.loc(ctx);
        let op_ref = op.get_operation().deref(ctx);
        let Some(ReductionDimsAttr(reduced_dims)) = op_ref
            .attributes
            .get::<ReductionDimsAttr>(&ATTR_KEY_REDUCE_DIMS)
        else {
            return verify_err!(loc, ReduceOpVerifyErr::MissingDims);
        };
        let Some(keepdims) = op_ref.attributes.get::<BoolAttr>(&ATTR_KEY_REDUCE_KEEPDIMS) else {
            return verify_err!(loc, ReduceOpVerifyErr::MissingKeepdims);
        };
        let keepdims: bool = keepdims.clone().into();

        let tensor_type = |value: Value| {
            TypedHandle::<RankedTensorType>::from_handle(value.get_type(ctx), ctx)
                .expect("the interfaces verify that the operand and the result are ranked tensors")
        };
        let input_ty = tensor_type(op_ref.get_operand(0));
        let result_ty = tensor_type(op_ref.get_result(0));
        let (input_ty, result_ty) = (input_ty.deref(ctx), result_ty.deref(ctx));

        let rank = input_ty.rank();
        let increasing = reduced_dims.windows(2).all(|pair| pair[0] < pair[1]);
        if !increasing || reduced_dims.last().is_some_and(|&last| last >= rank) {
            return verify_err!(
                loc,
                ReduceOpVerifyErr::InvalidDims {
                    dims: reduced_dims.clone(),
                    rank
                }
            );
        }

        if input_ty.element_type() != result_ty.element_type() {
            return verify_err!(
                loc,
                ReduceOpVerifyErr::ElementTypeMismatch {
                    input: input_ty.element_type().disp(ctx).to_string(),
                    result: result_ty.element_type().disp(ctx).to_string(),
                }
            );
        }

        let expected = onnx_reduced_shape(input_ty.shape(), reduced_dims, keepdims);
        if !shapes_may_match(&expected, result_ty.shape()) {
            return verify_err!(
                loc,
                ReduceOpVerifyErr::ResultShapeMismatch {
                    expected: disp_shape(ctx, &expected),
                    got: disp_shape(ctx, result_ty.shape()),
                }
            );
        }
        Ok(())
    }
}

/// Maximum of the elements over `reduced_dims`, as defined by ONNX `ReduceMax`.
///
/// - Unsigned integers compare as unsigned values.
/// - Signed and signless integers compare as signed values.
/// - Floats follow IEEE 754-2019 `maximum`:
///   - a NaN gives NaN
///   - `-0.0` is less than `+0.0`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | The tensor to reduce. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The maximum. See [ReduceOpInterface] for its shape. |
#[pliron_op(
    name = "onnx.reduce_max",
    format = "$0 ` ` attr($onnx_reduce_dims, $ReductionDimsAttr) ` keepdims=` attr($onnx_reduce_keepdims, $BoolAttr) ` : ` type($0)",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        OperandNOfType<0, RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
        ReduceOpInterface,
    ],
    verifier = "succ",
)]
pub struct ReduceMaxOp;

impl ReduceMaxOp {
    /// Create a new ReduceMaxOp: the maximum of `input` over `reduced_dims`.
    pub fn new(
        ctx: &mut Context,
        input: Value,
        reduced_dims: Vec<usize>,
        keepdims: bool,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], vec![input], vec![], 0);
        op.set_reduction(ctx, reduced_dims, keepdims);
        op
    }
}

/// Sum of the elements over `reduced_dims`, as defined by ONNX `ReduceSum`.
///
/// Integer sums wrap around.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | The tensor to reduce. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The sum. See [ReduceOpInterface] for its shape. |
#[pliron_op(
    name = "onnx.reduce_sum",
    format = "$0 ` ` attr($onnx_reduce_dims, $ReductionDimsAttr) ` keepdims=` attr($onnx_reduce_keepdims, $BoolAttr) ` : ` type($0)",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        OperandNOfType<0, RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
        ReduceOpInterface,
    ],
    verifier = "succ",
)]
pub struct ReduceSumOp;

impl ReduceSumOp {
    /// Create a new ReduceSumOp: the sum of `input` over `reduced_dims`.
    pub fn new(
        ctx: &mut Context,
        input: Value,
        reduced_dims: Vec<usize>,
        keepdims: bool,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], vec![input], vec![], 0);
        op.set_reduction(ctx, reduced_dims, keepdims);
        op
    }
}

/// Matrix product with NumPy semantics, as defined by ONNX `MatMul`.
///
/// | `lhs`                 | `rhs`                 | `result`      |
/// |-----------------------|-----------------------|---------------|
/// | `[..., M, K]`         | `[..., K, N]`         | `[..., M, N]` |
/// | `[K]` (as `[1, K]`)   | `[..., K, N]`         | `[..., N]`    |
/// | `[..., M, K]`         | `[K]` (as `[K, 1]`)   | `[..., M]`    |
/// | `[K]` (as `[1, K]`)   | `[K]` (as `[K, 1]`)   | `[]`          |
///
/// The batch dimensions (`...`) broadcast.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `lhs` | The left tensor, of shape `[..., M, K]` or `[K]`. |
/// | `rhs` | The right tensor, of shape `[..., K, N]` or `[K]`. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The product. |
#[pliron_op(
    name = "onnx.matmul",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        NOpdsInterface<2>,
        OneResultInterface,
        OperandNOfType<0, RankedTensorType>,
        OperandNOfType<1, RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
    ],
)]
pub struct MatMulOp;

#[derive(Debug, thiserror::Error)]
pub enum MatMulOpVerifyErr {
    #[error("The operands of onnx.matmul must have rank 1 or more")]
    ScalarOperand,
    #[error("onnx.matmul cannot multiply the shapes {lhs} and {rhs}")]
    IncompatibleShapes { lhs: String, rhs: String },
    #[error(
        "The operands of onnx.matmul give the result shape {expected}, but the result has the shape {got}"
    )]
    ResultShapeMismatch { expected: String, got: String },
    #[error(
        "The operand and result element types of onnx.matmul are different: {lhs}, {rhs} and {result}"
    )]
    ElementTypeMismatch {
        lhs: String,
        rhs: String,
        result: String,
    },
}

impl MatMulOp {
    pub fn new(
        ctx: &mut Context,
        lhs: Value,
        rhs: Value,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        Operation::new_op::<Self>(ctx, vec![result_type.into()], vec![lhs, rhs], vec![], 0)
    }

    pub fn lhs(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    pub fn rhs(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }
}

impl Verify for MatMulOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let tensor_type = |value: Value| {
            TypedHandle::<RankedTensorType>::from_handle(value.get_type(ctx), ctx)
                .expect("the interfaces verify that the operands and the result are ranked tensors")
        };
        let lhs_ty = tensor_type(self.lhs(ctx));
        let rhs_ty = tensor_type(self.rhs(ctx));
        let result_ty = tensor_type(self.get_result(ctx));
        let (lhs_ty, rhs_ty, result_ty) =
            (lhs_ty.deref(ctx), rhs_ty.deref(ctx), result_ty.deref(ctx));

        if lhs_ty.rank() == 0 || rhs_ty.rank() == 0 {
            return verify_err!(loc, MatMulOpVerifyErr::ScalarOperand);
        }
        let expected = matmul_shapes(lhs_ty.shape(), rhs_ty.shape())
            .ok_or_else(|| {
                verify_error!(
                    loc.clone(),
                    MatMulOpVerifyErr::IncompatibleShapes {
                        lhs: disp_shape(ctx, lhs_ty.shape()),
                        rhs: disp_shape(ctx, rhs_ty.shape()),
                    }
                )
            })?
            .result;
        if !shapes_may_match(&expected, result_ty.shape()) {
            return verify_err!(
                loc,
                MatMulOpVerifyErr::ResultShapeMismatch {
                    expected: disp_shape(ctx, &expected),
                    got: disp_shape(ctx, result_ty.shape()),
                }
            );
        }

        let element_type = lhs_ty.element_type();
        if rhs_ty.element_type() != element_type || result_ty.element_type() != element_type {
            return verify_err!(
                loc,
                MatMulOpVerifyErr::ElementTypeMismatch {
                    lhs: element_type.disp(ctx).to_string(),
                    rhs: rhs_ty.element_type().disp(ctx).to_string(),
                    result: result_ty.element_type().disp(ctx).to_string(),
                }
            );
        }
        Ok(())
    }
}

/// Shapes of an ONNX matrix product.
///
/// The shapes are taken after:
/// - vector operands are promoted to matrices
/// - batch dimensions are broadcast
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatMulShapes {
    /// The `lhs` shape after the promotion of a vector to a `[1, K]` matrix.
    pub lhs_matrix: Vec<Dimension>,
    /// The `rhs` shape after the promotion of a vector to a `[K, 1]` matrix.
    pub rhs_matrix: Vec<Dimension>,
    /// The `lhs` matrix shape with the broadcast batch dimensions.
    pub lhs_batched: Vec<Dimension>,
    /// The `rhs` matrix shape with the broadcast batch dimensions.
    pub rhs_batched: Vec<Dimension>,
    /// The shape of the matrix product of `lhs_batched` and `rhs_batched`, `[..., M, N]`.
    /// [`Self::result`] removes `M` if `lhs` is a vector, and `N` if `rhs` is a vector.
    pub result_batched: Vec<Dimension>,
    /// The ONNX result shape.
    pub result: Vec<Dimension>,
}

/// Compute [MatMulShapes] of `lhs x rhs` for compatible shapes.
pub fn matmul_shapes(lhs: &[Dimension], rhs: &[Dimension]) -> Option<MatMulShapes> {
    if lhs.is_empty() || rhs.is_empty() {
        // Rank-0 operands are incompatible with anything.
        return None;
    }
    // Promote a vector `lhs` to a `[1, K]` matrix and a vector `rhs` to a `[K, 1]` matrix.
    let lhs_matrix = if lhs.len() == 1 {
        vec![Dimension::Static(1), lhs[0].clone()]
    } else {
        lhs.to_vec()
    };
    let rhs_matrix = if rhs.len() == 1 {
        vec![rhs[0].clone(), Dimension::Static(1)]
    } else {
        rhs.to_vec()
    };
    let (lhs_batch, lhs_mk) = lhs_matrix.split_at(lhs_matrix.len() - 2);
    let (rhs_batch, rhs_kn) = rhs_matrix.split_at(rhs_matrix.len() - 2);
    let (m, lhs_k) = (lhs_mk[0].clone(), lhs_mk[1].clone());
    let (rhs_k, n) = (rhs_kn[0].clone(), rhs_kn[1].clone());
    // The sizes of the two `K` dimensions must not conflict.
    if matches!((&lhs_k, &rhs_k), (Dimension::Static(l), Dimension::Static(r)) if l != r) {
        return None;
    }
    let batch = broadcast_shapes(lhs_batch, rhs_batch)?;
    let batched = |rows: &Dimension, cols: &Dimension| {
        let mut shape = batch.clone();
        shape.extend([rows.clone(), cols.clone()]);
        shape
    };

    // Add `M` only if `lhs` is not a vector, and `N` only if `rhs` is not a vector.
    let mut result = batch.clone();
    if lhs.len() != 1 {
        result.push(m.clone());
    }
    if rhs.len() != 1 {
        result.push(n.clone());
    }
    Some(MatMulShapes {
        lhs_batched: batched(&m, &lhs_k),
        rhs_batched: batched(&rhs_k, &n),
        result_batched: batched(&m, &n),
        lhs_matrix,
        rhs_matrix,
        result,
    })
}

/// Do `lhs` and `rhs` have the same rank without conflicting static dimension sizes?
fn shapes_may_match(lhs: &[Dimension], rhs: &[Dimension]) -> bool {
    lhs.len() == rhs.len()
        && lhs
            .iter()
            .zip(rhs)
            .all(|(l, r)| !matches!((l, r), (Dimension::Static(l), Dimension::Static(r)) if l != r))
}

/// Shape-preserving element-type cast. The result type encodes ONNX `to`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | The tensor or scalar to convert. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The converted value, with the input shape. |
#[pliron_op(
    name = "onnx.cast",
    format = "$0 ` to ` type($0) ` ` attr($onnx_cast_signedness, $CastSignednessAttr)",
    interfaces = [OneOpdInterface, NOpdsInterface<1>, OneResultInterface],
    attributes = (onnx_cast_signedness: CastSignednessAttr),
)]
pub struct CastOp;

#[derive(Debug, thiserror::Error)]
pub enum CastOpVerifyErr {
    #[error("{0} is not a valid operand or result type for onnx.cast")]
    UnsupportedType(String),
    #[error("onnx.cast must keep the shape, but it changes {from} to {to}")]
    ShapeMismatch { from: String, to: String },
}

impl CastOp {
    pub fn new(
        ctx: &mut Context,
        input: Value,
        result_type: TypeHandle,
        signedness: CastSignednessAttr,
    ) -> Self {
        let op = Operation::new_op::<Self>(ctx, vec![result_type], vec![input], vec![], 0);
        op.set_attr_onnx_cast_signedness(ctx, signedness);
        op
    }

    pub fn signedness(&self, ctx: &Context) -> CastSignednessAttr {
        *self
            .get_attr_onnx_cast_signedness(ctx)
            .expect("onnx.cast must have a signedness attribute")
    }
}

impl Verify for CastOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let operand_type = self.get_operand(ctx).get_type(ctx);
        let result_type = self.result_type(ctx);

        let shape_of = |ty: TypeHandle| {
            value_shape(ctx, ty).ok_or_else(|| {
                verify_error!(
                    loc.clone(),
                    CastOpVerifyErr::UnsupportedType(ty.disp(ctx).to_string())
                )
            })
        };

        if shape_of(operand_type)? != shape_of(result_type)? {
            return verify_err!(
                loc,
                CastOpVerifyErr::ShapeMismatch {
                    from: operand_type.disp(ctx).to_string(),
                    to: result_type.disp(ctx).to_string(),
                }
            );
        }
        Ok(())
    }
}

/// Reshape a tensor using a compile-time ONNX shape. The inferred result type
/// contains the resolved dimensions, including any ONNX `-1` dimension.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | The tensor to reshape. |
/// | `dynamic_dimensions` | One [Index](pliron_common_dialects::index::types::IndexType) operand per dynamic result dimension, in result-dimension order. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The input tensor's elements arranged in the resolved shape. |
#[pliron_op(
    name = "onnx.reshape",
    format = "operands(CharSpace(`,`)) ` to ` type($0)",
    interfaces = [
        AtLeastNOpdsInterface<1>,
        OneResultInterface,
        OperandNOfType<0, RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
        ResultNImplsTy<0, dyn ShapedType>,
        ReshapeOpInterface<RankedTensorType>,
    ],
    verifier = "succ",
)]
pub struct ReshapeOp;

#[op_interface_impl]
impl DynamicDimensionOperandsOp for ReshapeOp {
    fn get_dynamic_dimensions(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(1).collect()
    }
}

impl ReshapeOp {
    /// Create a reshape of `input` to `result_type`.
    ///
    /// The runtime sizes of `result_type`'s dynamic dimensions are
    /// set to `dynamic_dimensions`.
    pub fn new(
        ctx: &mut Context,
        input: Value,
        dynamic_dimensions: Vec<Value>,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let mut operands = vec![input];
        operands.extend(dynamic_dimensions);
        Operation::new_op::<Self>(ctx, vec![result_type.into()], operands, vec![], 0)
    }
}

/// [Permute](permute) the dimensions of a tensor by the given
/// [permutation](PermutationAttr), so that for each source index `j`,
/// `result[permute(j, permutation)] = source[j]`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `source` | The source ranked tensor. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | A ranked tensor with the permuted shape of `source`. |
#[pliron_op(
    name = "onnx.transpose",
    format = "$0 ` ` attr($memref_transpose_permutation, $PermutationAttr) ` : ` type($0)",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        OperandNOfType<0, RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
        TransposeOpInterface<RankedTensorType>,
    ],
    verifier = "succ",
)]
pub struct TransposeOp;

impl TransposeOp {
    /// Create a new `TransposeOp` with the result type inferred.
    pub fn new(ctx: &mut Context, source: Value, permutation: Vec<usize>) -> Self {
        let (element_type, shape) = {
            let source_ty = source.get_type(ctx);
            let source_ty = source_ty.deref(ctx);
            let source_ty = source_ty
                .downcast_ref::<RankedTensorType>()
                .expect("onnx.transpose source must be ranked");
            (
                source_ty.element_type(),
                permute(source_ty.shape(), &permutation),
            )
        };
        let result_type = RankedTensorType::get(ctx, element_type, shape);
        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], vec![source], vec![], 0);
        op.set_permutation(ctx, permutation);
        op
    }
}

/// Spatial dimension padding for [WindowOpInterface] inputs.
#[pliron_attr(
    name = "onnx.pads",
    format = "`[` vec($begin, CharSpace(`,`)) `] [` vec($end, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PadsAttr {
    /// For each spatial dimension: the number of padding elements before the input.
    pub begin: Vec<usize>,
    /// For each spatial dimension: the number of padding elements after the input.
    pub end: Vec<usize>,
}

impl PadsAttr {
    /// Does any spatial dimension have padding?
    pub fn has_padding(&self) -> bool {
        self.begin.iter().chain(&self.end).any(|&pad| pad != 0)
    }

    /// Get the spatial shape of `input_shape` after padding.
    /// A padded dynamic dimension continues to be represented as dynamic.
    pub fn padded_shape(&self, input_shape: &[Dimension]) -> Vec<Dimension> {
        input_shape
            .iter()
            .enumerate()
            .map(|(i, dim)| match dim {
                Dimension::Static(size) => Dimension::Static(size + self.begin[i] + self.end[i]),
                Dimension::Dynamic => Dimension::Dynamic,
            })
            .collect()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum WindowOpVerifyErr {
    #[error("{op}: expected {operand} of rank at least 3, but found {ty}")]
    RankTooSmall {
        op: String,
        operand: &'static str,
        ty: String,
    },
    #[error(
        "{op}: expected {operand} of rank {input_rank} (the input rank), but found rank {rank}"
    )]
    RankMismatch {
        op: String,
        operand: &'static str,
        rank: usize,
        input_rank: usize,
    },
    #[error(
        "{op}: expected {spatial_rank} element(s) in {param}, one per spatial dimension, but found {len}"
    )]
    ParamLength {
        op: String,
        param: &'static str,
        len: usize,
        spatial_rank: usize,
    },
    #[error("{op}: {param} must not contain 0")]
    ZeroParam { op: String, param: &'static str },
    #[error("{op}: operands and result must have the same element type")]
    ElementTypeMismatch { op: String },
    #[error("{op}: expected {what} to be {expected}, but found {got}")]
    DimMismatch {
        op: String,
        what: String,
        got: usize,
        expected: usize,
    },
    #[error("{op}: {channels} output channels cannot be split into {group} groups")]
    ChannelsNotDivisible {
        op: String,
        channels: usize,
        group: usize,
    },
    #[error("{op}: the window does not fit in padded spatial input dimension {dim}")]
    WindowTooLarge { op: String, dim: usize },
    #[error("{op}: missing {attr}")]
    MissingAttr { op: String, attr: &'static str },
}

dict_key!(
    /// Attribute key for the [WindowParamsAttr] of a [WindowOpInterface] op.
    ATTR_KEY_WINDOW_PARAMS,
    "onnx_window_params"
);

dict_key!(
    /// Attribute key for the [PadsAttr] of a [WindowOpInterface] op.
    ATTR_KEY_PADS,
    "onnx_pads"
);

/// Window ops slide a window over `input`'s padded spatial dimensions
/// and combine each window into an element of the result.
///
/// - `input` shape: `[N, C, x...]`.
/// - result shape: `[N, C', y...]`.
///
/// where:
/// - `N`: batch size.
/// - `C`: number of input channels.
/// - `C'`: number of output channels, defined by the op.
/// - `x...`: sizes of one or more spatial dimensions.
/// - `y[i]`: [window count](pliron_tensor::tensor::ops::window_count) of `x[i]` with its
///   [padding](PadsAttr).
///
/// ### Attribute(s):
/// | Name | Static Name Identifier | Type |
/// |------|------------------------| -----|
/// | onnx_window_params | [ATTR_KEY_WINDOW_PARAMS] | [WindowParamsAttr] |
/// | onnx_pads | [ATTR_KEY_PADS] | [PadsAttr] |
#[op_interface]
pub trait WindowOpInterface: OneResultInterface + OperandNOfType<0, RankedTensorType> {
    /// Get the input operand.
    fn input(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Verify the op's attributes and operands that [Self::window_shape] needs,
    /// so that it does not panic.
    fn verify_window_shape(&self, ctx: &Context) -> Result<()>;

    /// Get the window sizes of all spatial dimensions.
    fn window_shape(&self, ctx: &Context) -> Vec<Dimension>;

    /// Get the window parameters.
    fn window_params(&self, ctx: &Context) -> WindowParamsAttr {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<WindowParamsAttr>(&ATTR_KEY_WINDOW_PARAMS)
            .expect("A window op must have window parameters")
            .clone()
    }

    /// Get the padding.
    fn pads(&self, ctx: &Context) -> PadsAttr {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<PadsAttr>(&ATTR_KEY_PADS)
            .expect("A window op must have padding")
            .clone()
    }

    /// Set the window parameters and the padding.
    fn set_window(&self, ctx: &mut Context, params: WindowParamsAttr, pads: PadsAttr) {
        let attributes = &mut self.get_operation().deref_mut(ctx).attributes;
        attributes.set(ATTR_KEY_WINDOW_PARAMS.clone(), params);
        attributes.set(ATTR_KEY_PADS.clone(), pads);
    }

    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let loc = op.loc(ctx);
        let op_name = op.get_opid().to_string();
        let op = op_cast::<dyn WindowOpInterface>(op)
            .expect("Operation does not implement WindowOpInterface");
        let input_ty = op.input(ctx).get_type(ctx);
        let result_ty = op.result_type(ctx);
        let (Some(input_shape), Some(result_shape)) =
            (value_shape(ctx, input_ty), value_shape(ctx, result_ty))
        else {
            return verify_err!(
                loc,
                WindowOpVerifyErr::RankTooSmall {
                    op: op_name,
                    operand: "result",
                    ty: result_ty.disp(ctx).to_string(),
                }
            );
        };
        if input_shape.len() < 3 {
            return verify_err!(
                loc,
                WindowOpVerifyErr::RankTooSmall {
                    op: op_name,
                    operand: "input",
                    ty: input_ty.disp(ctx).to_string(),
                }
            );
        }
        if result_shape.len() != input_shape.len() {
            return verify_err!(
                loc,
                WindowOpVerifyErr::RankMismatch {
                    op: op_name,
                    operand: "result",
                    rank: result_shape.len(),
                    input_rank: input_shape.len(),
                }
            );
        }
        if value_element_type(ctx, input_ty) != value_element_type(ctx, result_ty) {
            return verify_err!(loc, WindowOpVerifyErr::ElementTypeMismatch { op: op_name });
        }

        let attributes = &op.get_operation().deref(ctx).attributes;
        let Some(params) = attributes
            .get::<WindowParamsAttr>(&ATTR_KEY_WINDOW_PARAMS)
            .cloned()
        else {
            return verify_err!(
                loc,
                WindowOpVerifyErr::MissingAttr {
                    op: op_name,
                    attr: "window parameters",
                }
            );
        };
        let Some(pads) = attributes.get::<PadsAttr>(&ATTR_KEY_PADS).cloned() else {
            return verify_err!(
                loc,
                WindowOpVerifyErr::MissingAttr {
                    op: op_name,
                    attr: "padding",
                }
            );
        };
        op.verify_window_shape(ctx)?;
        let window_shape = op.window_shape(ctx);
        let spatial_rank = input_shape.len() - 2;
        let lengths = [
            ("strides", params.strides.len(), params.strides.contains(&0)),
            (
                "dilations",
                params.dilations.len(),
                params.dilations.contains(&0),
            ),
            ("begin pads", pads.begin.len(), false),
            ("end pads", pads.end.len(), false),
            (
                "window",
                window_shape.len(),
                window_shape.contains(&Dimension::Static(0)),
            ),
        ];
        for (param, len, has_zero) in lengths {
            if len != spatial_rank {
                return verify_err!(
                    loc,
                    WindowOpVerifyErr::ParamLength {
                        op: op_name,
                        param,
                        len,
                        spatial_rank,
                    }
                );
            }
            if has_zero {
                return verify_err!(loc, WindowOpVerifyErr::ZeroParam { op: op_name, param });
            }
        }

        // The batch dimension.
        if let (Dimension::Static(got), Dimension::Static(expected)) =
            (&result_shape[0], &input_shape[0])
            && got != expected
        {
            return verify_err!(
                loc,
                WindowOpVerifyErr::DimMismatch {
                    op: op_name,
                    what: "result dimension 0".to_string(),
                    got: *got,
                    expected: *expected,
                }
            );
        }
        // The spatial dimensions.
        let padded = pads.padded_shape(&input_shape[2..]);
        let Some(expected) =
            window_counts(&padded, &window_shape, &params.strides, &params.dilations)
        else {
            let dim = padded
                .iter()
                .zip(&window_shape)
                .enumerate()
                .find_map(|(dim, sizes)| match sizes {
                    (Dimension::Static(_), Dimension::Static(_)) => Some(dim),
                    _ => None,
                })
                .unwrap_or_default();
            return verify_err!(loc, WindowOpVerifyErr::WindowTooLarge { op: op_name, dim });
        };
        for (dim, sizes) in result_shape[2..].iter().zip(&expected).enumerate() {
            if let (Dimension::Static(got), Dimension::Static(expected)) = sizes
                && got != expected
            {
                return verify_err!(
                    loc,
                    WindowOpVerifyErr::DimMismatch {
                        op: op_name,
                        what: format!("result dimension {}", dim + 2),
                        got: *got,
                        expected: *expected,
                    }
                );
            }
        }
        Ok(())
    }
}

/// Max pooling over the padded spatial dimensions of the input, as defined by ONNX `MaxPool`.
/// Padding elements are excluded when computing the maximum.
///
/// - `input` shape: `[N, C, x...]`.
/// - result shape: `[N, C, y...]`.
///
/// where:
/// - `N`: batch size.
/// - `C`: number of channels.
/// - `x...`: sizes of one or more spatial dimensions.
/// - `y[i]`: [window count](pliron_tensor::tensor::ops::window_count) of `x[i]`
///   with its [padding](PadsAttr).
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | A float or signed integer tensor of shape `[N, C, x...]`. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The maximum of each window, of shape `[N, C, y...]`. |
#[pliron_op(
    name = "onnx.max_pool",
    format = "$0 ` ` attr($onnx_pool_params, $PoolParamsAttr) ` ` attr($onnx_window_params, $WindowParamsAttr) ` pads ` attr($onnx_pads, $PadsAttr) ` : ` type($0)",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        OperandNOfType<0, RankedTensorType>,
    ],
    attributes = (onnx_pool_params: PoolParamsAttr),
)]
pub struct MaxPoolOp;

impl MaxPoolOp {
    /// Create a new [MaxPoolOp].
    pub fn new(
        ctx: &mut Context,
        input: Value,
        (pool_params, window_params, pads): (PoolParamsAttr, WindowParamsAttr, PadsAttr),
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], vec![input], vec![], 0);
        op.set_attr_onnx_pool_params(ctx, pool_params);
        op.set_window(ctx, window_params, pads);
        op
    }

    /// Get the pooling parameters.
    pub fn pool_params(&self, ctx: &Context) -> PoolParamsAttr {
        self.get_attr_onnx_pool_params(ctx)
            .expect("onnx.max_pool must have pooling parameters")
            .clone()
    }
}

#[op_interface_impl]
impl WindowOpInterface for MaxPoolOp {
    fn verify_window_shape(&self, ctx: &Context) -> Result<()> {
        if self.get_attr_onnx_pool_params(ctx).is_none() {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::MissingAttr {
                    op: self.get_opid().to_string(),
                    attr: "pooling parameters",
                }
            );
        }
        Ok(())
    }

    fn window_shape(&self, ctx: &Context) -> Vec<Dimension> {
        self.pool_params(ctx)
            .window
            .into_iter()
            .map(Dimension::Static)
            .collect()
    }
}

impl Verify for MaxPoolOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        // The channels.
        let input_shape = value_shape(ctx, self.input(ctx).get_type(ctx))
            .expect("WindowOpInterface ensures a ranked input");
        let result_shape = value_shape(ctx, self.result_type(ctx))
            .expect("WindowOpInterface ensures a ranked result");
        if let (Dimension::Static(got), Dimension::Static(expected)) =
            (&result_shape[1], &input_shape[1])
            && got != expected
        {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::DimMismatch {
                    op: self.get_opid().to_string(),
                    what: "result dimension 1".to_string(),
                    got: *got,
                    expected: *expected,
                }
            );
        }
        Ok(())
    }
}

/// Convolution over the padded spatial dimensions of the input, without a bias,
/// as defined by ONNX `Conv`.
///
/// - `input` shape: `[N, C, x...]`.
/// - `filter` shape: `[M, C / G, k...]`.
/// - result shape: `[N, M, y...]`.
///
/// where:
/// - `N`: batch size.
/// - `C`: number of input channels.
/// - `M`: number of output channels.
/// - `G`: number of channel groups.
/// - `x...`: sizes of one or more spatial dimensions.
/// - `k...`: window sizes of the spatial dimensions.
/// - `y[i]`: [window count](pliron_tensor::tensor::ops::window_count) of `x[i]`
///   with its [padding](PadsAttr).
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | A tensor of shape `[N, C, x...]`. |
/// | `filter` | A tensor of shape `[M, C / G, k...]`. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The convolution, of shape `[N, M, y...]`. |
#[pliron_op(
    name = "onnx.conv",
    format = "$0 `, ` $1 ` ` attr($onnx_window_params, $WindowParamsAttr) ` ` attr($onnx_conv_params, $ConvParamsAttr) ` pads ` attr($onnx_pads, $PadsAttr) ` : ` type($0)",
    interfaces = [
        NOpdsInterface<2>,
        OneResultInterface,
        OperandNOfType<0, RankedTensorType>,
        OperandNOfType<1, RankedTensorType>,
    ],
    attributes = (onnx_conv_params: ConvParamsAttr),
)]
pub struct ConvOp;

impl ConvOp {
    /// Create a new [ConvOp].
    pub fn new(
        ctx: &mut Context,
        (input, filter): (Value, Value),
        (conv_params, window_params, pads): (ConvParamsAttr, WindowParamsAttr, PadsAttr),
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let op = Operation::new_op::<Self>(
            ctx,
            vec![result_type.into()],
            vec![input, filter],
            vec![],
            0,
        );
        op.set_attr_onnx_conv_params(ctx, conv_params);
        op.set_window(ctx, window_params, pads);
        op
    }

    /// Get the filter operand.
    pub fn filter(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    /// Get the convolution parameters.
    pub fn conv_params(&self, ctx: &Context) -> ConvParamsAttr {
        self.get_attr_onnx_conv_params(ctx)
            .expect("onnx.conv must have convolution parameters")
            .clone()
    }
}

#[op_interface_impl]
impl WindowOpInterface for ConvOp {
    fn verify_window_shape(&self, ctx: &Context) -> Result<()> {
        let input_rank = value_shape(ctx, self.input(ctx).get_type(ctx)).map_or(0, |s| s.len());
        let filter_rank = value_shape(ctx, self.filter(ctx).get_type(ctx)).map_or(0, |s| s.len());
        if filter_rank != input_rank {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::RankMismatch {
                    op: self.get_opid().to_string(),
                    operand: "filter",
                    rank: filter_rank,
                    input_rank,
                }
            );
        }
        Ok(())
    }

    fn window_shape(&self, ctx: &Context) -> Vec<Dimension> {
        value_shape(ctx, self.filter(ctx).get_type(ctx)).expect("onnx.conv filter must be ranked")
            [2..]
            .to_vec()
    }
}

impl Verify for ConvOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let op = self.get_opid().to_string();
        let Some(params) = self.get_attr_onnx_conv_params(ctx).map(|p| p.clone()) else {
            return verify_err!(
                loc,
                WindowOpVerifyErr::MissingAttr {
                    op,
                    attr: "convolution parameters",
                }
            );
        };
        if params.group == 0 {
            return verify_err!(loc, WindowOpVerifyErr::ZeroParam { op, param: "group" });
        }
        let filter_ty = self.filter(ctx).get_type(ctx);
        let input_ty = self.input(ctx).get_type(ctx);
        if value_element_type(ctx, filter_ty) != value_element_type(ctx, input_ty) {
            return verify_err!(loc, WindowOpVerifyErr::ElementTypeMismatch { op });
        }
        let filter = value_shape(ctx, filter_ty).expect("onnx.conv filter must be ranked");
        let input = value_shape(ctx, input_ty).expect("WindowOpInterface ensures a ranked input");
        let result = value_shape(ctx, self.result_type(ctx))
            .expect("WindowOpInterface ensures a ranked result");
        let mismatch = |what: &str, got: &Dimension, expected: Option<usize>| match (got, expected)
        {
            (Dimension::Static(got), Some(expected)) if *got != expected => verify_err!(
                loc.clone(),
                WindowOpVerifyErr::DimMismatch {
                    op: op.clone(),
                    what: what.to_string(),
                    got: *got,
                    expected,
                }
            ),
            _ => Ok(()),
        };

        // The output channels.
        let channels = match filter[0] {
            Dimension::Static(channels) => Some(channels),
            Dimension::Dynamic => None,
        };
        mismatch("result dimension 1", &result[1], channels)?;
        if let Some(channels) = channels
            && channels % params.group != 0
        {
            return verify_err!(
                loc,
                WindowOpVerifyErr::ChannelsNotDivisible {
                    op,
                    channels,
                    group: params.group,
                }
            );
        }
        // The input channels.
        let input_channels = match filter[1] {
            Dimension::Static(group_channels) => Some(group_channels * params.group),
            Dimension::Dynamic => None,
        };
        mismatch("input dimension 1", &input[1], input_channels)
    }
}

/// Return graph outputs from an ONNX function.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `outputs` | One operand for each graph output. |
#[pliron_op(
    name = "onnx.return",
    format = "operands(CharSpace(`,`))",
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
    verifier = "succ",
)]
pub struct ReturnOp;

impl ReturnOp {
    pub fn new(ctx: &mut Context, outputs: Vec<Value>) -> Self {
        Operation::new_op::<Self>(ctx, vec![], outputs, vec![], 0)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum BroadcastableBinaryOpVerifyErr {
    #[error("{0} is not a valid operand or result type for a binary broadcast operation")]
    UnsupportedType(String),
    #[error("The operand shapes {lhs} and {rhs} are not compatible")]
    IncompatibleShapes { lhs: String, rhs: String },
    #[error("The operands give the broadcast shape {expected}, but the result has the shape {got}")]
    ResultShapeMismatch { expected: String, got: String },
    #[error("The operand and result element types are different: {lhs}, {rhs} and {result}")]
    ElementTypeMismatch {
        lhs: String,
        rhs: String,
        result: String,
    },
}

/// Operations whose two operands use ONNX broadcasting and preserve their element type.
#[op_interface]
pub trait BroadcastableBinaryOpInterface: NOpdsInterface<2> + OneResultInterface {
    /// The left operand.
    fn lhs(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// The right operand.
    fn rhs(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    /// Check ONNX broadcast compatibility and matching operand/result element types.
    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let op = op_cast::<dyn BroadcastableBinaryOpInterface>(op)
            .expect("operation must implement BroadcastableBinaryOpInterface");
        let loc = op.loc(ctx);
        let (lhs_ty, rhs_ty) = {
            let op_ref = op.get_operation().deref(ctx);
            (
                op_ref.get_operand(0).get_type(ctx),
                op_ref.get_operand(1).get_type(ctx),
            )
        };
        let result_ty = op.result_type(ctx);

        let shape_of = |ty: TypeHandle| -> Result<Vec<Dimension>> {
            value_shape(ctx, ty).ok_or_else(|| {
                verify_error!(
                    loc.clone(),
                    BroadcastableBinaryOpVerifyErr::UnsupportedType(ty.disp(ctx).to_string())
                )
            })
        };
        let (lhs_shape, rhs_shape, result_shape) =
            (shape_of(lhs_ty)?, shape_of(rhs_ty)?, shape_of(result_ty)?);

        let broadcast = broadcast_shapes(&lhs_shape, &rhs_shape).ok_or_else(|| {
            verify_error!(
                loc.clone(),
                BroadcastableBinaryOpVerifyErr::IncompatibleShapes {
                    lhs: disp_shape(ctx, &lhs_shape),
                    rhs: disp_shape(ctx, &rhs_shape),
                }
            )
        })?;

        if !shapes_may_match(&broadcast, &result_shape) {
            return verify_err!(
                loc,
                BroadcastableBinaryOpVerifyErr::ResultShapeMismatch {
                    expected: disp_shape(ctx, &broadcast),
                    got: disp_shape(ctx, &result_shape),
                }
            );
        }

        let element_types = [lhs_ty, rhs_ty, result_ty].map(|ty| value_element_type(ctx, ty));
        if element_types[0] != element_types[1] || element_types[1] != element_types[2] {
            let disp = |ty: Option<TypeHandle>| {
                ty.map_or_else(|| "<none>".to_string(), |ty| ty.disp(ctx).to_string())
            };
            return verify_err!(
                loc,
                BroadcastableBinaryOpVerifyErr::ElementTypeMismatch {
                    lhs: disp(element_types[0]),
                    rhs: disp(element_types[1]),
                    result: disp(element_types[2]),
                }
            );
        }

        Ok(())
    }
}

fn disp_shape(ctx: &Context, shape: &[Dimension]) -> String {
    if shape.is_empty() {
        return "<scalar>".to_string();
    }
    shape
        .iter()
        .map(|dim| dim.disp(ctx).to_string())
        .collect::<Vec<_>>()
        .join("x")
}
