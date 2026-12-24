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
            AllOperandsOfType, AtLeastNOpdsInterface, IsTerminatorInterface, NOpdsInterface,
            NResultsInterface, OneOpdInterface, OneResultInterface, OperandNOfType, ResultNImplsTy,
            ResultNOfType, SameOperandsAndResultType, SameOperandsType, SameResultsType,
        },
        type_interfaces::FloatTypeInterface,
        types::{IntegerType, Signedness},
    },
    common_traits::Verify,
    context::Context,
    derive::{op_interface, op_interface_impl, pliron_attr, pliron_op},
    dict_key,
    irfmt::printers::{enclosed, iter_with_sep},
    location::Location,
    op::{Op, op_cast},
    operation::Operation,
    printable::{ListSeparator, Printable},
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
        type_interfaces::{Dimension, MultiDimensionalType, Shape, ShapedType},
    },
    tensor::{
        attributes::{CastSignednessAttr, ConvParamsAttr, PoolParamsAttr, WindowParamsAttr},
        ops::window_counts,
        types::{RankedTensorType, broadcast_shapes},
    },
};

use crate::onnx::types::{is_scalar_type, value_element_type, value_shape};

/// Define a tensor or scalar constant with a typed value attribute, from an ONNX constant
/// or initializer.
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

        // Check that the value attribute is present, and implements `TypedAttrInterface`.
        let Some(value) = self.get_attr_onnx_constant_value(ctx) else {
            return verify_err!(loc, ConstantOpVerifyErr::MissingValue);
        };
        let Some(typed_value) = attr_cast::<dyn TypedAttrInterface>(&**value) else {
            return verify_err!(
                loc,
                ConstantOpVerifyErr::ValueNotTyped(value.get_attr_id().to_string())
            );
        };

        // The type of the value must equal the result type.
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

        // The result type must equal the operand type.
        if operand_type != result_type {
            return verify_err!(
                loc,
                ReluOpVerifyErr::TypeMismatch {
                    operand: operand_type.disp(ctx).to_string(),
                    result: result_type.disp(ctx).to_string(),
                }
            );
        }

        // The operand must be a tensor or a scalar.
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

        // The operand must be a tensor or a scalar of a float type.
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

/// Elementwise Gauss error function, as defined by ONNX `Erf`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | Float type tensor or scalar. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | Gauss error function of each `input` element. |
#[pliron_op(
    name = "onnx.erf",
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
pub struct ErfOp;

/// Elementwise sine, as defined by ONNX `Sin`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | Float type tensor or scalar, in radians. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | Sine of each `input` element. |
#[pliron_op(
    name = "onnx.sin",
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
pub struct SinOp;

/// Elementwise cosine, as defined by ONNX `Cos`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | Float type tensor or scalar, in radians. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | Cosine of each `input` element. |
#[pliron_op(
    name = "onnx.cos",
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
pub struct CosOp;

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
    #[error(
        "The reduction gives the result shape <{expected}>, but the result has the shape <{got}>"
    )]
    ResultShapeMismatch { expected: Shape, got: Shape },
}

/// Compute the result shape when `input_shape` is reduced over `reduced_dims`.
///
/// Each dimension of `input_shape` that is in `reduced_dims` is set to 1 if `keepdims`
/// is set, and is removed otherwise.
pub fn onnx_reduced_shape(
    input_shape: &[Dimension],
    reduced_dims: &[usize],
    keepdims: bool,
) -> Shape {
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
        // Ensure that the reduced dims and `keepdims` attributes are present.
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

        // The reduced dims must be strictly increasing dimensions of the input.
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

        // The result's element type must equal the input's element type.
        verify_element_type(
            ctx,
            (&loc, "result"),
            op_ref.get_result(0),
            input_ty.element_type(),
        )?;

        // The result shape must be compatible with the reduced input shape.
        let expected = onnx_reduced_shape(input_ty.shape(), reduced_dims, keepdims);
        if !expected.is_compatible(result_ty.shape()) {
            return verify_err!(
                loc,
                ReduceOpVerifyErr::ResultShapeMismatch {
                    expected,
                    got: result_ty.shape().clone(),
                }
            );
        }
        Ok(())
    }
}

/// Maximum of the elements over `reduced_dims`, as defined by ONNX `ReduceMax`.
///
/// - Unsigned integers are compared as unsigned values.
/// - Signed and signless integers are compared as signed values.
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
        AllOperandsOfType<RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
    ],
)]
pub struct MatMulOp;

#[derive(Debug, thiserror::Error)]
pub enum MatMulOpVerifyErr {
    #[error("The operands of onnx.matmul must have rank 1 or more")]
    ScalarOperand,
    #[error("onnx.matmul cannot multiply the shapes <{lhs}> and <{rhs}>")]
    IncompatibleShapes { lhs: Shape, rhs: Shape },
    #[error(
        "The operands of onnx.matmul give the result shape <{expected}>, but the result has the shape <{got}>"
    )]
    ResultShapeMismatch { expected: Shape, got: Shape },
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

        // The operands must have rank 1 or more.
        if lhs_ty.rank() == 0 || rhs_ty.rank() == 0 {
            return verify_err!(loc, MatMulOpVerifyErr::ScalarOperand);
        }
        // The operand shapes must have a matrix product, with a shape compatible with the result
        // shape.
        let expected = matmul_shapes(lhs_ty.shape(), rhs_ty.shape())
            .ok_or_else(|| {
                verify_error!(
                    loc.clone(),
                    MatMulOpVerifyErr::IncompatibleShapes {
                        lhs: lhs_ty.shape().clone(),
                        rhs: rhs_ty.shape().clone(),
                    }
                )
            })?
            .result;
        if !expected.is_compatible(result_ty.shape()) {
            return verify_err!(
                loc,
                MatMulOpVerifyErr::ResultShapeMismatch {
                    expected,
                    got: result_ty.shape().clone(),
                }
            );
        }

        // The left and right operands and the result must all have the same element type.
        let element_type = lhs_ty.element_type();
        verify_element_type(ctx, (&loc, "right operand"), self.rhs(ctx), element_type)?;
        verify_element_type(ctx, (&loc, "result"), self.get_result(ctx), element_type)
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
    pub lhs_matrix: Shape,
    /// The `rhs` shape after the promotion of a vector to a `[K, 1]` matrix.
    pub rhs_matrix: Shape,
    /// The `lhs` matrix shape with the broadcast batch dimensions.
    pub lhs_batched: Shape,
    /// The `rhs` matrix shape with the broadcast batch dimensions.
    pub rhs_batched: Shape,
    /// The shape of the matrix product of `lhs_batched` and `rhs_batched`, `[..., M, N]`.
    /// [`Self::result`] removes `M` if `lhs` is a vector, and `N` if `rhs` is a vector.
    pub result_batched: Shape,
    /// The ONNX result shape.
    pub result: Shape,
}

/// Compute [MatMulShapes] of `lhs x rhs` for compatible shapes.
pub fn matmul_shapes(lhs: &[Dimension], rhs: &[Dimension]) -> Option<MatMulShapes> {
    if lhs.is_empty() || rhs.is_empty() {
        // Rank-0 operands are incompatible with anything.
        return None;
    }
    // Promote a vector `lhs` to a `[1, K]` matrix and a vector `rhs` to a `[K, 1]` matrix.
    let lhs_matrix = Shape::from(if lhs.len() == 1 {
        vec![Dimension::Static(1), lhs[0].clone()]
    } else {
        lhs.to_vec()
    });
    let rhs_matrix = Shape::from(if rhs.len() == 1 {
        vec![rhs[0].clone(), Dimension::Static(1)]
    } else {
        rhs.to_vec()
    });
    let (lhs_batch, lhs_mk) = lhs_matrix.split_at(lhs_matrix.rank() - 2);
    let (rhs_batch, rhs_kn) = rhs_matrix.split_at(rhs_matrix.rank() - 2);
    let (m, lhs_k) = (lhs_mk[0].clone(), lhs_mk[1].clone());
    let (rhs_k, n) = (rhs_kn[0].clone(), rhs_kn[1].clone());
    // The sizes of the two `K` dimensions must not conflict.
    if !lhs_k.is_compatible(&rhs_k) {
        return None;
    }
    let batch = broadcast_shapes(lhs_batch, rhs_batch)?;
    let batched = |rows: &Dimension, cols: &Dimension| -> Shape {
        batch.iter().chain([rows, cols]).cloned().collect()
    };

    // Add `M` only if `lhs` is not a vector, and `N` only if `rhs` is not a vector.
    let result = batch
        .iter()
        .chain((lhs.len() != 1).then_some(&m))
        .chain((rhs.len() != 1).then_some(&n))
        .cloned()
        .collect();
    Some(MatMulShapes {
        lhs_batched: batched(&m, &lhs_k),
        rhs_batched: batched(&rhs_k, &n),
        result_batched: batched(&m, &n),
        lhs_matrix,
        rhs_matrix,
        result,
    })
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

        // The operand and the result must be tensors or scalars of the same shape.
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

/// A dimension concatenated by [ConcatOp].
#[pliron_attr(name = "onnx.concat_dim", format = "$0", verifier = "succ")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConcatDimAttr(pub usize);

#[derive(Debug, thiserror::Error)]
pub enum ConcatOpVerifyErr {
    #[error("onnx.concat must have a concatenated dimension")]
    MissingDim,
    #[error("onnx.concat operands and result must have the same element type")]
    ElementTypeMismatch,
    #[error("onnx.concat cannot concatenate the shapes {shapes:?} along dimension {concat_dim}")]
    InvalidShapes {
        shapes: Vec<String>,
        concat_dim: usize,
    },
    #[error(
        "onnx.concat gives the result shape <{expected}>, but the result has the shape <{got}>"
    )]
    ResultShapeMismatch { expected: Shape, got: Shape },
}

/// Concatenation of one or more tensors along `concat_dim`,
/// as defined by ONNX `Concat`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `inputs` | Ranked tensors of equal shapes, except for `concat_dim`. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The concatenated tensor with [concat_shape]. |
#[pliron_op(
    name = "onnx.concat",
    format = "operands(CharSpace(`,`)) ` dim ` attr($onnx_concat_dim, $ConcatDimAttr) ` : ` type($0)",
    interfaces = [
        AtLeastNOpdsInterface<1>,
        AllOperandsOfType<RankedTensorType>,
        OneResultInterface,
        ResultNOfType<0, RankedTensorType>,
    ],
    attributes = (onnx_concat_dim: ConcatDimAttr),
)]
pub struct ConcatOp;

impl ConcatOp {
    /// Create a new [ConcatOp].
    pub fn new(
        ctx: &mut Context,
        inputs: Vec<Value>,
        concat_dim: usize,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], inputs, vec![], 0);
        op.set_attr_onnx_concat_dim(ctx, ConcatDimAttr(concat_dim));
        op
    }

    /// Get the tensors being concatenated.
    pub fn inputs(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().collect()
    }

    /// Get the concatenated dimension.
    pub fn concat_dim(&self, ctx: &Context) -> usize {
        self.get_attr_onnx_concat_dim(ctx)
            .expect("onnx.concat must have a concatenated dimension")
            .0
    }
}

impl Verify for ConcatOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);

        // Check that the concatenated dimension attribute is present.
        let Some(ConcatDimAttr(concat_dim)) = self.get_attr_onnx_concat_dim(ctx).map(|dim| *dim)
        else {
            return verify_err!(loc, ConcatOpVerifyErr::MissingDim);
        };

        // The element type of each input must equal the result's element type.
        let result_ty = self.result_type(ctx);
        let input_tys: Vec<_> = self
            .inputs(ctx)
            .iter()
            .map(|input| input.get_type(ctx))
            .collect();
        if input_tys
            .iter()
            .any(|ty| value_element_type(ctx, *ty) != value_element_type(ctx, result_ty))
        {
            return verify_err!(loc, ConcatOpVerifyErr::ElementTypeMismatch);
        }

        // The inputs must be concatenable along `concat_dim`, to a shape compatible with the
        // result shape.
        let shapes: Vec<_> = input_tys
            .iter()
            .map(|ty| value_shape(ctx, *ty).expect("onnx.concat operands must be ranked"))
            .collect();
        let Some(expected) = concat_shape(&shapes, concat_dim) else {
            let shapes = shapes.iter().map(Shape::to_string).collect();
            return verify_err!(loc, ConcatOpVerifyErr::InvalidShapes { shapes, concat_dim });
        };
        let result = value_shape(ctx, result_ty).expect("onnx.concat result must be ranked");
        if !expected.is_compatible(&result) {
            return verify_err!(
                loc,
                ConcatOpVerifyErr::ResultShapeMismatch {
                    expected,
                    got: result,
                }
            );
        }
        Ok(())
    }
}

/// Compute the shape of the concatenation of tensors with `shapes` along `concat_dim`.
///
/// - `concat_dim` sizes are summed (or left [Dimension::Dynamic]).
/// - Non-`concat_dim` sizes are [Dimension::merge]d.
///
/// Returns `None` on unequal ranks or [incompatible](Dimension::is_compatible)
/// non-`concat_dim` dimensions.
pub fn concat_shape(shapes: &[Shape], concat_dim: usize) -> Option<Shape> {
    let (first, rest) = shapes.split_first()?;
    if concat_dim >= first.rank() {
        return None;
    }
    let mut result = first.clone();
    for shape in rest {
        if shape.rank() != result.rank() {
            return None;
        }
        for (dim, (result, size)) in result.iter_mut().zip(shape).enumerate() {
            *result = if dim != concat_dim {
                result.merge(size)?
            } else if let (Dimension::Static(r), Dimension::Static(s)) = (&*result, size) {
                Dimension::Static(r + s)
            } else {
                Dimension::Dynamic
            };
        }
    }
    Some(result)
}

/// Data dimension indexed by a [GatherOp].
#[pliron_attr(name = "onnx.gather_dim", format = "$0", verifier = "succ")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GatherDimAttr(pub usize);

#[derive(Debug, thiserror::Error)]
pub enum GatherOpVerifyErr {
    #[error("onnx.gather must have an indexed dimension")]
    MissingDim,
    #[error("onnx.gather indices must be signless i32 or i64 integers, but found {0}")]
    InvalidIndices(String),
    #[error("onnx.gather data and result must have the same element type")]
    ElementTypeMismatch,
    #[error("onnx.gather cannot index dimension {gather_dim} of data with the shape {data}")]
    InvalidDim { data: Shape, gather_dim: usize },
    #[error("onnx.gather gives the result shape {expected}, but the result has the shape {got}")]
    ResultShapeMismatch { expected: Shape, got: Shape },
}

/// Select slices of `data` by `indices` along `gather_dim`, as defined by ONNX `Gather`.
///
/// ```text
/// result[i..., j..., k...] = data[i..., indices[j...], k...]
/// ```
///
/// where `i...` are the indices of the dimensions before `gather_dim`,
/// and `k...` are those of the dimensions after it.
///
/// A negative index is relative to the end of `gather_dim`.
/// An index outside of `[-d, d - 1]`, where `d` is the size of `gather_dim`,
/// is undefined behavior.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `data` | Tensor with rank >= 1. |
/// | `indices` | Ranked tensor or scalar of signless i32 or i64 integers. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The selected slices, with [gather_shape]. |
#[pliron_op(
    name = "onnx.gather",
    format = "$0 `, ` $1 ` dim ` attr($onnx_gather_dim, $GatherDimAttr) ` : ` type($0)",
    interfaces = [
        NOpdsInterface<2>,
        OneResultInterface,
        OperandNOfType<0, RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
    ],
    attributes = (onnx_gather_dim: GatherDimAttr),
)]
pub struct GatherOp;

impl GatherOp {
    /// Create a new [GatherOp].
    pub fn new(
        ctx: &mut Context,
        data: Value,
        indices: Value,
        gather_dim: usize,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let op = Operation::new_op::<Self>(
            ctx,
            vec![result_type.into()],
            vec![data, indices],
            vec![],
            0,
        );
        op.set_attr_onnx_gather_dim(ctx, GatherDimAttr(gather_dim));
        op
    }

    /// Get the tensor being indexed.
    pub fn data(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the indices.
    pub fn indices(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    /// Get the indexed dimension of the data.
    pub fn gather_dim(&self, ctx: &Context) -> usize {
        self.get_attr_onnx_gather_dim(ctx)
            .expect("onnx.gather must have an indexed dimension")
            .0
    }
}

impl Verify for GatherOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);

        // Check that the indexed dimension attribute is present.
        let Some(GatherDimAttr(gather_dim)) = self.get_attr_onnx_gather_dim(ctx).map(|dim| *dim)
        else {
            return verify_err!(loc, GatherOpVerifyErr::MissingDim);
        };

        // The indices must be signless i32 or i64 integers.
        let indices_ty = self.indices(ctx).get_type(ctx);
        let has_valid_indices = value_element_type(ctx, indices_ty).is_some_and(|ty| {
            ty.deref(ctx)
                .downcast_ref::<IntegerType>()
                .is_some_and(|ty| ty.is_signless() && matches!(ty.width(), 32 | 64))
        });
        if !has_valid_indices {
            return verify_err!(
                loc,
                GatherOpVerifyErr::InvalidIndices(indices_ty.disp(ctx).to_string())
            );
        }

        // The result's element type must equal the data's element type.
        let data_ty = self.data(ctx).get_type(ctx);
        let result_ty = self.result_type(ctx);
        if value_element_type(ctx, data_ty) != value_element_type(ctx, result_ty) {
            return verify_err!(loc, GatherOpVerifyErr::ElementTypeMismatch);
        }

        // The data must have the indexed dimension, and the result shape must be compatible with
        // the gathered shape.
        let data = value_shape(ctx, data_ty).expect("onnx.gather data must be ranked");
        let indices = value_shape(ctx, indices_ty).expect("the indices have an element type");
        let Some(expected) = gather_shape(&data, &indices, gather_dim) else {
            return verify_err!(loc, GatherOpVerifyErr::InvalidDim { data, gather_dim });
        };
        let got = value_shape(ctx, result_ty).expect("onnx.gather result must be ranked");
        if !expected.is_compatible(&got) {
            return verify_err!(
                loc,
                GatherOpVerifyErr::ResultShapeMismatch { expected, got }
            );
        }
        Ok(())
    }
}

/// Compute the result shape of a [GatherOp]:
/// `data_shape`'s `gather_dim` is replaced by `indices_shape`.
///
/// Returns `None` if `gather_dim` is invalid for `data_shape`.
pub fn gather_shape(data_shape: &Shape, indices_shape: &Shape, gather_dim: usize) -> Option<Shape> {
    if gather_dim >= data_shape.rank() {
        return None;
    }
    let (outer, inner) = (&data_shape[..gather_dim], &data_shape[gather_dim + 1..]);
    Some(
        outer
            .iter()
            .chain(indices_shape)
            .chain(inner)
            .cloned()
            .collect(),
    )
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
        got: Dimension,
        expected: Dimension,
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

        // The input and the result must be tensors or scalars.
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

        // The input must have rank 3 or more.
        if input_shape.rank() < 3 {
            return verify_err!(
                loc,
                WindowOpVerifyErr::RankTooSmall {
                    op: op_name,
                    operand: "input",
                    ty: input_ty.disp(ctx).to_string(),
                }
            );
        }

        // The result's rank must equal the input's rank.
        if result_shape.rank() != input_shape.rank() {
            return verify_err!(
                loc,
                WindowOpVerifyErr::RankMismatch {
                    op: op_name,
                    operand: "result",
                    rank: result_shape.rank(),
                    input_rank: input_shape.rank(),
                }
            );
        }

        // The result's element type must equal the input's element type.
        if value_element_type(ctx, input_ty) != value_element_type(ctx, result_ty) {
            return verify_err!(loc, WindowOpVerifyErr::ElementTypeMismatch { op: op_name });
        }

        // Check that the window parameters and padding attributes are present.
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
        // The window shape of the op must be valid.
        op.verify_window_shape(ctx)?;

        // Each window parameter must have one element per spatial dimension.
        // Strides, dilations and window sizes must not be 0.
        let window_shape = op.window_shape(ctx);
        let spatial_rank = input_shape.rank() - 2;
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

        // The result's batch size must be compatible with the input's batch size.
        let (got, expected) = (&result_shape[0], &input_shape[0]);
        if !got.is_compatible(expected) {
            return verify_err!(
                loc,
                WindowOpVerifyErr::DimMismatch {
                    op: op_name,
                    what: "result dimension 0".to_string(),
                    got: got.clone(),
                    expected: expected.clone(),
                }
            );
        }

        // Each spatial dimension size of the result must equal the window count of the padded
        // input dimension.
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
        for (dim, (got, expected)) in result_shape[2..].iter().zip(&expected).enumerate() {
            if !got.is_compatible(expected) {
                return verify_err!(
                    loc,
                    WindowOpVerifyErr::DimMismatch {
                        op: op_name,
                        what: format!("result dimension {}", dim + 2),
                        got: got.clone(),
                        expected: expected.clone(),
                    }
                );
            }
        }
        Ok(())
    }
}

dict_key!(
    /// Attribute key for the [PoolParamsAttr] of a [PoolOpInterface] op.
    ATTR_KEY_POOL_PARAMS,
    "onnx_pool_params"
);

/// [Window ops](WindowOpInterface) that pool each channel of the input separately.
///
/// - `input` shape: `[N, C, x...]`.
/// - result shape: `[N, C, y...]`.
///
/// ### Attribute(s):
/// | Name | Static Name Identifier | Type |
/// |------|------------------------| -----|
/// | onnx_pool_params | [ATTR_KEY_POOL_PARAMS] | [PoolParamsAttr] |
#[op_interface]
pub trait PoolOpInterface: WindowOpInterface {
    /// Get the pooling parameters.
    fn pool_params(&self, ctx: &Context) -> PoolParamsAttr {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<PoolParamsAttr>(&ATTR_KEY_POOL_PARAMS)
            .expect("A pooling op must have pooling parameters")
            .clone()
    }

    /// Set the pooling parameters.
    fn set_pool_params(&self, ctx: &Context, params: PoolParamsAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_POOL_PARAMS.clone(), params);
    }

    /// [WindowOpInterface::window_shape] of a pooling op.
    fn pool_window_shape(&self, ctx: &Context) -> Vec<Dimension> {
        self.pool_params(ctx)
            .window
            .into_iter()
            .map(Dimension::Static)
            .collect()
    }

    /// [WindowOpInterface::verify_window_shape] of a pooling op.
    fn verify_pool_params(&self, ctx: &Context) -> Result<()> {
        let op_ref = self.get_operation().deref(ctx);
        if op_ref
            .attributes
            .get::<PoolParamsAttr>(&ATTR_KEY_POOL_PARAMS)
            .is_none()
        {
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

    // Check that the number of channels is preserved.
    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let loc = op.loc(ctx);
        let op_name = op.get_opid().to_string();
        let op = op_cast::<dyn PoolOpInterface>(op)
            .expect("Operation does not implement PoolOpInterface");
        let input_shape = value_shape(ctx, op.input(ctx).get_type(ctx))
            .expect("WindowOpInterface ensures a ranked input");
        let result_shape = value_shape(ctx, op.result_type(ctx))
            .expect("WindowOpInterface ensures a ranked result");
        let (got, expected) = (&result_shape[1], &input_shape[1]);
        if !got.is_compatible(expected) {
            return verify_err!(
                loc,
                WindowOpVerifyErr::DimMismatch {
                    op: op_name,
                    what: "result dimension 1".to_string(),
                    got: got.clone(),
                    expected: expected.clone(),
                }
            );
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
        PoolOpInterface,
    ],
    verifier = "succ",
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
        op.set_pool_params(ctx, pool_params);
        op.set_window(ctx, window_params, pads);
        op
    }
}

#[op_interface_impl]
impl WindowOpInterface for MaxPoolOp {
    fn verify_window_shape(&self, ctx: &Context) -> Result<()> {
        self.verify_pool_params(ctx)
    }

    fn window_shape(&self, ctx: &Context) -> Vec<Dimension> {
        self.pool_window_shape(ctx)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AveragePoolOpVerifyErr {
    #[error("onnx.average_pool needs a float element type, but found {0}")]
    NotFloat(String),
    #[error("onnx.average_pool must have counted pads")]
    MissingCountedPads,
    #[error("onnx.average_pool counted pads must be part of its pads")]
    InvalidCountedPads,
}

/// Average pooling over the padded spatial dimensions of the input, as defined by ONNX
/// `AveragePool`.
///
/// Each result element is computed as `sum / count`, where
/// - `sum` is the sum of the input elements in its window.
/// - `count` is the number of input elements and `counted_pads` elements in its window.
///
/// `pads` is the sum of:
/// - The `pads` of the ONNX node.
/// - Extra end padding, if the ONNX node sets `ceil_mode`.
///   Because `ceil_mode` rounds the number of windows up,
///   this extra padding is necessary to make the last window fit.
///
/// `counted_pads` is defined as:
/// ```text
///   If the ONNX node sets `count_include_pad`:
///     `pads` of the ONNX node, without extra end padding.
///   Else:
///     all zeros.
/// ```
///
/// Input and result shapes:
/// - input: `[N, C, x...]`.
/// - result: `[N, C, y...]`.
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
/// | `input` | A float tensor. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The average of each window. |
#[pliron_op(
    name = "onnx.average_pool",
    format = "$0 ` ` attr($onnx_pool_params, $PoolParamsAttr) ` ` attr($onnx_window_params, $WindowParamsAttr) ` pads ` attr($onnx_pads, $PadsAttr) ` counted_pads ` attr($onnx_counted_pads, $PadsAttr) ` : ` type($0)",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        OperandNOfType<0, RankedTensorType>,
        PoolOpInterface,
    ],
    attributes = (onnx_counted_pads: PadsAttr),
)]
pub struct AveragePoolOp;

impl AveragePoolOp {
    /// Create a new [AveragePoolOp].
    pub fn new(
        ctx: &mut Context,
        input: Value,
        (pool_params, window_params, pads): (PoolParamsAttr, WindowParamsAttr, PadsAttr),
        counted_pads: PadsAttr,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], vec![input], vec![], 0);
        op.set_pool_params(ctx, pool_params);
        op.set_attr_onnx_counted_pads(ctx, counted_pads);
        op.set_window(ctx, window_params, pads);
        op
    }

    /// For each spatial dimension, get the `count` of each window along that dimension.
    ///
    /// The `count` of a full window is the product of its counts along all spatial dimensions.
    ///
    /// Returns `None` if a count depends on a dynamic size.
    pub fn window_element_counts(&self, ctx: &Context) -> Option<Vec<Vec<usize>>> {
        let shape_of = |ty| value_shape(ctx, ty).expect("WindowOpInterface ensures ranked tensors");
        let input_shape = shape_of(self.input(ctx).get_type(ctx));
        let result_shape = shape_of(self.result_type(ctx));
        let PoolParamsAttr { window } = self.pool_params(ctx);
        let WindowParamsAttr { strides, dilations } = self.window_params(ctx);
        let pads = self.pads(ctx);
        let counted = self
            .get_attr_onnx_counted_pads(ctx)
            .expect("onnx.average_pool must have counted pads");
        (0..window.len())
            .map(|i| {
                let Dimension::Static(num_windows) = result_shape[i + 2] else {
                    return None;
                };
                if counted.begin[i] == pads.begin[i] && counted.end[i] == pads.end[i] {
                    return Some(vec![window[i]; num_windows]);
                }
                let Dimension::Static(input_size) = input_shape[i + 2] else {
                    return None;
                };
                // Positions in the padded input.
                let counted_range =
                    pads.begin[i] - counted.begin[i]..pads.begin[i] + input_size + counted.end[i];
                let counts = (0..num_windows).map(|o| {
                    (0..window[i])
                        .filter(|t| counted_range.contains(&(o * strides[i] + t * dilations[i])))
                        .count()
                });
                Some(counts.collect())
            })
            .collect()
    }
}

#[op_interface_impl]
impl WindowOpInterface for AveragePoolOp {
    fn verify_window_shape(&self, ctx: &Context) -> Result<()> {
        self.verify_pool_params(ctx)
    }

    fn window_shape(&self, ctx: &Context) -> Vec<Dimension> {
        self.pool_window_shape(ctx)
    }
}

impl Verify for AveragePoolOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);

        // The input must have float elements.
        let input_ty = self.input(ctx).get_type(ctx);
        let is_float = value_element_type(ctx, input_ty)
            .is_some_and(|ty| type_impls::<dyn FloatTypeInterface>(&*ty.deref(ctx)));
        if !is_float {
            return verify_err!(
                loc,
                AveragePoolOpVerifyErr::NotFloat(input_ty.disp(ctx).to_string())
            );
        }

        // Check that the counted pads attribute is present, and that each counted pad is at most
        // the matching pad.
        let Some(counted) = self.get_attr_onnx_counted_pads(ctx) else {
            return verify_err!(loc, AveragePoolOpVerifyErr::MissingCountedPads);
        };
        let pads = self.pads(ctx);
        let is_part = |counted: &[usize], pads: &[usize]| {
            counted.len() == pads.len() && counted.iter().zip(pads).all(|(c, p)| c <= p)
        };
        if !is_part(&counted.begin, &pads.begin) || !is_part(&counted.end, &pads.end) {
            return verify_err!(loc, AveragePoolOpVerifyErr::InvalidCountedPads);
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
}

#[op_interface_impl]
impl WindowOpInterface for ConvOp {
    fn verify_window_shape(&self, ctx: &Context) -> Result<()> {
        // The filter's rank must equal the input's rank.
        let input_rank = value_shape(ctx, self.input(ctx).get_type(ctx)).map_or(0, |s| s.rank());
        let filter_rank = value_shape(ctx, self.filter(ctx).get_type(ctx)).map_or(0, |s| s.rank());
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
        // Check that the convolution parameters attribute is present, with a group of 1 or more.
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

        // The filter's element type must equal the input's element type.
        let filter_ty = self.filter(ctx).get_type(ctx);
        let input_ty = self.input(ctx).get_type(ctx);
        if value_element_type(ctx, filter_ty) != value_element_type(ctx, input_ty) {
            return verify_err!(loc, WindowOpVerifyErr::ElementTypeMismatch { op });
        }
        let filter = value_shape(ctx, filter_ty).expect("onnx.conv filter must be ranked");
        let input = value_shape(ctx, input_ty).expect("WindowOpInterface ensures a ranked input");
        let result = value_shape(ctx, self.result_type(ctx))
            .expect("WindowOpInterface ensures a ranked result");
        let check_dim = |what: &str, got: &Dimension, expected: &Dimension| {
            if !got.is_compatible(expected) {
                return verify_err!(
                    loc.clone(),
                    WindowOpVerifyErr::DimMismatch {
                        op: op.clone(),
                        what: what.to_string(),
                        got: got.clone(),
                        expected: expected.clone(),
                    }
                );
            }
            Ok(())
        };

        // The result's channel count must be compatible with the filter's output channel count.
        check_dim("result dimension 1", &result[1], &filter[0])?;

        // The filter's output channel count must be a multiple of the group.
        if let Dimension::Static(channels) = filter[0]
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

        // The input's channel count must be compatible with `filter[1] * group`, where
        // `filter[1]` is the filter's input channel count per group.
        let input_channels = match filter[1] {
            Dimension::Static(group_channels) => Dimension::Static(group_channels * params.group),
            Dimension::Dynamic => Dimension::Dynamic,
        };
        check_dim("input dimension 1", &input[1], &input_channels)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum BroadcastVerifyErr {
    #[error("{0} is not a valid operand or result type for an elementwise operation")]
    UnsupportedType(String),
    #[error("The operand shapes {0} cannot be broadcast")]
    IncompatibleShapes(String),
    #[error(
        "The operands give the broadcast shape <{expected}>, but the result has the shape <{got}>"
    )]
    ResultShapeMismatch { expected: Shape, got: Shape },
    #[error("The result is a scalar, so the operands must be scalars, but one has the type {0}")]
    TensorOperandOfScalar(String),
}

#[derive(Debug, thiserror::Error)]
pub enum ElementTypeVerifyErr {
    #[error("The {what} must have the element type {expected}, but it has {got}")]
    Mismatch {
        what: String,
        expected: String,
        got: String,
    },
}

/// Check that `op`'s
/// - operands and result are tensors or scalars
/// - result is a scalar only when all its operands are scalars
/// - result shape is [compatible](Shape::is_compatible) with the broadcast shape of its
///   operands.
fn verify_broadcast(op: &dyn Op, ctx: &Context) -> Result<()> {
    let loc = op.loc(ctx);
    let op_ref = op.get_operation().deref(ctx);
    // The operands and the result must be tensors or scalars.
    let shape_of = |value: Value| -> Result<Shape> {
        let ty = value.get_type(ctx);
        value_shape(ctx, ty).ok_or_else(|| {
            verify_error!(
                loc.clone(),
                BroadcastVerifyErr::UnsupportedType(ty.disp(ctx).to_string())
            )
        })
    };
    let operand_shapes = op_ref
        .operands()
        .map(shape_of)
        .collect::<Result<Vec<_>>>()?;
    let result = op_ref.get_result(0);
    let result_shape = shape_of(result)?;

    // The result must be a scalar only when all the operands are scalars.
    let is_tensor = |value: Value| {
        TypedHandle::<RankedTensorType>::from_handle(value.get_type(ctx), ctx).is_ok()
    };
    if !is_tensor(result)
        && let Some(tensor) = op_ref.operands().find(|&operand| is_tensor(operand))
    {
        return verify_err!(
            loc,
            BroadcastVerifyErr::TensorOperandOfScalar(tensor.get_type(ctx).disp(ctx).to_string())
        );
    }

    // The result shape must be compatible with the broadcast shape of the operands.
    let broadcast = operand_shapes
        .iter()
        .try_fold(Shape::default(), |shape, operand| {
            broadcast_shapes(&shape, operand)
        })
        .ok_or_else(|| {
            let shapes = iter_with_sep(
                operand_shapes.iter().map(|shape| enclosed("<", ">", shape)),
                ListSeparator::CharSpace(','),
            )
            .disp(ctx)
            .to_string();
            verify_error!(loc.clone(), BroadcastVerifyErr::IncompatibleShapes(shapes))
        })?;
    if !broadcast.is_compatible(&result_shape) {
        return verify_err!(
            loc,
            BroadcastVerifyErr::ResultShapeMismatch {
                expected: broadcast,
                got: result_shape,
            }
        );
    }
    Ok(())
}

/// Check that `value`'s element type is `expected`.
fn verify_element_type(
    ctx: &Context,
    (loc, what): (&Location, &str),
    value: Value,
    expected: TypeHandle,
) -> Result<()> {
    let got = value_element_type(ctx, value.get_type(ctx));
    if got != Some(expected) {
        return verify_err!(
            loc.clone(),
            ElementTypeVerifyErr::Mismatch {
                what: what.to_string(),
                expected: expected.disp(ctx).to_string(),
                got: value.get_type(ctx).disp(ctx).to_string(),
            }
        );
    }
    Ok(())
}

/// Elementwise comparisons with ONNX broadcasting.
#[op_interface]
pub trait CompareOpInterface: NOpdsInterface<2> + OneResultInterface {
    /// Create a new comparison of `lhs` and `rhs`.
    ///
    /// `result_type` must be
    /// - an `i1` scalar, if both operands are scalars, or
    /// - a [RankedTensorType] of `i1`s, otherwise.
    fn new(ctx: &mut Context, lhs: Value, rhs: Value, result_type: TypeHandle) -> Self
    where
        Self: Sized,
    {
        Operation::new_op::<Self>(ctx, vec![result_type], vec![lhs, rhs], vec![], 0)
    }

    /// The left operand.
    fn lhs(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// The right operand.
    fn rhs(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    /// Check the broadcast, operand element type equality and result element type.
    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        // Verify broadcast of operand and result shapes.
        verify_broadcast(op, ctx)?;
        let loc = op.loc(ctx);

        // The right operand's element type must equal the left operand's element type.
        let op_ref = op.get_operation().deref(ctx);
        let (lhs, rhs) = (op_ref.get_operand(0), op_ref.get_operand(1));
        let lhs_type = value_element_type(ctx, lhs.get_type(ctx))
            .expect("verify_broadcast checks that the operands have element types");
        verify_element_type(ctx, (&loc, "right operand"), rhs, lhs_type)?;

        // The result must have `i1` elements.
        verify_element_type(
            ctx,
            (&loc, "result"),
            op_ref.get_result(0),
            IntegerType::get(ctx, 1, Signedness::Signless).into(),
        )
    }
}

/// Elementwise equality with ONNX broadcasting, as defined by ONNX `Equal`.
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
/// | `result` | `lhs == rhs` as `i1` elements. |
#[pliron_op(
    name = "onnx.equal",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [NOpdsInterface<2>, OneResultInterface, CompareOpInterface],
    verifier = "succ",
)]
pub struct EqualOp;

/// Elementwise `lhs > rhs` with ONNX broadcasting, as defined by ONNX `Greater`.
///
/// Integers are compared as signed values.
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
/// | `result` | `lhs > rhs` as `i1` elements. |
#[pliron_op(
    name = "onnx.greater",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [NOpdsInterface<2>, OneResultInterface, CompareOpInterface],
    verifier = "succ",
)]
pub struct GreaterOp;

/// Elementwise selection with ONNX broadcasting, as defined by ONNX `Where`.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `condition` | Tensor or scalar of `i1` elements. |
/// | `on_true` | Tensor or scalar. |
/// | `on_false` | Tensor or scalar. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | Elements from `on_true` or `on_false`, selected by `condition`. |
#[pliron_op(
    name = "onnx.where",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [NOpdsInterface<3>, OneResultInterface],
)]
pub struct WhereOp;

impl WhereOp {
    /// Create a new [WhereOp]: elementwise selection from two operands.
    pub fn new(
        ctx: &mut Context,
        condition: Value,
        on_true: Value,
        on_false: Value,
        result_type: TypeHandle,
    ) -> Self {
        Operation::new_op::<Self>(
            ctx,
            vec![result_type],
            vec![condition, on_true, on_false],
            vec![],
            0,
        )
    }

    /// Get the `condition` operand.
    pub fn condition(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the `on_true` operand, whose elements at `true` positions of `condition` are selected.
    pub fn on_true(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    /// Get the `on_false` operand, whose elements at `false` positions of `condition` are
    /// selected.
    pub fn on_false(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(2)
    }
}

impl Verify for WhereOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        // Verify broadcast of operand and result shapes.
        verify_broadcast(self, ctx)?;

        // The condition must have `i1` elements.
        let loc = self.loc(ctx);
        let condition = self.condition(ctx);
        verify_element_type(
            ctx,
            (&loc, "condition"),
            condition,
            IntegerType::get(ctx, 1, Signedness::Signless).into(),
        )?;

        // The element types of the true and false operands must equal the result's element type.
        let element_type = value_element_type(ctx, self.result_type(ctx))
            .expect("verify_broadcast checks that the result has an element type");
        verify_element_type(ctx, (&loc, "true operand"), self.on_true(ctx), element_type)?;
        verify_element_type(
            ctx,
            (&loc, "false operand"),
            self.on_false(ctx),
            element_type,
        )
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RangeOpVerifyErr {
    #[error("onnx.range must have a result of rank 1, but it has the type {0}")]
    ResultNotRank1(String),
    #[error("onnx.range must have integer elements, but it has {0}")]
    NotInteger(String),
    #[error("The {what} of onnx.range must be a scalar, but it has the type {ty}")]
    NotScalar { what: &'static str, ty: String },
    #[error("onnx.range needs one size operand for a dynamic result, and none for a static one")]
    SizeOperand,
}

/// Generate a rank 1 tensor with the element at position `i` being `start + i * delta`,
/// as defined by ONNX `Range`.
///
/// The number of elements is
/// - the static size of the result, or
/// - the `size` operand, when the result has a dynamic size.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `start` | The first element, an integer scalar. |
/// | `delta` | The difference between consecutive elements. |
/// | `size` | The number of elements (only when the result is dynamic). |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | A rank 1 tensor. |
#[pliron_op(
    name = "onnx.range",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        AtLeastNOpdsInterface<2>,
        OneResultInterface,
        ResultNOfType<0, RankedTensorType>,
    ],
)]
pub struct RangeOp;

impl RangeOp {
    /// Create a new [RangeOp].
    ///
    /// `size` must be given exactly when `result_type` has a dynamic dimension size.
    pub fn new(
        ctx: &mut Context,
        start: Value,
        delta: Value,
        size: Option<Value>,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let mut operands = vec![start, delta];
        operands.extend(size);
        Operation::new_op::<Self>(ctx, vec![result_type.into()], operands, vec![], 0)
    }

    /// Get the first element.
    pub fn start(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the difference between consecutive elements.
    pub fn delta(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    /// Get the number of elements of a dynamic result.
    pub fn size(&self, ctx: &Context) -> Option<Value> {
        self.get_operation().deref(ctx).operands().nth(2)
    }
}

impl Verify for RangeOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);

        // The result must be a rank 1 tensor.
        let result_ty = self.result_type(ctx);
        let Some(shape) = value_shape(ctx, result_ty).filter(|shape| shape.rank() == 1) else {
            return verify_err!(
                loc,
                RangeOpVerifyErr::ResultNotRank1(result_ty.disp(ctx).to_string())
            );
        };

        // Its elements must be integers.
        let element_type =
            value_element_type(ctx, result_ty).expect("a ranked tensor result has an element type");
        if !element_type.deref(ctx).is::<IntegerType>() {
            return verify_err!(
                loc,
                RangeOpVerifyErr::NotInteger(element_type.disp(ctx).to_string())
            );
        }

        // `start` and `delta` must be scalars of the result's element type.
        for (what, value) in [("start", self.start(ctx)), ("delta", self.delta(ctx))] {
            let ty = value.get_type(ctx);
            if !is_scalar_type(&*ty.deref(ctx)) {
                return verify_err!(
                    loc,
                    RangeOpVerifyErr::NotScalar {
                        what,
                        ty: ty.disp(ctx).to_string(),
                    }
                );
            }
            verify_element_type(ctx, (&loc, what), value, element_type)?;
        }

        // A `size` operand must be present exactly when the result size is dynamic.
        let is_dynamic = matches!(shape[0], Dimension::Dynamic);
        let num_operands = self.get_operation().deref(ctx).get_num_operands();
        if num_operands != 2 + usize::from(is_dynamic) {
            return verify_err!(loc, RangeOpVerifyErr::SizeOperand);
        }
        Ok(())
    }
}

/// Diagonal offset of a [TriluOp].
#[pliron_attr(name = "onnx.trilu_diagonal", format = "$0", verifier = "succ")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TriluDiagonalAttr(pub i64);

#[derive(Debug, thiserror::Error)]
pub enum TriluOpVerifyErr {
    #[error("onnx.trilu must have upper and diagonal attributes")]
    MissingAttr,
    #[error("onnx.trilu needs an input of rank 2 or more, but it has the shape <{0}>")]
    RankTooLow(Shape),
}

/// Zero out one side of a diagonal of each matrix `input[b..., :, :]`, as defined by
/// ONNX `Trilu`.
///
/// Element `input[b..., row, col]` is retained if `col - row >= diagonal && upper` or
/// `col - row <= diagonal && !upper`. It is zeroed otherwise.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `input` | Tensor with rank >= 2. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The triangular part, with the type of `input`. |
#[pliron_op(
    name = "onnx.trilu",
    format = "$0 ` upper=` attr($onnx_trilu_upper, $BoolAttr) ` diagonal=` attr($onnx_trilu_diagonal, $TriluDiagonalAttr) ` : ` type($0)",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        SameOperandsType,
        SameResultsType,
        SameOperandsAndResultType,
        OperandNOfType<0, RankedTensorType>,
    ],
    attributes = (onnx_trilu_upper: BoolAttr, onnx_trilu_diagonal: TriluDiagonalAttr),
)]
pub struct TriluOp;

impl TriluOp {
    /// Create a new [TriluOp]. The result type is set to `input`'s type.
    pub fn new(ctx: &mut Context, input: Value, upper: bool, diagonal: i64) -> Self {
        let result_type = input.get_type(ctx);
        let op = Operation::new_op::<Self>(ctx, vec![result_type], vec![input], vec![], 0);
        op.set_attr_onnx_trilu_upper(ctx, BoolAttr::new(upper));
        op.set_attr_onnx_trilu_diagonal(ctx, TriluDiagonalAttr(diagonal));
        op
    }

    /// Is the upper triangle retained (i.e., the lower triangle zeroed)?
    pub fn upper(&self, ctx: &Context) -> bool {
        self.get_attr_onnx_trilu_upper(ctx)
            .expect("onnx.trilu must have an upper attribute")
            .clone()
            .into()
    }

    /// Get the diagonal offset.
    pub fn diagonal(&self, ctx: &Context) -> i64 {
        self.get_attr_onnx_trilu_diagonal(ctx)
            .expect("onnx.trilu must have a diagonal attribute")
            .0
    }
}

impl Verify for TriluOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);

        // Check that the upper and diagonal attributes are present.
        if self.get_attr_onnx_trilu_upper(ctx).is_none()
            || self.get_attr_onnx_trilu_diagonal(ctx).is_none()
        {
            return verify_err!(loc, TriluOpVerifyErr::MissingAttr);
        }

        // Check that input's rank >= 2.
        let shape = value_shape(ctx, self.get_operand(ctx).get_type(ctx))
            .expect("the input is a ranked tensor");
        if shape.rank() < 2 {
            return verify_err!(loc, TriluOpVerifyErr::RankTooLow(shape));
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ScatterNDOpVerifyErr {
    #[error("onnx.scatter_nd must have the type of its data as its result type")]
    ResultTypeMismatch,
    #[error(
        "onnx.scatter_nd indices of shape <{indices}> need a static last dimension \
         of size 1 to the rank of the data shape <{data}>"
    )]
    InvalidIndexDepth { data: Shape, indices: Shape },
    #[error(
        "onnx.scatter_nd needs updates of the shape <{expected}>, but they have the shape <{got}>"
    )]
    UpdatesShapeMismatch { expected: Shape, got: Shape },
    #[error("onnx.scatter_nd updates must have the element type of the data")]
    ElementTypeMismatch,
}

/// Replace slices of a copy of `data` by `updates`, as defined by ONNX `ScatterND`
/// without a reduction:
///
/// ```text
/// result = data
/// result[indices[k...]] = updates[k...]   for each position k... of indices.shape[:-1]
/// ```
///
/// The last dimension of `indices`, of size `q`, holds the indices of the first `q`
/// dimensions of `data`.
///
/// A negative index is relative to the end of its dimension.
/// The result is undefined if two positions have the same index.
///
/// ### Operand(s):
///
/// | operand | description |
/// |-----|-------|
/// | `data` | The ranked tensor to update. |
/// | `indices` | Ranked tensor of signless i64 integers, with rank >= 1. |
/// | `updates` | Slices of shape `indices.shape[:-1] ++ data.shape[q:]`. |
///
/// ### Result(s):
///
/// | result | description |
/// |-----|-------|
/// | `result` | The updated tensor. |
#[pliron_op(
    name = "onnx.scatter_nd",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        NOpdsInterface<3>,
        OneResultInterface,
        AllOperandsOfType<RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
    ],
)]
pub struct ScatterNDOp;

impl ScatterNDOp {
    /// Create a new [ScatterNDOp]. The result type is set to `data`'s type.
    pub fn new(ctx: &mut Context, data: Value, indices: Value, updates: Value) -> Self {
        let result_type = data.get_type(ctx);
        Operation::new_op::<Self>(
            ctx,
            vec![result_type],
            vec![data, indices, updates],
            vec![],
            0,
        )
    }

    /// Get the tensor to update.
    pub fn data(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the indices.
    pub fn indices(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    /// Get the updates.
    pub fn updates(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(2)
    }
}

impl Verify for ScatterNDOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);

        // The result type must equal the type of the data.
        let data_ty = self.data(ctx).get_type(ctx);
        if self.result_type(ctx) != data_ty {
            return verify_err!(loc, ScatterNDOpVerifyErr::ResultTypeMismatch);
        }

        // The indices must be signless i64 integers.
        let indices_ty = self.indices(ctx).get_type(ctx);
        let i64_type = IntegerType::get(ctx, 64, Signedness::Signless).into();
        verify_element_type(ctx, (&loc, "indices"), self.indices(ctx), i64_type)?;

        // The last dimension size of the indices must be static, from 1 to the rank of the data.
        let shape = |ty| value_shape(ctx, ty).expect("the operands are ranked tensors");
        let (data, indices) = (shape(data_ty), shape(indices_ty));
        let depth = match indices.last() {
            Some(&Dimension::Static(depth)) if (1..=data.rank()).contains(&depth) => depth,
            _ => {
                return verify_err!(
                    loc,
                    ScatterNDOpVerifyErr::InvalidIndexDepth { data, indices }
                );
            }
        };

        // The updates' shape must be compatible with `indices.shape[:-1] ++ data.shape[depth:]`.
        let updates_ty = self.updates(ctx).get_type(ctx);
        let expected: Shape = indices[..indices.rank() - 1]
            .iter()
            .chain(&data[depth..])
            .cloned()
            .collect();
        let got = shape(updates_ty);
        if !expected.is_compatible(&got) {
            return verify_err!(
                loc,
                ScatterNDOpVerifyErr::UpdatesShapeMismatch { expected, got }
            );
        }

        // The updates' element type must equal the data's element type.
        if value_element_type(ctx, updates_ty) != value_element_type(ctx, data_ty) {
            return verify_err!(loc, ScatterNDOpVerifyErr::ElementTypeMismatch);
        }
        Ok(())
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
    #[error("The operand shapes <{lhs}> and <{rhs}> are not compatible")]
    IncompatibleShapes { lhs: Shape, rhs: Shape },
    #[error(
        "The operands give the broadcast shape <{expected}>, but the result has the shape <{got}>"
    )]
    ResultShapeMismatch { expected: Shape, got: Shape },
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

        // Operands and the result must be tensors or scalars.
        let shape_of = |ty: TypeHandle| -> Result<Shape> {
            value_shape(ctx, ty).ok_or_else(|| {
                verify_error!(
                    loc.clone(),
                    BroadcastableBinaryOpVerifyErr::UnsupportedType(ty.disp(ctx).to_string())
                )
            })
        };
        let (lhs_shape, rhs_shape, result_shape) =
            (shape_of(lhs_ty)?, shape_of(rhs_ty)?, shape_of(result_ty)?);

        // Operand shapes must broadcast to a shape compatible with the result shape.
        let broadcast = broadcast_shapes(&lhs_shape, &rhs_shape).ok_or_else(|| {
            verify_error!(
                loc.clone(),
                BroadcastableBinaryOpVerifyErr::IncompatibleShapes {
                    lhs: lhs_shape,
                    rhs: rhs_shape,
                }
            )
        })?;

        if !broadcast.is_compatible(&result_shape) {
            return verify_err!(
                loc,
                BroadcastableBinaryOpVerifyErr::ResultShapeMismatch {
                    expected: broadcast,
                    got: result_shape,
                }
            );
        }

        // Operands and the result must all have the same element type.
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
