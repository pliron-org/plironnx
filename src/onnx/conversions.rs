// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Lower ONNX operations to tensor and LLVM operations.

use std::num::NonZero;

use pliron::{
    attribute::boxed_attr_cast,
    builtin::{
        attr_interfaces::TypedAttrInterface,
        attributes::{FPDoubleAttr, FPHalfAttr, FPSingleAttr, IntegerAttr, StringAttr},
        op_interfaces::{OneOpdInterface, OneResultInterface},
        ops::ConstantOp as BuiltinConstantOp,
        type_interfaces::FloatTypeInterface,
        types::{FP16Type, FP32Type, FP64Type, IntegerType, Signedness},
    },
    context::{Context, Ptr},
    derive::{op_interface, op_interface_impl},
    input_err, input_error, input_error_noloc,
    irbuild::{
        dialect_conversion::{
            DialectConversion, DialectConversionRewriter, OperandsInfo, apply_dialect_conversion,
        },
        inserter::Inserter,
        rewriter::Rewriter,
    },
    op::{Op, op_cast, op_impls},
    operation::Operation,
    opts::{canonicalize::canonicalize, constants::sccp::sccp, dce::dce},
    printable::Printable,
    result::Result,
    r#type::{TypeHandle, Typed, TypedHandle, type_cast, type_impls},
    utils::{
        apfloat::{Double, Float, Half, Single},
        apint::APInt,
    },
    value::Value,
};
use pliron_common_dialects::{
    cf::ops::ForOp,
    index::{
        ops::{IndexAddOp, IndexConstantOp, IndexToIntegerOp, IntegerToIndexOp},
        types::IndexType,
    },
};
use pliron_llvm::{
    attributes::{
        FCmpPredicateAttr, FastmathFlagsAttr, ICmpPredicateAttr, IntegerOverflowFlagsAttr,
    },
    op_interfaces::{
        BinArithOp, CastOpInterface, FastMathFlags, FloatBinArithOpWithFastMathFlags,
        IntBinArithOpWithOverflowFlag,
    },
    ops::{
        AddOp as LLVMAddOp, CallIntrinsicOp, FAddOp, FCmpOp, FDivOp, FMulOp, FPExtOp, FPToSIOp,
        FPTruncOp, FSubOp, ICmpOp, MulOp as LLVMMulOp, SDivOp, SExtOp, SIToFPOp, SelectOp,
        SubOp as LLVMSubOp, TruncOp,
    },
    types::FuncType,
};
use pliron_tensor::{
    memref::{
        attributes::{DenseElementsAttr, ShapedTypeHandle},
        materialize::materialize_slice_param,
        op_interfaces::{
            DynamicDimensionOperandsOp, ReshapeOpInterface, TransposeOpInterface, reduced_shape,
        },
        ops::SliceParam,
        type_interfaces::{
            DenseElementTypeHandle, Dimension, MultiDimensionalType, Shape, ShapedType,
        },
    },
    tensor::{
        attributes::{PoolParamsAttr, ReductionKindAttr},
        op_interfaces::ElementWiseUnaryTensorOpInterface,
        ops::{
            AddOp as TensorAddOp, BatchMatMulOp, BroadcastOp as TensorBroadcastOp,
            ConstantOp as TensorConstantOp, ConvOp as TensorConvOp, DivOp as TensorDivOp,
            ElementwiseCastOp, EmptyOp, ErfOp as TensorErfOp, ExpOp as TensorExpOp, ExtractOp,
            ExtractSliceOp, GenerateOp, InsertSliceOp, LogOp as TensorLogOp,
            MatMulOp as TensorMatMulOp, MaxOp as TensorMaxOp, MulOp as TensorMulOp,
            PoolOp as TensorPoolOp, ReduceOp as TensorReduceOp, ReshapeOp as TensorReshapeOp,
            SplatOp, SqrtOp as TensorSqrtOp, SubOp as TensorSubOp,
            TransposeOp as TensorTransposeOp,
        },
        types::RankedTensorType,
    },
};

use crate::onnx::{
    dim_sizes::{
        DimSizeProduct, gen_broadcast_dim_size, gen_broadcast_dynamic_dim_sizes, gen_dim_size,
        gen_index_constant, gen_slice_sizes,
    },
    ops::{
        AddOp, AveragePoolOp, BroadcastableBinaryOpInterface, CastOp, CompareOpInterface, ConcatOp,
        ConstantOp, ConvOp, CosOp, DivOp, EqualOp, ErfOp, ExpOp, FloatUnaryOpInterface, GatherOp,
        GreaterOp, LogOp, MatMulOp, MaxPoolOp, MulOp, PadsAttr, PoolOpInterface, RangeOp,
        ReduceMaxOp, ReduceOpInterface, ReduceSumOp, ReluOp, ReshapeOp, ScatterNDOp, SinOp, SqrtOp,
        SubOp, TransposeOp, TriluOp, WhereOp, WindowOpInterface, matmul_shapes,
    },
    types::value_element_type,
};

#[derive(Debug, thiserror::Error)]
pub enum OnnxToTensorErr {
    #[error("cannot lower {op} with operand types {lhs} and {rhs}")]
    UnsupportedBinary {
        op: String,
        lhs: String,
        rhs: String,
    },
    #[error("cannot lower ONNX cast from {from} to {to}")]
    UnsupportedCast { from: String, to: String },
    #[error("{0} has no lowest value for the start of a maximum")]
    NoLowestValue(String),
    #[error("cannot compute the element counts of average pooling windows with dynamic sizes")]
    DynamicElementCounts,
    #[error("the float type {0} is not supported")]
    UnsupportedFloat(String),
}

enum ScalarCastKind {
    TruncateFloat,
    ExtendFloat,
    FloatToSignedInteger,
    SignedIntegerToFloat,
}

/// The conversion from the `onnx` dialect to the `tensor` dialect.
pub struct OnnxToTensor;

/// Convert `onnx` dialect ops in `root` to the `tensor` dialect.
/// Also run canonicalization and optimizations.
pub fn lower_to_tensor(ctx: &mut Context, root: Ptr<Operation>) -> Result<()> {
    apply_dialect_conversion(ctx, &mut OnnxToTensor, root)?;
    canonicalize(root, ctx)?;
    sccp(root, ctx)?;
    dce(root, ctx)?;
    Ok(())
}

/// An ONNX operation that can lower itself to tensor and LLVM operations.
#[op_interface]
trait ToTensorDialect {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()>;

    fn verify(_op: &dyn Op, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

/// Lowers a tensor constant to `tensor.constant` and a scalar constant to `builtin.constant`.
///
/// ```text
/// %t = onnx.constant <dense<[1, 2, 3, 4]>> : tensor<2x2xi32>
/// %s = onnx.constant <1.5> : f32
/// ```
///
/// becomes:
///
/// ```text
/// %t = tensor.constant dense<[1, 2, 3, 4]> : tensor<2x2xi32>
/// %s = builtin.constant 1.5 : f32
/// ```
#[op_interface_impl]
impl ToTensorDialect for ConstantOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        // `take_value` makes `self` incorrect, but `self` is replaced below.
        let value = self.take_value(ctx);
        let new_op = match value.downcast::<DenseElementsAttr>() {
            Ok(dense) => {
                let op = TensorConstantOp::new(ctx, *dense);
                rewriter.append_op(ctx, &op);
                op.get_operation()
            }
            Err(value) => {
                let value = boxed_attr_cast(value)
                    .expect("onnx.constant value attribute must implement TypedAttrInterface");
                let op = BuiltinConstantOp::new(ctx, value);
                rewriter.append_op(ctx, &op);
                op.get_operation()
            }
        };
        rewriter.replace_operation(ctx, self.get_operation(), new_op);
        Ok(())
    }
}

/// Lowers `onnx.add` to `tensor.add`, or to `llvm.fadd` / `llvm.add` for two scalars.
/// See [lower_binary_op] for the broadcast of the operands.
///
/// ```text
/// %r = onnx.add %a, %b : tensor<2x3xf32>
/// %x = onnx.add %s, %t : i32
/// ```
///
/// becomes:
///
/// ```text
/// %r = tensor.add %a, %b : tensor<2x3xf32>
/// %x = llvm.add %s, %t : i32
/// ```
#[op_interface_impl]
impl ToTensorDialect for AddOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_binary_op(
            ctx,
            rewriter,
            self,
            TensorAddOp::new,
            |ctx, lhs, rhs| {
                FAddOp::new_with_fast_math_flags(ctx, lhs, rhs, FastmathFlagsAttr::default())
            },
            |ctx, lhs, rhs| {
                LLVMAddOp::new_with_overflow_flag(
                    ctx,
                    lhs,
                    rhs,
                    IntegerOverflowFlagsAttr::default(),
                )
            },
        )
    }
}

/// Lowers `onnx.mul` to `tensor.mul`, or to `llvm.fmul` / `llvm.mul` for two scalars.
/// See [lower_binary_op] for the broadcast of the operands.
///
/// ```text
/// %r = onnx.mul %a, %b : tensor<2x3xf32>
/// %x = onnx.mul %s, %t : f32
/// ```
///
/// becomes:
///
/// ```text
/// %r = tensor.mul %a, %b : tensor<2x3xf32>
/// %x = llvm.fmul %s, %t : f32
/// ```
#[op_interface_impl]
impl ToTensorDialect for MulOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_binary_op(
            ctx,
            rewriter,
            self,
            TensorMulOp::new,
            |ctx, lhs, rhs| {
                FMulOp::new_with_fast_math_flags(ctx, lhs, rhs, FastmathFlagsAttr::default())
            },
            |ctx, lhs, rhs| {
                LLVMMulOp::new_with_overflow_flag(
                    ctx,
                    lhs,
                    rhs,
                    IntegerOverflowFlagsAttr::default(),
                )
            },
        )
    }
}

/// Lowers `onnx.sub` to `tensor.sub`, or to `llvm.fsub` / `llvm.sub` for two scalars.
/// See [lower_binary_op] for the broadcast of the operands.
///
/// ```text
/// %r = onnx.sub %a, %b : tensor<2x3xf32>
/// %x = onnx.sub %s, %t : i32
/// ```
///
/// becomes:
///
/// ```text
/// %r = tensor.sub %a, %b : tensor<2x3xf32>
/// %x = llvm.sub %s, %t : i32
/// ```
#[op_interface_impl]
impl ToTensorDialect for SubOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_binary_op(
            ctx,
            rewriter,
            self,
            TensorSubOp::new,
            |ctx, lhs, rhs| {
                FSubOp::new_with_fast_math_flags(ctx, lhs, rhs, FastmathFlagsAttr::default())
            },
            |ctx, lhs, rhs| {
                LLVMSubOp::new_with_overflow_flag(
                    ctx,
                    lhs,
                    rhs,
                    IntegerOverflowFlagsAttr::default(),
                )
            },
        )
    }
}

/// Lowers `onnx.div` to `tensor.div`, or to `llvm.fdiv` / `llvm.sdiv` for two scalars.
/// See [lower_binary_op] for the broadcast of the operands.
/// Integer division is signed, because the import rejects unsigned division.
///
/// ```text
/// %r = onnx.div %a, %b : tensor<2x3xf32>
/// %x = onnx.div %s, %t : i32
/// ```
///
/// becomes:
///
/// ```text
/// %r = tensor.div %a, %b : tensor<2x3xf32>
/// %x = llvm.sdiv %s, %t : i32
/// ```
#[op_interface_impl]
impl ToTensorDialect for DivOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_binary_op(
            ctx,
            rewriter,
            self,
            TensorDivOp::new,
            |ctx, lhs, rhs| {
                FDivOp::new_with_fast_math_flags(ctx, lhs, rhs, FastmathFlagsAttr::default())
            },
            // The import rejects unsigned integer division, so the operands are signed.
            SDivOp::new,
        )
    }
}

/// Lowers `onnx.cast` of:
/// - a tensor to `tensor.elementwise_cast`
/// - a scalar to the matching LLVM cast op
///
/// ```text
/// %r = onnx.cast %t to tensor<2x1xi32> {input_is_signed=false,result_is_signed=true}
/// %y = onnx.cast %x to i32 {input_is_signed=false,result_is_signed=true}   // %x: f32
/// ```
///
/// becomes:
///
/// ```text
/// %r = tensor.elementwise_cast %t : tensor<2x1xi32> {input_is_signed=false,result_is_signed=true}
/// %y = llvm.fptosi %x to i32
/// ```
#[op_interface_impl]
impl ToTensorDialect for CastOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let input = self.get_operand(ctx);
        let result_type = self.result_type(ctx);
        let result = if ranked_tensor_type(ctx, input).is_some() {
            let result_tensor = TypedHandle::from_handle(result_type, ctx)?;
            let op = ElementwiseCastOp::new(ctx, input, result_tensor, self.signedness(ctx));
            let result = op.get_result(ctx);
            rewriter.append_op(ctx, &op);
            result
        } else {
            let input_type = input.get_type(ctx);
            if input_type == result_type {
                input
            } else {
                let cast_kind = {
                    let input_type_ref = input_type.deref(ctx);
                    let result_type_ref = result_type.deref(ctx);
                    let input_float = type_cast::<dyn FloatTypeInterface>(&*input_type_ref);
                    let result_float = type_cast::<dyn FloatTypeInterface>(&*result_type_ref);
                    match (input_float, result_float) {
                        (Some(input_float), Some(result_float))
                            if input_float.get_semantics().bits
                                > result_float.get_semantics().bits =>
                        {
                            ScalarCastKind::TruncateFloat
                        }
                        (Some(input_float), Some(result_float))
                            if input_float.get_semantics().bits
                                < result_float.get_semantics().bits =>
                        {
                            ScalarCastKind::ExtendFloat
                        }
                        (Some(_), None)
                            if result_type_ref.is::<IntegerType>()
                                && self.signedness(ctx).result_is_signed =>
                        {
                            ScalarCastKind::FloatToSignedInteger
                        }
                        (None, Some(_))
                            if input_type_ref.is::<IntegerType>()
                                && self.signedness(ctx).input_is_signed =>
                        {
                            ScalarCastKind::SignedIntegerToFloat
                        }
                        _ => {
                            return Err(input_error!(
                                self.loc(ctx),
                                OnnxToTensorErr::UnsupportedCast {
                                    from: input_type.disp(ctx).to_string(),
                                    to: result_type.disp(ctx).to_string(),
                                }
                            ));
                        }
                    }
                };
                match cast_kind {
                    ScalarCastKind::TruncateFloat => {
                        let op = FPTruncOp::new(ctx, input, result_type);
                        op.set_fast_math_flags(ctx, FastmathFlagsAttr::default());
                        let result = op.get_result(ctx);
                        rewriter.append_op(ctx, &op);
                        result
                    }
                    ScalarCastKind::ExtendFloat => {
                        let op = FPExtOp::new(ctx, input, result_type);
                        op.set_fast_math_flags(ctx, FastmathFlagsAttr::default());
                        let result = op.get_result(ctx);
                        rewriter.append_op(ctx, &op);
                        result
                    }
                    ScalarCastKind::FloatToSignedInteger => {
                        let op = FPToSIOp::new(ctx, input, result_type);
                        let result = op.get_result(ctx);
                        rewriter.append_op(ctx, &op);
                        result
                    }
                    ScalarCastKind::SignedIntegerToFloat => {
                        let op = SIToFPOp::new(ctx, input, result_type);
                        let result = op.get_result(ctx);
                        rewriter.append_op(ctx, &op);
                        result
                    }
                }
            }
        };
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![result]);
        Ok(())
    }
}

/// Lowers `onnx.relu` to `tensor.max` with a splat of zero.
///
/// A scalar operand goes through a rank-0 tensor.
///
/// ```text
/// %r = onnx.relu %t : tensor<2x3xf32>
/// %s = onnx.relu %x : f32
/// ```
///
/// becomes:
///
/// ```text
/// %zero = builtin.constant 0.0 : f32
/// %zeros = tensor.splat %zero : tensor<2x3xf32>
/// %r = tensor.max %t, %zeros : tensor<2x3xf32>
///
/// %x_t = tensor.splat %x : tensor<f32>
/// %zero_s = builtin.constant 0.0 : f32
/// %zeros_s = tensor.splat %zero_s : tensor<f32>
/// %r_t = tensor.max %x_t, %zeros_s : tensor<f32>
/// %s = tensor.extract %r_t[] : f32
/// ```
#[op_interface_impl]
impl ToTensorDialect for ReluOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let input = self.get_operand(ctx);
        let input_type = input.get_type(ctx);
        let input_tensor_type = ranked_tensor_type(ctx, input);
        let (tensor, tensor_type) = match input_tensor_type {
            Some(tensor_type) => (input, tensor_type),
            None => {
                let tensor_type = RankedTensorType::get(ctx, input_type, Shape::default());
                let splat = SplatOp::new(ctx, input, vec![], tensor_type);
                rewriter.append_op(ctx, &splat);
                (splat.get_result(ctx), tensor_type)
            }
        };

        let (element_type, shape) = {
            let tensor_type = tensor_type.deref(ctx);
            (tensor_type.element_type(), tensor_type.shape().clone())
        };
        let zero = zero_scalar(ctx, rewriter, element_type)?;
        let dynamic_dims = gen_broadcast_dynamic_dim_sizes(ctx, rewriter, &shape, &[tensor]);
        let zeros = SplatOp::new(ctx, zero, dynamic_dims, tensor_type);
        rewriter.append_op(ctx, &zeros);
        let max = TensorMaxOp::new(ctx, tensor, zeros.get_result(ctx));
        rewriter.append_op(ctx, &max);

        let result = if input_tensor_type.is_some() {
            max.get_result(ctx)
        } else {
            let extract = ExtractOp::new(ctx, input_type, max.get_result(ctx), vec![]);
            rewriter.append_op(ctx, &extract);
            extract.get_result(ctx)
        };
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![result]);
        Ok(())
    }
}

/// Lowers `onnx.exp` to `tensor.exp`.
#[op_interface_impl]
impl ToTensorDialect for ExpOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_float_unary::<TensorExpOp>(ctx, rewriter, self)
    }
}

/// Lowers `onnx.erf` to `tensor.erf`.
#[op_interface_impl]
impl ToTensorDialect for ErfOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_float_unary::<TensorErfOp>(ctx, rewriter, self)
    }
}

/// Lowers `onnx.log` to `tensor.log`.
#[op_interface_impl]
impl ToTensorDialect for LogOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_float_unary::<TensorLogOp>(ctx, rewriter, self)
    }
}

/// Lowers `onnx.sqrt` to `tensor.sqrt`.
#[op_interface_impl]
impl ToTensorDialect for SqrtOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_float_unary::<TensorSqrtOp>(ctx, rewriter, self)
    }
}

/// Lowers `onnx.reduce_max` to `tensor.reduce <Max>`.
///
/// See [lower_reduce] for the accumulator and the result shape.
///
/// ```text
/// %r = onnx.reduce_max %t [1] keepdims=false : tensor<2xf32>   // %t: tensor<2x3xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %lowest = builtin.constant -inf : f32
/// %init = tensor.splat %lowest : tensor<2x1xf32>
/// %m = tensor.reduce <Max> [1] %t, %init : tensor<2x1xf32>
/// %r = tensor.reshape %m : tensor<2xf32>
/// ```
#[op_interface_impl]
impl ToTensorDialect for ReduceMaxOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_reduce(ctx, rewriter, self, ReductionKindAttr::Max, lowest_scalar)
    }
}

/// Lowers `onnx.reduce_sum` to `tensor.reduce <Sum>`.
///
/// See [lower_reduce] for the accumulator and the result shape.
///
/// ```text
/// %r = onnx.reduce_sum %t [1] keepdims=true : tensor<2x1xf32>   // %t: tensor<2x3xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %zero = builtin.constant 0.0 : f32
/// %init = tensor.splat %zero : tensor<2x1xf32>
/// %r = tensor.reduce <Sum> [1] %t, %init : tensor<2x1xf32>
/// ```
#[op_interface_impl]
impl ToTensorDialect for ReduceSumOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_reduce(ctx, rewriter, self, ReductionKindAttr::Sum, zero_scalar)
    }
}

/// Lowers `onnx.reshape` to `tensor.reshape`.
///
/// ```text
/// %r = onnx.reshape %t to tensor<2x3xf32>   // %t: tensor<6xf32>
/// %q = onnx.reshape %u, %n to tensor<?x3xf32>   // %u: tensor<?xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %r = tensor.reshape %t : tensor<2x3xf32>
/// %q = tensor.reshape %u, %n : tensor<?x3xf32>
/// ```
#[op_interface_impl]
impl ToTensorDialect for ReshapeOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_type = TypedHandle::from_handle(self.result_type(ctx), ctx)?;
        let op = TensorReshapeOp::new(
            ctx,
            self.get_source(ctx),
            self.get_dynamic_dimensions(ctx),
            result_type,
        );
        rewriter.append_op(ctx, &op);
        rewriter.replace_operation(ctx, self.get_operation(), op.get_operation());
        Ok(())
    }
}

/// Lowers `onnx.transpose` to `tensor.transpose`:
///
/// ```text
/// %r = onnx.transpose %t [1, 0] : tensor<3x2xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %r = tensor.transpose %t [1, 0] : tensor<3x2xf32>
/// ```
#[op_interface_impl]
impl ToTensorDialect for TransposeOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let op = TensorTransposeOp::new(ctx, self.source(ctx), self.permutation(ctx));
        rewriter.append_op(ctx, &op);
        rewriter.replace_operation(ctx, self.get_operation(), op.get_operation());
        Ok(())
    }
}

/// Lowers `onnx.max_pool` to `tensor.pool <Max>`.
///
/// - The input is [padded](pad_input) with the lowest value of the element type.
/// - The accumulator starts at the lowest value.
///
/// ```text
/// %r = onnx.max_pool %t window [2, 2] strides [2, 2] dilations [1, 1] pads [0, 0] [0, 0]
///     : tensor<1x3x2x2xf32>   // %t: tensor<1x3x4x4xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %lowest = builtin.constant -inf : f32
/// %init = tensor.splat %lowest : tensor<1x3x2x2xf32>
/// %r = tensor.pool <Max, window [2, 2] strides [2, 2] dilations [1, 1]> %t, %init
///     : tensor<1x3x2x2xf32>
/// ```
#[op_interface_impl]
impl ToTensorDialect for MaxPoolOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_type = TypedHandle::<RankedTensorType>::from_handle(self.result_type(ctx), ctx)?;
        let element_type = result_type.deref(ctx).element_type();
        let lowest = lowest_scalar(ctx, rewriter, element_type)?;
        let input = pad_input(ctx, rewriter, self.input(ctx), &self.pads(ctx), lowest);
        let channels = gen_dim_size(ctx, rewriter, self.input(ctx), 1);
        let accum = gen_window_accum(ctx, rewriter, (input, channels), lowest, result_type);
        let PoolParamsAttr { window } = self.pool_params(ctx);
        let op = TensorPoolOp::new(
            ctx,
            ReductionKindAttr::Max,
            PoolParamsAttr { window },
            self.window_params(ctx),
            input,
            accum,
        );
        rewriter.append_op(ctx, &op);
        rewriter.replace_operation(ctx, self.get_operation(), op.get_operation());
        Ok(())
    }
}

/// Lowers `onnx.average_pool` to a `tensor.pool <Sum>`, divided by the
/// [`count`](AveragePoolOp::window_element_counts) of each window.
///
/// - The input is [padded](pad_input) with zeros.
/// - The accumulator starts at zero.
///
/// ```text
/// %r = onnx.average_pool %t window [2, 2] strides [2, 2] dilations [1, 1] pads [0, 0] [0, 0]
///     counted_pads [0, 0] [0, 0] : tensor<1x3x2x2xf32>   // %t: tensor<1x3x4x4xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %zero = builtin.constant 0.0 : f32
/// %init = tensor.splat %zero : tensor<1x3x2x2xf32>
/// %sum = tensor.pool <Sum, window [2, 2] strides [2, 2] dilations [1, 1]> %t, %init
///     : tensor<1x3x2x2xf32>
/// %count = tensor.constant dense<4.0> : tensor<1x1x2x2xf32>
/// %counts = tensor.broadcast %count : tensor<1x3x2x2xf32>
/// %r = tensor.div %sum, %counts : tensor<1x3x2x2xf32>
/// ```
#[op_interface_impl]
impl ToTensorDialect for AveragePoolOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_type = TypedHandle::<RankedTensorType>::from_handle(self.result_type(ctx), ctx)?;
        let element_type = result_type.deref(ctx).element_type();
        let zero = zero_scalar(ctx, rewriter, element_type)?;
        let input = pad_input(ctx, rewriter, self.input(ctx), &self.pads(ctx), zero);
        let channels = gen_dim_size(ctx, rewriter, self.input(ctx), 1);
        let accum = gen_window_accum(ctx, rewriter, (input, channels), zero, result_type);
        let sum = TensorPoolOp::new(
            ctx,
            ReductionKindAttr::Sum,
            self.pool_params(ctx),
            self.window_params(ctx),
            input,
            accum,
        );
        rewriter.append_op(ctx, &sum);
        let sum = sum.get_result(ctx);

        let counts = gen_window_element_counts(ctx, rewriter, self)?;
        let result_shape = result_type.deref(ctx).shape().clone();
        let dynamic_dims = gen_broadcast_dynamic_dim_sizes(ctx, rewriter, &result_shape, &[sum]);
        let counts = broadcast_to_result(ctx, rewriter, counts, &dynamic_dims, result_type);
        let result = gen_binary(ctx, rewriter, TensorDivOp::new, sum, counts);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![result]);
        Ok(())
    }
}

/// Lowers `onnx.concat` to one `tensor.insert_slice` for each operand.
///
/// ```text
/// %r = onnx.concat %a, %b dim 0 : tensor<?x3xf32>   // %a: tensor<2x3xf32>, %b: tensor<?x3xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %n = tensor.dim %b, 0
/// %size = index.add 2, %n
/// %dest = tensor.empty %size : tensor<?x3xf32>
/// %d1 = tensor.insert_slice %a into %dest [0, 0] [2, 3] [1, 1]
/// %r = tensor.insert_slice %b into %d1 [2, 0] [%n, 3] [1, 1]
/// ```
#[op_interface_impl]
impl ToTensorDialect for ConcatOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_type = TypedHandle::<RankedTensorType>::from_handle(self.result_type(ctx), ctx)?;
        let result_shape = result_type.deref(ctx).shape().clone();
        let (inputs, concat_dim) = (self.inputs(ctx), self.concat_dim(ctx));

        // The sizes of each input, and its offset along `concat_dim`.
        let mut slices = Vec::with_capacity(inputs.len());
        let mut offset = SliceParam::Static(0);
        for &input in &inputs {
            let sizes = gen_slice_sizes(ctx, rewriter, input);
            let next_offset = gen_slice_param_add(ctx, rewriter, &offset, &sizes[concat_dim]);
            slices.push((input, offset, sizes));
            offset = next_offset;
        }

        let mut dynamic_dims = Vec::new();
        for (dim, size) in result_shape.iter().enumerate() {
            if matches!(size, Dimension::Dynamic) {
                dynamic_dims.push(if dim == concat_dim {
                    materialize_slice_param(ctx, rewriter, &offset)
                } else {
                    gen_dim_size(ctx, rewriter, inputs[0], dim)
                });
            }
        }
        let dest = EmptyOp::new(ctx, dynamic_dims, result_type);
        rewriter.append_op(ctx, &dest);

        let mut result = dest.get_result(ctx);
        for (input, offset, sizes) in slices {
            let mut offsets = vec![SliceParam::Static(0); result_shape.rank()];
            offsets[concat_dim] = offset;
            let steps = vec![SliceParam::Static(1); result_shape.rank()];
            let insert = InsertSliceOp::new(ctx, input, result, offsets, sizes, steps);
            rewriter.append_op(ctx, &insert);
            result = insert.get_result(ctx);
        }
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![result]);
        Ok(())
    }
}

/// Lowers `onnx.gather` to a `tensor.generate` that extracts each element from the data.
///
/// ```text
/// %r = onnx.gather %t, %i dim 0 : tensor<?x4xf32>   // %t: tensor<8x4xf32>, %i: tensor<?xi64>
/// ```
///
/// becomes:
///
/// ```text
/// %n = tensor.dim %i, 0
/// %r = tensor.generate %n : tensor<?x4xf32> {
///   ^entry(%j, %k):
///     %index = tensor.extract %i[%j]
///     %from_end = llvm.add %index, 8
///     %is_negative = llvm.icmp %index <SLT> 0
///     %position = llvm.select %is_negative ? %from_end : %index
///     %position_index = index.from_integer %position
///     %element = tensor.extract %t[%position_index, %k]
///     tensor.yield %element
/// }
/// ```
#[op_interface_impl]
impl ToTensorDialect for GatherOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_type = TypedHandle::<RankedTensorType>::from_handle(self.result_type(ctx), ctx)?;
        let (element_type, result_shape) = {
            let result_type = result_type.deref(ctx);
            (result_type.element_type(), result_type.shape().clone())
        };
        let (data, indices, gather_dim) = (self.data(ctx), self.indices(ctx), self.gather_dim(ctx));
        let indices_type = ranked_tensor_type(ctx, indices);
        let indices_rank = indices_type.map_or(0, |ty| ty.deref(ctx).rank());

        let mut dynamic_dims = Vec::new();
        for (dim, size) in result_shape.iter().enumerate() {
            if !matches!(size, Dimension::Dynamic) {
                continue;
            }
            let (tensor, dim) = if dim < gather_dim {
                (data, dim)
            } else if dim < gather_dim + indices_rank {
                (indices, dim - gather_dim)
            } else {
                (data, dim + 1 - indices_rank)
            };
            dynamic_dims.push(gen_dim_size(ctx, rewriter, tensor, dim));
        }

        let i64_type = IntegerType::get(ctx, 64, Signedness::Signless);
        let gather_dim_size = gen_dim_size(ctx, rewriter, data, gather_dim);
        let gather_dim_size = IndexToIntegerOp::new(ctx, gather_dim_size, i64_type.into());
        rewriter.append_op(ctx, &gather_dim_size);

        struct State {
            data: Value,
            element_type: TypeHandle,
            indices: Value,
            /// Rank of `indices`, and its element type if it is a tensor.
            indices_rank: usize,
            index_type: Option<TypeHandle>,
            gather_dim: usize,
            gather_dim_size: Value,
            i64_type: TypedHandle<IntegerType>,
        }
        let state = State {
            data,
            element_type,
            indices,
            indices_rank,
            index_type: indices_type.map(|ty| ty.deref(ctx).element_type()),
            gather_dim,
            gather_dim_size: gather_dim_size.get_result(ctx),
            i64_type,
        };
        let op = GenerateOp::new(
            ctx,
            dynamic_dims,
            result_type,
            |ctx, state, inserter, mut positions| {
                let indices_dims = state.gather_dim..state.gather_dim + state.indices_rank;
                let index_position = positions.drain(indices_dims).collect();
                let index = match state.index_type {
                    Some(index_type) => {
                        let op = ExtractOp::new(ctx, index_type, state.indices, index_position);
                        inserter.append_op(ctx, &op);
                        op.get_result(ctx)
                    }
                    None => state.indices,
                };
                let position = gen_normalized_gather_index(
                    ctx,
                    inserter,
                    index,
                    state.gather_dim_size,
                    state.i64_type,
                );
                positions.insert(state.gather_dim, position);
                let element = ExtractOp::new(ctx, state.element_type, state.data, positions);
                inserter.append_op(ctx, &element);
                element.get_result(ctx)
            },
            state,
        );
        rewriter.append_op(ctx, &op);
        rewriter.replace_operation(ctx, self.get_operation(), op.get_operation());
        Ok(())
    }
}

/// Generate code to normalize a (possibly negative) [GatherOp] `index`:
///
/// ```text
/// index < 0 ? index + dim_size : index
/// ```
///
/// `index` must be a signless i32 or i64, and `dim_size` must be an i64.
/// The result will be `index.index`.
fn gen_normalized_gather_index(
    ctx: &mut Context,
    ins: &mut dyn Inserter,
    index: Value,
    dim_size: Value,
    i64_type: TypedHandle<IntegerType>,
) -> Value {
    let index = if index.get_type(ctx) == i64_type.into() {
        index
    } else {
        let op = SExtOp::new(ctx, index, i64_type.into());
        ins.append_op(ctx, &op);
        op.get_result(ctx)
    };
    let width = NonZero::new(64).expect("64 is not 0");
    let zero = BuiltinConstantOp::new(
        ctx,
        Box::new(IntegerAttr::new(i64_type, APInt::zero(width))),
    );
    ins.append_op(ctx, &zero);
    let zero = zero.get_result(ctx);
    let is_negative = ICmpOp::new(ctx, ICmpPredicateAttr::SLT, index, zero);
    ins.append_op(ctx, &is_negative);
    let from_end = LLVMAddOp::new_with_overflow_flag(
        ctx,
        index,
        dim_size,
        IntegerOverflowFlagsAttr::default(),
    );
    ins.append_op(ctx, &from_end);
    let (is_negative, from_end) = (is_negative.get_result(ctx), from_end.get_result(ctx));
    let position = SelectOp::new(ctx, is_negative, from_end, index);
    ins.append_op(ctx, &position);
    let index_type = IndexType::get(ctx).into();
    let position = IntegerToIndexOp::new(ctx, position.get_result(ctx), index_type);
    ins.append_op(ctx, &position);
    position.get_result(ctx)
}

/// Lowers `onnx.conv` to `tensor.conv`.
///
/// - The input is [padded](pad_input) with zeros.
/// - The accumulator starts at zero.
///
/// ```text
/// %r = onnx.conv %t, %w strides [1, 1] dilations [1, 1] group 1 pads [0, 0] [0, 0]
///     : tensor<1x8x26x26xf32>   // %t: tensor<1x1x28x28xf32>, %w: tensor<8x1x3x3xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %zero = builtin.constant 0.0 : f32
/// %init = tensor.splat %zero : tensor<1x8x26x26xf32>
/// %r = tensor.conv <strides [1, 1] dilations [1, 1] group 1> %t, %w, %init
///     : tensor<1x8x26x26xf32>
/// ```
#[op_interface_impl]
impl ToTensorDialect for ConvOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_type = TypedHandle::<RankedTensorType>::from_handle(self.result_type(ctx), ctx)?;
        let element_type = result_type.deref(ctx).element_type();
        let zero = zero_scalar(ctx, rewriter, element_type)?;
        let input = pad_input(ctx, rewriter, self.input(ctx), &self.pads(ctx), zero);
        let filter = self.filter(ctx);
        let channels = gen_dim_size(ctx, rewriter, filter, 0);
        let accum = gen_window_accum(ctx, rewriter, (input, channels), zero, result_type);
        let conv_params = self
            .get_attr_onnx_conv_params(ctx)
            .expect("onnx.conv must have convolution parameters")
            .clone();
        let op = TensorConvOp::new(
            ctx,
            self.window_params(ctx),
            conv_params,
            input,
            filter,
            accum,
        );
        rewriter.append_op(ctx, &op);
        rewriter.replace_operation(ctx, self.get_operation(), op.get_operation());
        Ok(())
    }
}

/// Lowers `onnx.matmul` in these steps:
/// - reshape vector operands to matrices
/// - broadcast the batch dimensions
/// - multiply into a zero accumulator with `tensor.matmul` (rank 2) or `tensor.batch_matmul`
/// - reshape to remove the dimensions that vector operands add
///
/// ```text
/// %r = onnx.matmul %v, %m : tensor<2x4xf32>   // %v: tensor<3xf32>, %m: tensor<2x3x4xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %v1 = tensor.reshape %v : tensor<1x3xf32>
/// %v2 = tensor.broadcast %v1 : tensor<2x1x3xf32>
/// %zero = builtin.constant 0.0 : f32
/// %acc = tensor.splat %zero : tensor<2x1x4xf32>
/// %p = tensor.batch_matmul %v2, %m, %acc : tensor<2x1x4xf32>
/// %r = tensor.reshape %p : tensor<2x4xf32>
/// ```
#[op_interface_impl]
impl ToTensorDialect for MatMulOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_type = TypedHandle::<RankedTensorType>::from_handle(self.result_type(ctx), ctx)?;
        let (lhs, rhs) = (self.lhs(ctx), self.rhs(ctx));
        let lhs_type = ranked_tensor_type(ctx, lhs).expect("onnx.matmul operands are tensors");
        let rhs_type = ranked_tensor_type(ctx, rhs).expect("onnx.matmul operands are tensors");
        let shapes = matmul_shapes(lhs_type.deref(ctx).shape(), rhs_type.deref(ctx).shape())
            .expect("the verifier checks that the onnx.matmul shapes are compatible");
        let element_type = result_type.deref(ctx).element_type();
        let tensor_type =
            |ctx: &Context, shape: &Shape| RankedTensorType::get(ctx, element_type, shape.clone());

        // Promote vectors to matrices.
        let lhs_matrix_type = tensor_type(ctx, &shapes.lhs_matrix);
        let lhs = reshape_to(ctx, rewriter, lhs, lhs_matrix_type);
        let rhs_matrix_type = tensor_type(ctx, &shapes.rhs_matrix);
        let rhs = reshape_to(ctx, rewriter, rhs, rhs_matrix_type);
        let matrices = (lhs, rhs);
        // The row dimension of a matrix, followed by its column dimension.
        let lhs_rows = shapes.lhs_matrix.rank() - 2;
        let rhs_rows = shapes.rhs_matrix.rank() - 2;

        // Give both operands the same batch dimensions.
        let lhs_batched = tensor_type(ctx, &shapes.lhs_batched);
        let lhs = if ranked_tensor_type(ctx, lhs) == Some(lhs_batched) {
            lhs
        } else {
            let dynamic_dims = gen_matmul_dynamic_dim_sizes(
                ctx,
                rewriter,
                &shapes.lhs_batched,
                matrices,
                ((lhs, lhs_rows), (lhs, lhs_rows + 1)),
            );
            broadcast_to(ctx, rewriter, lhs, dynamic_dims, lhs_batched)
        };
        let rhs_batched = tensor_type(ctx, &shapes.rhs_batched);
        let rhs = if ranked_tensor_type(ctx, rhs) == Some(rhs_batched) {
            rhs
        } else {
            let dynamic_dims = gen_matmul_dynamic_dim_sizes(
                ctx,
                rewriter,
                &shapes.rhs_batched,
                matrices,
                ((rhs, rhs_rows), (rhs, rhs_rows + 1)),
            );
            broadcast_to(ctx, rewriter, rhs, dynamic_dims, rhs_batched)
        };

        // The tensor matrix products add to an accumulator, which is zero here.
        let result_batched_type = tensor_type(ctx, &shapes.result_batched);
        let zero = zero_scalar(ctx, rewriter, element_type)?;
        let dynamic_dims = gen_matmul_dynamic_dim_sizes(
            ctx,
            rewriter,
            &shapes.result_batched,
            matrices,
            ((matrices.0, lhs_rows), (matrices.1, rhs_rows + 1)),
        );
        let accum = SplatOp::new(ctx, zero, dynamic_dims, result_batched_type);
        rewriter.append_op(ctx, &accum);
        let accum = accum.get_result(ctx);

        let result_batched = if shapes.result_batched.len() == 2 {
            let op = TensorMatMulOp::new(ctx, lhs, rhs, accum);
            rewriter.append_op(ctx, &op);
            op.get_result(ctx)
        } else {
            let op = BatchMatMulOp::new(ctx, lhs, rhs, accum);
            rewriter.append_op(ctx, &op);
            op.get_result(ctx)
        };

        // Remove the dimensions that vector operands add.
        let result = reshape_to(ctx, rewriter, result_batched, result_type);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![result]);
        Ok(())
    }
}

/// Lowers `onnx.sin` to a `tensor.generate` that calls `llvm.sin` on each element.
///
/// Also see [lower_elementwise].
#[op_interface_impl]
impl ToTensorDialect for SinOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_float_intrinsic(ctx, rewriter, self, "sin")
    }
}

/// Lowers `onnx.cos` to a `tensor.generate` that calls `llvm.cos` on each element.
///
/// Also see [lower_elementwise].
#[op_interface_impl]
impl ToTensorDialect for CosOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_float_intrinsic(ctx, rewriter, self, "cos")
    }
}

/// Lowers `onnx.equal` to a `tensor.generate` that compares each pair of elements
/// with `llvm.fcmp <oeq>` or `llvm.icmp <eq>`.
///
/// Also see [lower_elementwise].
///
/// ```text
/// %r = onnx.equal %a, %b : tensor<2x3xi1>   // %a: tensor<2x3xf32>, %b: tensor<3xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %r = tensor.generate : tensor<2x3xi1> {
///   ^entry(%i, %j):
///     %x = tensor.extract %a[%i, %j]
///     %y = tensor.extract %b[%j]
///     %e = llvm.fcmp %x <oeq> %y
///     tensor.yield %e
/// }
/// ```
#[op_interface_impl]
impl ToTensorDialect for EqualOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_compare(
            ctx,
            rewriter,
            self,
            (FCmpPredicateAttr::OEQ, ICmpPredicateAttr::EQ),
        )
    }
}

/// Lowers `onnx.greater` to a `tensor.generate` that compares each pair of elements
/// with `llvm.fcmp <ogt>` or `llvm.icmp <sgt>`.
///
/// Also see [lower_elementwise] and [EqualOp].
#[op_interface_impl]
impl ToTensorDialect for GreaterOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        lower_compare(
            ctx,
            rewriter,
            self,
            (FCmpPredicateAttr::OGT, ICmpPredicateAttr::SGT),
        )
    }
}

/// Lowers `onnx.where` to a `tensor.generate` that selects each element with
/// `llvm.select`.
///
/// Also see [lower_elementwise].
///
/// ```text
/// %r = onnx.where %c, %a, %s : tensor<2x3xf32>   // %c: tensor<2x1xi1>, %a: tensor<2x3xf32>, %s: f32
/// ```
///
/// becomes:
///
/// ```text
/// %r = tensor.generate : tensor<2x3xf32> {
///   ^entry(%i, %j):
///     %zero = index.constant 0
///     %x = tensor.extract %c[%i, %zero]
///     %y = tensor.extract %a[%i, %j]
///     %e = llvm.select %x ? %y : %s
///     tensor.yield %e
/// }
/// ```
#[op_interface_impl]
impl ToTensorDialect for WhereOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let operands = vec![self.condition(ctx), self.on_true(ctx), self.on_false(ctx)];
        lower_elementwise(
            ctx,
            rewriter,
            self,
            operands,
            |ctx, ins, _, _, elements| {
                let op = SelectOp::new(ctx, elements[0], elements[1], elements[2]);
                ins.append_op(ctx, &op);
                op.get_result(ctx)
            },
            (),
        )
    }
}

/// Lowers `onnx.range` to a `tensor.generate` that computes `start + i * delta`
/// at each position `i`.
///
/// ```text
/// %r = onnx.range %start, %delta, %n : tensor<?xi64>
/// ```
///
/// becomes:
///
/// ```text
/// %r = tensor.generate %n : tensor<?xi64> {
///   ^entry(%i):
///     %i64 = index.to_integer %i
///     %offset = llvm.mul %i64, %delta
///     %e = llvm.add %start, %offset
///     tensor.yield %e
/// }
/// ```
#[op_interface_impl]
impl ToTensorDialect for RangeOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_type = TypedHandle::<RankedTensorType>::from_handle(self.result_type(ctx), ctx)?;
        let element_type = result_type.deref(ctx).element_type();
        let operands = vec![self.start(ctx), self.delta(ctx)];
        let dynamic_dims = self.size(ctx).into_iter().collect();
        let result = gen_elementwise(
            ctx,
            rewriter,
            (&operands, dynamic_dims, result_type),
            |ctx, ins, &element_type, positions, elements| {
                let position = gen_index_to_integer(ctx, ins, positions[0], element_type);
                let offset = LLVMMulOp::new_with_overflow_flag(
                    ctx,
                    position,
                    elements[1],
                    IntegerOverflowFlagsAttr::default(),
                );
                ins.append_op(ctx, &offset);
                let element = LLVMAddOp::new_with_overflow_flag(
                    ctx,
                    elements[0],
                    offset.get_result(ctx),
                    IntegerOverflowFlagsAttr::default(),
                );
                ins.append_op(ctx, &element);
                element.get_result(ctx)
            },
            element_type,
        );
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![result]);
        Ok(())
    }
}

/// Lowers `onnx.trilu` to a `tensor.generate` that:
/// - retains element `input[b..., row, col]` if
///   `col - row >= diagonal && upper` or
///   `col - row <= diagonal && !upper`,
/// - zeroes it otherwise.
///
/// ```text
/// %r = onnx.trilu %t upper=true diagonal=1 : tensor<3x3xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %zero = builtin.constant 0.0 : f32
/// %diagonal = builtin.constant 1 : i64
/// %r = tensor.generate : tensor<3x3xf32> {
///   ^entry(%row, %col):
///     %x = tensor.extract %t[%row, %col]
///     %row64 = index.to_integer %row
///     %col64 = index.to_integer %col
///     %offset = llvm.sub %col64, %row64
///     %keep = llvm.icmp %offset <sge> %diagonal
///     %e = llvm.select %keep ? %x : %zero
///     tensor.yield %e
/// }
/// ```
#[op_interface_impl]
impl ToTensorDialect for TriluOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_type = TypedHandle::<RankedTensorType>::from_handle(self.result_type(ctx), ctx)?;
        let element_type = result_type.deref(ctx).element_type();
        let input = self.get_operand(ctx);
        let zero = zero_scalar(ctx, rewriter, element_type)?;
        let i64_type = IntegerType::get(ctx, 64, Signedness::Signless);
        let diagonal = BuiltinConstantOp::new(
            ctx,
            Box::new(IntegerAttr::new(
                i64_type,
                APInt::from_i64(self.diagonal(ctx), NonZero::new(64).expect("64 is not 0")),
            )),
        );
        rewriter.append_op(ctx, &diagonal);
        let predicate = if self.upper(ctx) {
            ICmpPredicateAttr::SGE
        } else {
            ICmpPredicateAttr::SLE
        };
        let operands = [input, zero, diagonal.get_result(ctx)];
        let result_shape = result_type.deref(ctx).shape().clone();
        let dynamic_dims = gen_broadcast_dynamic_dim_sizes(ctx, rewriter, &result_shape, &[input]);
        let result = gen_elementwise(
            ctx,
            rewriter,
            (&operands, dynamic_dims, result_type),
            |ctx, ins, (predicate, i64_type), positions, elements| {
                let [row, col] = [positions.len() - 2, positions.len() - 1]
                    .map(|dim| gen_index_to_integer(ctx, ins, positions[dim], (*i64_type).into()));
                let offset = LLVMSubOp::new_with_overflow_flag(
                    ctx,
                    col,
                    row,
                    IntegerOverflowFlagsAttr::default(),
                );
                ins.append_op(ctx, &offset);
                let keep = ICmpOp::new(ctx, predicate.clone(), offset.get_result(ctx), elements[2]);
                ins.append_op(ctx, &keep);
                let element = SelectOp::new(ctx, keep.get_result(ctx), elements[0], elements[1]);
                ins.append_op(ctx, &element);
                element.get_result(ctx)
            },
            (predicate, i64_type),
        );
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![result]);
        Ok(())
    }
}

/// Lowers `onnx.scatter_nd` to reshapes followed by a `cf.for` loop:
///
/// - `indices` is reshaped to `[n, q]`,
/// - `updates` is reshaped to `[n, 1, ..., 1, rest...]`, with `q - 1` ones,
///
/// where
/// - `q` is the size of the last dimension of `indices`,
/// - `n` is the product of `indices.shape[:-1]`, and
/// - `rest` is `data.shape[q:]`.
///
/// ```text
/// %r = onnx.scatter_nd %data, %indices, %updates : tensor<4x5xf32>
///     // %indices: tensor<2x1xi64>, %updates: tensor<2x5xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %r = cf.for %k = 0 to 2 step 1 iter_args(%dest = %data) {
///     %index = tensor.extract %indices[%k, 0]
///     %position = <normalized %index, as in onnx.gather>
///     %update = tensor.extract_slice %updates[%k, 0] [1, 5] [1, 1]
///     %next = tensor.insert_slice %update into %dest [%position, 0] [1, 5] [1, 1]
///     cf.yield %next
/// }
/// ```
#[op_interface_impl]
impl ToTensorDialect for ScatterNDOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let (data, indices, updates) = (self.data(ctx), self.indices(ctx), self.updates(ctx));
        let shape_of = |ctx: &Context, value: Value| {
            ranked_tensor_type(ctx, value)
                .expect("onnx.scatter_nd operands are ranked tensors")
                .deref(ctx)
                .shape()
                .clone()
        };
        let (data_shape, indices_shape) = (shape_of(ctx, data), shape_of(ctx, indices));
        let Dimension::Static(depth) = indices_shape[indices_shape.rank() - 1] else {
            unreachable!("the verifier checks that the index depth is static");
        };
        let num_batch_dims = indices_shape.rank() - 1;
        let (index_type, element_type) = {
            let indices_ty = ranked_tensor_type(ctx, indices).expect("indices are ranked");
            let data_ty = ranked_tensor_type(ctx, data).expect("data is ranked");
            (
                indices_ty.deref(ctx).element_type(),
                data_ty.deref(ctx).element_type(),
            )
        };

        // The number of index positions, and the sizes of the data dimensions after `depth`.
        let num_positions = DimSizeProduct::of_dims(ctx, indices, 0..num_batch_dims);
        let num_positions_dim = num_positions
            .static_value()
            .map_or(Dimension::Dynamic, Dimension::Static);
        let num_positions_value = num_positions.gen_value(ctx, rewriter);
        let rest: Vec<SliceParam> = (depth..data_shape.rank())
            .map(|dim| match data_shape[dim] {
                Dimension::Static(size) => SliceParam::Static(size),
                Dimension::Dynamic => SliceParam::Dynamic(gen_dim_size(ctx, rewriter, data, dim)),
            })
            .collect();
        let dynamic_rest = rest.iter().filter_map(|size| match size {
            SliceParam::Dynamic(size) => Some(*size),
            SliceParam::Static(_) => None,
        });
        let dynamic_positions = num_positions
            .static_value()
            .is_none()
            .then_some(num_positions_value);

        // Reshape the indices to `[n, q]`, and the updates to `[n, 1, ..., 1, rest...]`.
        let indices_type = RankedTensorType::get(
            ctx,
            index_type,
            vec![num_positions_dim.clone(), Dimension::Static(depth)],
        );
        let indices = reshape_with(
            ctx,
            rewriter,
            indices,
            dynamic_positions.into_iter().collect(),
            indices_type,
        );
        let updates_shape: Shape = std::iter::once(num_positions_dim)
            .chain(vec![Dimension::Static(1); depth - 1])
            .chain(data_shape[depth..].iter().cloned())
            .collect();
        let updates_type = RankedTensorType::get(ctx, element_type, updates_shape);
        let updates = reshape_with(
            ctx,
            rewriter,
            updates,
            dynamic_positions.into_iter().chain(dynamic_rest).collect(),
            updates_type,
        );

        // The sizes of the indexed data dimensions, for negative indices.
        let i64_type = IntegerType::get(ctx, 64, Signedness::Signless);
        let indexed_dim_sizes = (0..depth)
            .map(|dim| {
                let size = gen_dim_size(ctx, rewriter, data, dim);
                gen_index_to_integer(ctx, rewriter, size, i64_type.into())
            })
            .collect();

        struct State {
            indices: Value,
            index_type: TypeHandle,
            updates: Value,
            indexed_dim_sizes: Vec<Value>,
            rest: Vec<SliceParam>,
            i64_type: TypedHandle<IntegerType>,
        }
        let state = State {
            indices,
            index_type,
            updates,
            indexed_dim_sizes,
            rest,
            i64_type,
        };
        let lower_bound = gen_index_constant(ctx, rewriter, 0);
        let step = gen_index_constant(ctx, rewriter, 1);
        let op = ForOp::new(
            ctx,
            lower_bound,
            num_positions_value,
            step,
            &[data],
            |ctx, state, ins, position, dests| {
                let depth = state.indexed_dim_sizes.len();
                let mut offsets = Vec::with_capacity(depth + state.rest.len());
                for (dim, &dim_size) in state.indexed_dim_sizes.iter().enumerate() {
                    let dim = gen_index_constant(ctx, ins, dim);
                    let index =
                        ExtractOp::new(ctx, state.index_type, state.indices, vec![position, dim]);
                    ins.append_op(ctx, &index);
                    let index = gen_normalized_gather_index(
                        ctx,
                        ins,
                        index.get_result(ctx),
                        dim_size,
                        state.i64_type,
                    );
                    offsets.push(SliceParam::Dynamic(index));
                }
                offsets.extend(vec![SliceParam::Static(0); state.rest.len()]);
                let sizes: Vec<_> = vec![SliceParam::Static(1); depth]
                    .into_iter()
                    .chain(state.rest.iter().cloned())
                    .collect();
                let steps = vec![SliceParam::Static(1); sizes.len()];

                let mut update_offsets = vec![SliceParam::Static(0); sizes.len()];
                update_offsets[0] = SliceParam::Dynamic(position);
                let update = ExtractSliceOp::new(
                    ctx,
                    state.updates,
                    update_offsets,
                    sizes.clone(),
                    steps.clone(),
                );
                ins.append_op(ctx, &update);
                let insert = InsertSliceOp::new(
                    ctx,
                    update.get_result(ctx),
                    dests[0],
                    offsets,
                    sizes,
                    steps,
                );
                ins.append_op(ctx, &insert);
                vec![insert.get_result(ctx)]
            },
            state,
        );
        rewriter.append_op(ctx, &op);
        let result = op.get_operation().deref(ctx).get_result(0);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![result]);
        Ok(())
    }
}

/// Generate the element of a [lower_elementwise] result at one position:
///
/// `(ctx, inserter, state, position indices, operand elements at position) -> result element`
type ElementBuilder<S> = fn(&mut Context, &mut dyn Inserter, &S, &[Value], &[Value]) -> Value;

/// Lower the elementwise `op` on `operands` with ONNX broadcasting.
///
/// - tensor result: generate a `tensor.generate` (see [gen_elementwise]).
/// - scalar result: apply `build_element` to the scalar operands.
fn lower_elementwise<S>(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: &dyn Op,
    operands: Vec<Value>,
    build_element: ElementBuilder<S>,
    state: S,
) -> Result<()> {
    let result_type = op.get_operation().deref(ctx).get_result(0).get_type(ctx);
    let result = match TypedHandle::<RankedTensorType>::from_handle(result_type, ctx) {
        Ok(result_type) => {
            let result_shape = result_type.deref(ctx).shape().clone();
            let tensors: Vec<_> = operands
                .iter()
                .copied()
                .filter(|operand| ranked_tensor_type(ctx, *operand).is_some())
                .collect();
            let dynamic_dims =
                gen_broadcast_dynamic_dim_sizes(ctx, rewriter, &result_shape, &tensors);
            gen_elementwise(
                ctx,
                rewriter,
                (&operands, dynamic_dims, result_type),
                build_element,
                state,
            )
        }
        Err(_) => build_element(ctx, rewriter, &state, &[], &operands),
    };
    rewriter.replace_operation_with_values(ctx, op.get_operation(), vec![result]);
    Ok(())
}

/// Generate a `tensor.generate` of `result_type` with `dynamic_dim_sizes`.
///
/// The element at position `p` is computed as `build_element(p, operands[p])`,
/// where `operands[p]` reads each operand at `p` with ONNX broadcasting:
/// - a scalar operand is used as it is,
/// - a tensor operand of rank `k` is read at the last `k` indices of `p`,
///   using `0` as the index for each static size 1 dimension.
fn gen_elementwise<S>(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    (operands, dynamic_dim_sizes, result_type): (
        &[Value],
        Vec<Value>,
        TypedHandle<RankedTensorType>,
    ),
    build_element: ElementBuilder<S>,
    state: S,
) -> Value {
    /// Reader of one operand in the body.
    enum OperandReader {
        /// Scalar operand, used as it is at each position.
        Scalar(Value),
        /// Tensor operand, read with `tensor.extract`.
        Tensor {
            tensor: Value,
            element_type: TypeHandle,
            /// `tensor` dimension `d` is indexed with
            ///
            /// ```text
            /// match index_dims[d] {
            ///     Some(r) => position[r],
            ///     None => 0,
            /// }
            /// ```
            ///
            /// where `position` holds the indices of the result position.
            index_dims: Vec<Option<usize>>,
        },
    }

    let result_rank = result_type.deref(ctx).rank();
    let readers = operands
        .iter()
        .map(|&operand| match ranked_tensor_type(ctx, operand) {
            Some(tensor_type) => {
                let tensor_type = tensor_type.deref(ctx);
                let leading = result_rank - tensor_type.rank();
                OperandReader::Tensor {
                    tensor: operand,
                    element_type: tensor_type.element_type(),
                    index_dims: tensor_type
                        .shape()
                        .iter()
                        .enumerate()
                        .map(|(dim, size)| {
                            (!matches!(size, Dimension::Static(1))).then_some(leading + dim)
                        })
                        .collect(),
                }
            }
            None => OperandReader::Scalar(operand),
        })
        .collect();

    struct State<S> {
        readers: Vec<OperandReader>,
        build_element: ElementBuilder<S>,
        state: S,
    }
    let op = GenerateOp::new(
        ctx,
        dynamic_dim_sizes,
        result_type,
        |ctx, state, ins, positions| {
            let mut zero = None;
            let elements: Vec<Value> = state
                .readers
                .iter()
                .map(|reader| match reader {
                    OperandReader::Scalar(scalar) => *scalar,
                    OperandReader::Tensor {
                        tensor,
                        element_type,
                        index_dims,
                    } => {
                        let indices = index_dims
                            .iter()
                            .map(|dim| match dim {
                                Some(dim) => positions[*dim],
                                None => {
                                    *zero.get_or_insert_with(|| gen_index_constant(ctx, ins, 0))
                                }
                            })
                            .collect();
                        let extract = ExtractOp::new(ctx, *element_type, *tensor, indices);
                        ins.append_op(ctx, &extract);
                        extract.get_result(ctx)
                    }
                })
                .collect();
            (state.build_element)(ctx, ins, &state.state, &positions, &elements)
        },
        State {
            readers,
            build_element,
            state,
        },
    );
    rewriter.append_op(ctx, &op);
    op.get_result(ctx)
}

/// Lower [`op`](CompareOpInterface) to
/// - `llvm.fcmp <float_predicate>` for floats, and
/// - `llvm.icmp <integer_predicate>` for integers.
///
/// Also see [lower_elementwise].
fn lower_compare(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: &dyn CompareOpInterface,
    predicates: (FCmpPredicateAttr, ICmpPredicateAttr),
) -> Result<()> {
    let operands = vec![op.lhs(ctx), op.rhs(ctx)];
    lower_elementwise(
        ctx,
        rewriter,
        op,
        operands,
        |ctx, ins, (float_predicate, integer_predicate), _, elements| {
            let is_float =
                type_impls::<dyn FloatTypeInterface>(&*elements[0].get_type(ctx).deref(ctx));
            let compare = if is_float {
                let op = FCmpOp::new(ctx, float_predicate.clone(), elements[0], elements[1]);
                op.set_fast_math_flags(ctx, FastmathFlagsAttr::default());
                op.get_operation()
            } else {
                ICmpOp::new(ctx, integer_predicate.clone(), elements[0], elements[1])
                    .get_operation()
            };
            ins.append_operation(ctx, compare);
            compare.deref(ctx).get_result(0)
        },
        predicates,
    )
}

/// Lower elementwise float `op` to calls to `llvm.{intrinsic}.{f16,f32,f64}`.
///
/// Also see [lower_elementwise].
fn lower_float_intrinsic(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: &dyn FloatUnaryOpInterface,
    intrinsic: &'static str,
) -> Result<()> {
    let input = op.get_operand(ctx);
    let element_type = value_element_type(ctx, input.get_type(ctx))
        .expect("the verifier checks that the input has a float element type");
    let suffix = {
        let ty = element_type.deref(ctx);
        if ty.is::<FP16Type>() {
            "f16"
        } else if ty.is::<FP32Type>() {
            "f32"
        } else if ty.is::<FP64Type>() {
            "f64"
        } else {
            return Err(input_error_noloc!(OnnxToTensorErr::UnsupportedFloat(
                element_type.disp(ctx).to_string()
            )));
        }
    };
    let name: StringAttr = format!("llvm.{intrinsic}.{suffix}").into();
    let func_type = FuncType::get(ctx, element_type, vec![element_type], false);
    lower_elementwise(
        ctx,
        rewriter,
        op,
        vec![input],
        |ctx, ins, (name, func_type), _, elements| {
            let call = CallIntrinsicOp::new(ctx, name.clone(), *func_type, vec![elements[0]]);
            ins.append_op(ctx, &call);
            call.get_operation().deref(ctx).get_result(0)
        },
        (name, func_type),
    )
}

/// Generate `index` to integer `ty` conversion and return its result.
fn gen_index_to_integer(
    ctx: &mut Context,
    ins: &mut dyn Inserter,
    index: Value,
    ty: TypeHandle,
) -> Value {
    let i64_type: TypeHandle = IntegerType::get(ctx, 64, Signedness::Signless).into();
    let op = IndexToIntegerOp::new(ctx, index, i64_type);
    ins.append_op(ctx, &op);
    let value = op.get_result(ctx);
    if ty == i64_type {
        return value;
    }
    let trunc = TruncOp::new(ctx, value, ty);
    ins.append_op(ctx, &trunc);
    trunc.get_result(ctx)
}

/// Reshape `value` to `result_type` with `dynamic_dims` sizes.
fn reshape_with(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    value: Value,
    dynamic_dims: Vec<Value>,
    result_type: TypedHandle<RankedTensorType>,
) -> Value {
    if ranked_tensor_type(ctx, value) == Some(result_type) {
        return value;
    }
    let reshape = TensorReshapeOp::new(ctx, value, dynamic_dims, result_type);
    rewriter.append_op(ctx, &reshape);
    reshape.get_result(ctx)
}

impl DialectConversion for OnnxToTensor {
    fn can_convert_op(&self, ctx: &Context, op: Ptr<Operation>) -> bool {
        op_impls::<dyn ToTensorDialect>(&*Operation::get_op_dyn(op, ctx))
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        op: Ptr<Operation>,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        let op_dyn = Operation::get_op_dyn(op, ctx);
        let to_tensor_op = op_cast::<dyn ToTensorDialect>(&*op_dyn)
            .expect("can_convert_op matches operations implementing ToTensorDialect");
        to_tensor_op.rewrite(ctx, rewriter, operands_info)
    }
}

/// Lower an ONNX binary operation whose tensor, floating-point scalar, and
/// integer scalar variants differ only in the operation they construct.
///
/// Variants:
/// - Two tensors: broadcast both to the result shape.
/// - A tensor and a scalar: broadcast the tensor and splat the scalar.
/// - Two scalars: use `float_op` or `integer_op`.
///
/// ```text
/// %r = onnx.add %a, %b : tensor<2x3xf32>   // %a: tensor<2x3xf32>, %b: tensor<3xf32>
/// %q = onnx.add %a, %s : tensor<2x3xf32>   // %s: f32
/// %x = onnx.add %s, %t : f32
/// ```
///
/// becomes:
///
/// ```text
/// %b1 = tensor.broadcast %b : tensor<2x3xf32>
/// %r = tensor.add %a, %b1 : tensor<2x3xf32>
/// %s1 = tensor.splat %s : tensor<2x3xf32>
/// %q = tensor.add %a, %s1 : tensor<2x3xf32>
/// %x = llvm.fadd %s, %t : f32
/// ```
fn lower_binary_op<TensorOp: Op, FloatOp: Op, IntegerOp: Op>(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    source: &dyn BroadcastableBinaryOpInterface,
    tensor_op: fn(&mut Context, Value, Value) -> TensorOp,
    float_op: fn(&mut Context, Value, Value) -> FloatOp,
    integer_op: fn(&mut Context, Value, Value) -> IntegerOp,
) -> Result<()> {
    let (lhs, rhs) = (source.lhs(ctx), source.rhs(ctx));
    let result_type = source.result_type(ctx);
    let lhs_tensor = ranked_tensor_type(ctx, lhs);
    let rhs_tensor = ranked_tensor_type(ctx, rhs);
    let result = match (lhs_tensor, rhs_tensor) {
        (Some(_), Some(_)) => {
            let result_tensor = TypedHandle::<RankedTensorType>::from_handle(result_type, ctx)?;
            let (lhs, rhs) =
                if lhs_tensor == Some(result_tensor) && rhs_tensor == Some(result_tensor) {
                    (lhs, rhs)
                } else {
                    let result_shape = result_tensor.deref(ctx).shape().clone();
                    let dynamic_dims =
                        gen_broadcast_dynamic_dim_sizes(ctx, rewriter, &result_shape, &[lhs, rhs]);
                    (
                        broadcast_to_result(ctx, rewriter, lhs, &dynamic_dims, result_tensor),
                        broadcast_to_result(ctx, rewriter, rhs, &dynamic_dims, result_tensor),
                    )
                };
            gen_binary(ctx, rewriter, tensor_op, lhs, rhs)
        }
        (Some(_), None) | (None, Some(_)) => {
            let result_tensor = TypedHandle::<RankedTensorType>::from_handle(result_type, ctx)?;
            let (tensor, scalar) = if lhs_tensor.is_some() {
                (lhs, rhs)
            } else {
                (rhs, lhs)
            };
            let result_shape = result_tensor.deref(ctx).shape().clone();
            let dynamic_dims =
                gen_broadcast_dynamic_dim_sizes(ctx, rewriter, &result_shape, &[tensor]);
            let tensor = broadcast_to_result(ctx, rewriter, tensor, &dynamic_dims, result_tensor);
            let splat = SplatOp::new(ctx, scalar, dynamic_dims, result_tensor);
            let scalar_tensor = splat.get_result(ctx);
            rewriter.append_op(ctx, &splat);
            // Keep the operand order of the source operation.
            let (lhs, rhs) = if lhs_tensor.is_some() {
                (tensor, scalar_tensor)
            } else {
                (scalar_tensor, tensor)
            };
            gen_binary(ctx, rewriter, tensor_op, lhs, rhs)
        }
        (None, None) => {
            let lhs_type = lhs.get_type(ctx);
            let rhs_type = rhs.get_type(ctx);
            if type_impls::<dyn FloatTypeInterface>(&*lhs_type.deref(ctx))
                && type_impls::<dyn FloatTypeInterface>(&*rhs_type.deref(ctx))
            {
                gen_binary(ctx, rewriter, float_op, lhs, rhs)
            } else if lhs_type.deref(ctx).is::<IntegerType>()
                && rhs_type.deref(ctx).is::<IntegerType>()
            {
                gen_binary(ctx, rewriter, integer_op, lhs, rhs)
            } else {
                return Err(input_error!(
                    source.loc(ctx),
                    OnnxToTensorErr::UnsupportedBinary {
                        op: source.get_opid().to_string(),
                        lhs: lhs_type.disp(ctx).to_string(),
                        rhs: rhs_type.disp(ctx).to_string(),
                    }
                ));
            }
        }
    };
    rewriter.replace_operation_with_values(ctx, source.get_operation(), vec![result]);
    Ok(())
}

/// Lower elementwise unary float `op` to tensor op `T`.
///
/// A scalar operand goes through a rank-0 tensor.
///
/// ```text
/// %r = onnx.exp %t : tensor<2x3xf32>
/// %s = onnx.exp %x : f32
/// ```
///
/// becomes:
///
/// ```text
/// %r = tensor.exp %t : tensor<2x3xf32>
///
/// %x_t = tensor.splat %x : tensor<f32>
/// %r_t = tensor.exp %x_t : tensor<f32>
/// %s = tensor.extract %r_t[] : f32
/// ```
fn lower_float_unary<T: ElementWiseUnaryTensorOpInterface>(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: &dyn FloatUnaryOpInterface,
) -> Result<()> {
    let input = op.get_operand(ctx);
    let input_type = input.get_type(ctx);
    let result = if ranked_tensor_type(ctx, input).is_some() {
        let tensor_op = T::new(ctx, input);
        rewriter.append_op(ctx, &tensor_op);
        tensor_op.get_result(ctx)
    } else {
        let tensor_type = RankedTensorType::get(ctx, input_type, Shape::default());
        let splat = SplatOp::new(ctx, input, vec![], tensor_type);
        rewriter.append_op(ctx, &splat);
        let tensor_op = T::new(ctx, splat.get_result(ctx));
        rewriter.append_op(ctx, &tensor_op);
        let extract = ExtractOp::new(ctx, input_type, tensor_op.get_result(ctx), vec![]);
        rewriter.append_op(ctx, &extract);
        extract.get_result(ctx)
    };
    rewriter.replace_operation_with_values(ctx, op.get_operation(), vec![result]);
    Ok(())
}

/// Extend the spatial dimensions of `input` (of shape `[N, C, x...]`) by `pads`,
/// filled with the scalar `value`.
///
/// ```text
/// %p = pad %t, begin [1, 0], end [2, 0]   // %t: tensor<?x3x4x4xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %n = tensor.dim %t, 0
/// %dest = tensor.splat %value, %n : tensor<?x3x7x4xf32>
/// %p = tensor.insert_slice %t into %dest [0, 0, 1, 0] [%n, 3, 4, 4] [1, 1, 1, 1]
/// ```
fn pad_input(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    input: Value,
    pads: &PadsAttr,
    value: Value,
) -> Value {
    if !pads.has_padding() {
        return input;
    }
    let input_type = ranked_tensor_type(ctx, input).expect("a window op input must be ranked");
    let (element_type, input_shape) = {
        let input_type = input_type.deref(ctx);
        (input_type.element_type(), input_type.shape().clone())
    };
    let mut padded_shape = input_shape[..2].to_vec();
    padded_shape.extend(pads.padded_shape(&input_shape[2..]));

    // The size of each input dimension, and of each dynamic padded dimension.
    let mut sizes = Vec::with_capacity(input_shape.rank());
    let mut dynamic_dims = Vec::new();
    for (dim, size) in input_shape.iter().enumerate() {
        match size {
            Dimension::Static(size) => sizes.push(SliceParam::Static(*size)),
            Dimension::Dynamic => {
                let size = gen_dim_size(ctx, rewriter, input, dim);
                sizes.push(SliceParam::Dynamic(size));
                let padded_size = match dim.checked_sub(2) {
                    Some(i) if pads.begin[i] + pads.end[i] != 0 => {
                        let pad = IndexConstantOp::new(ctx, pads.begin[i] + pads.end[i]);
                        rewriter.append_op(ctx, &pad);
                        let add = IndexAddOp::new(ctx, size, pad.get_result(ctx));
                        rewriter.append_op(ctx, &add);
                        add.get_result(ctx)
                    }
                    _ => size,
                };
                dynamic_dims.push(padded_size);
            }
        }
    }
    let padded_type = RankedTensorType::get(ctx, element_type, padded_shape);
    let dest = SplatOp::new(ctx, value, dynamic_dims, padded_type);
    rewriter.append_op(ctx, &dest);

    let offsets = [0, 0]
        .into_iter()
        .chain(pads.begin.iter().copied())
        .map(SliceParam::Static)
        .collect();
    let steps = vec![SliceParam::Static(1); input_shape.rank()];
    let insert = InsertSliceOp::new(ctx, input, dest.get_result(ctx), offsets, sizes, steps);
    rewriter.append_op(ctx, &insert);
    insert.get_result(ctx)
}

/// Generate code for `lhs + rhs`, folding static values.
fn gen_slice_param_add(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    lhs: &SliceParam,
    rhs: &SliceParam,
) -> SliceParam {
    match (lhs, rhs) {
        (SliceParam::Static(lhs), SliceParam::Static(rhs)) => SliceParam::Static(lhs + rhs),
        (SliceParam::Static(0), other) | (other, SliceParam::Static(0)) => other.clone(),
        _ => {
            let lhs = materialize_slice_param(ctx, rewriter, lhs);
            let rhs = materialize_slice_param(ctx, rewriter, rhs);
            let add = IndexAddOp::new(ctx, lhs, rhs);
            rewriter.append_op(ctx, &add);
            SliceParam::Dynamic(add.get_result(ctx))
        }
    }
}

/// Generate a `[1, 1, y...]` constant with the [`count`](AveragePoolOp::window_element_counts)
/// of each window of `op`.
fn gen_window_element_counts(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: &AveragePoolOp,
) -> Result<Value> {
    let Some(dim_counts) = op.window_element_counts(ctx) else {
        return input_err!(op.loc(ctx), OnnxToTensorErr::DynamicElementCounts);
    };
    let element_type = value_element_type(ctx, op.result_type(ctx))
        .expect("WindowOpInterface ensures a ranked result");
    // Counts in row-major order.
    let mut counts = vec![1];
    for dim_counts in &dim_counts {
        counts = counts
            .iter()
            .flat_map(|outer| dim_counts.iter().map(move |count| outer * count))
            .collect();
    }
    if counts.iter().all(|count| *count == counts[0]) {
        // This is a splat.
        counts.truncate(1);
    }
    let mut bytes = Vec::new();
    for count in counts {
        bytes.extend(float_bytes(ctx, element_type, count)?);
    }
    let shape: Shape = [1, 1]
        .into_iter()
        .chain(dim_counts.iter().map(Vec::len))
        .map(Dimension::Static)
        .collect();
    let ty = RankedTensorType::get(ctx, element_type, shape);
    let ty = ShapedTypeHandle::from_handle(ty.into(), ctx)?;
    let op = TensorConstantOp::new(ctx, DenseElementsAttr::new(ctx, ty, bytes)?);
    rewriter.append_op(ctx, &op);
    Ok(op.get_result(ctx))
}

/// Get the little-endian bytes of `value`, rounded to the float type `element_type`.
fn float_bytes(ctx: &Context, element_type: TypeHandle, value: usize) -> Result<Vec<u8>> {
    let value = value as u128;
    let ty = element_type.deref(ctx);
    let (bits, size) = if ty.is::<FP16Type>() {
        (Half::from_u128(value).value.to_bits(), 2)
    } else if ty.is::<FP32Type>() {
        (Single::from_u128(value).value.to_bits(), 4)
    } else if ty.is::<FP64Type>() {
        (Double::from_u128(value).value.to_bits(), 8)
    } else {
        return Err(input_error_noloc!(OnnxToTensorErr::UnsupportedFloat(
            element_type.disp(ctx).to_string()
        )));
    };
    Ok(bits.to_le_bytes()[..size].to_vec())
}

/// Generate accumulator for a window op: a splat of `value` with `result_type`
/// (of shape `[N, C', y...]`), where
/// - `N` is the size of dimension 0 of `input`, and
/// - `C'` is the size of the output channels `channels`.
///
/// The spatial sizes `y...` of `result_type` must be static.
fn gen_window_accum(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    (input, channels): (Value, Value),
    value: Value,
    result_type: TypedHandle<RankedTensorType>,
) -> Value {
    let shape = result_type.deref(ctx).shape().clone();
    assert!(
        shape[2..]
            .iter()
            .all(|dim| matches!(dim, Dimension::Static(_))),
        "a window op result must have static spatial sizes"
    );
    let mut dynamic_dims = Vec::new();
    if matches!(shape[0], Dimension::Dynamic) {
        dynamic_dims.push(gen_dim_size(ctx, rewriter, input, 0));
    }
    if matches!(shape[1], Dimension::Dynamic) {
        dynamic_dims.push(channels);
    }
    let splat = SplatOp::new(ctx, value, dynamic_dims, result_type);
    rewriter.append_op(ctx, &splat);
    splat.get_result(ctx)
}

/// Lower `source` to `tensor.reduce <kind>`, with an accumulator that starts at `identity`.
///
/// ```text
/// %r = onnx.reduce_<op> %t [1] keepdims=false : tensor<2xf32>   // %t: tensor<2x3xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %identity = builtin.constant <identity of kind> : f32
/// %init = tensor.splat %identity : tensor<2x1xf32>
/// %reduced = tensor.reduce <kind> [1] %t, %init : tensor<2x1xf32>
/// %r = tensor.reshape %reduced : tensor<2xf32>   // only without `keepdims`
/// ```
fn lower_reduce(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    source: &dyn ReduceOpInterface,
    kind: ReductionKindAttr,
    identity: fn(&mut Context, &mut DialectConversionRewriter, TypeHandle) -> Result<Value>,
) -> Result<()> {
    let result_type = TypedHandle::<RankedTensorType>::from_handle(source.result_type(ctx), ctx)?;
    let input = source.get_operand(ctx);
    let input_type = ranked_tensor_type(ctx, input).expect("onnx reductions have a tensor input");

    let reduced_dims = source.reduced_dims(ctx);
    let (element_type, accum_shape) = {
        let input_type = input_type.deref(ctx);
        (
            input_type.element_type(),
            reduced_shape(input_type.shape(), &reduced_dims),
        )
    };
    let init = identity(ctx, rewriter, element_type)?;
    // The accumulator has the size of each unreduced input dimension.
    let dynamic_dims = gen_broadcast_dynamic_dim_sizes(ctx, rewriter, &accum_shape, &[input]);
    let accum_type = RankedTensorType::get(ctx, element_type, accum_shape);
    let accum = SplatOp::new(ctx, init, dynamic_dims, accum_type);
    rewriter.append_op(ctx, &accum);

    let reduce = TensorReduceOp::new(ctx, kind, reduced_dims, input, accum.get_result(ctx));
    rewriter.append_op(ctx, &reduce);
    let result = reshape_to(ctx, rewriter, reduce.get_result(ctx), result_type);
    rewriter.replace_operation_with_values(ctx, source.get_operation(), vec![result]);
    Ok(())
}

/// Generate the binary operation `new_op(lhs, rhs)` and return its result.
fn gen_binary<T: Op>(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    new_op: fn(&mut Context, Value, Value) -> T,
    lhs: Value,
    rhs: Value,
) -> Value {
    let op = new_op(ctx, lhs, rhs);
    let result = op.get_operation().deref(ctx).get_result(0);
    rewriter.append_op(ctx, &op);
    result
}

fn ranked_tensor_type(
    ctx: &Context,
    value: pliron::value::Value,
) -> Option<TypedHandle<RankedTensorType>> {
    TypedHandle::from_handle(value.get_type(ctx), ctx).ok()
}

/// Broadcast `value` to `result_type`, unless `value` already has that type.
///
/// `result_type`'s dynamic dimension sizes are set to `dynamic_dims`.
fn broadcast_to_result(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    value: Value,
    dynamic_dims: &[Value],
    result_type: TypedHandle<RankedTensorType>,
) -> Value {
    if ranked_tensor_type(ctx, value) == Some(result_type) {
        return value;
    }
    broadcast_to(ctx, rewriter, value, dynamic_dims.to_vec(), result_type)
}

/// Broadcast `value` to `result_type`.
///
/// `result_type`'s dynamic dimension sizes are set to `dynamic_dims`.
fn broadcast_to(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    value: Value,
    dynamic_dims: Vec<Value>,
    result_type: TypedHandle<RankedTensorType>,
) -> Value {
    let broadcast = TensorBroadcastOp::new(ctx, value, dynamic_dims, result_type);
    let result = broadcast.get_result(ctx);
    rewriter.append_op(ctx, &broadcast);
    result
}

/// Generate code for the dynamic dimension sizes of the batched matrix `shape` and return them.
///
/// The code computes:
/// - a batch dimension size as the broadcast of the aligned `opd_matrices` batch dimension sizes
/// - the row or column dimension size as the size of `row_dim` or `col_dim`
fn gen_matmul_dynamic_dim_sizes(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    shape: &[Dimension],
    opd_matrices: (Value, Value),
    // (tensor, dimension) pairs
    (row_dim, col_dim): ((Value, usize), (Value, usize)),
) -> Vec<Value> {
    let batch_rank = shape.len() - 2;
    let matrix_batch_rank = |ctx: &Context, matrix: Value| {
        ranked_tensor_type(ctx, matrix)
            .expect("a matrix product operand is a tensor")
            .deref(ctx)
            .rank()
            - 2
    };
    let matrix_batch_ranks = [
        (opd_matrices.0, matrix_batch_rank(ctx, opd_matrices.0)),
        (opd_matrices.1, matrix_batch_rank(ctx, opd_matrices.1)),
    ];
    let dynamic = shape
        .iter()
        .enumerate()
        .filter(|(_, size)| matches!(size, Dimension::Dynamic))
        .map(|(dim, _)| dim)
        .collect::<Vec<_>>();
    dynamic
        .into_iter()
        .map(|dim| match dim.checked_sub(batch_rank) {
            Some(0) => gen_dim_size(ctx, rewriter, row_dim.0, row_dim.1),
            Some(1) => gen_dim_size(ctx, rewriter, col_dim.0, col_dim.1),
            Some(_) => unreachable!("a batched matrix has only two matrix dimensions"),
            None => {
                // The batch dimensions of each matrix are aligned with the trailing
                // batch dimensions of `shape`.
                let candidates = matrix_batch_ranks
                    .iter()
                    .filter_map(|&(matrix, matrix_batch_rank)| {
                        (dim + matrix_batch_rank)
                            .checked_sub(batch_rank)
                            .map(|matrix_dim| (matrix, matrix_dim))
                    })
                    .collect::<Vec<_>>();
                gen_broadcast_dim_size(ctx, rewriter, &candidates)
            }
        })
        .collect()
}

/// Reshape `value` to `result_type`, unless `value` already has that type.
///
/// Only static size 1 dimensions can be inserted or removed.
fn reshape_to(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    value: Value,
    result_type: TypedHandle<RankedTensorType>,
) -> Value {
    let value_type = ranked_tensor_type(ctx, value).expect("only a tensor can be reshaped");
    if value_type == result_type {
        return value;
    }
    let not_one = |shape: &[Dimension]| {
        shape
            .iter()
            .enumerate()
            .filter(|(_, size)| !matches!(size, Dimension::Static(1)))
            .map(|(dim, size)| (dim, size.clone()))
            .collect::<Vec<_>>()
    };
    let value_dims = not_one(value_type.deref(ctx).shape());
    let result_dims = not_one(result_type.deref(ctx).shape());
    assert_eq!(
        value_dims.len(),
        result_dims.len(),
        "reshape_to can only insert or remove static size 1 dimensions"
    );
    let dynamic_dims = value_dims
        .iter()
        .zip(&result_dims)
        .filter(|(_, (_, result_size))| matches!(result_size, Dimension::Dynamic))
        .map(|((value_dim, _), _)| gen_dim_size(ctx, rewriter, value, *value_dim))
        .collect();
    let reshape = TensorReshapeOp::new(ctx, value, dynamic_dims, result_type);
    rewriter.append_op(ctx, &reshape);
    reshape.get_result(ctx)
}

/// Build a builtin constant zero of the scalar type `element_type`.
fn zero_scalar(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    element_type: TypeHandle,
) -> Result<Value> {
    let zero = {
        let element = DenseElementTypeHandle::from_handle(element_type, ctx)?;
        let element = element.deref(ctx);
        element.element_attr(ctx, &vec![0u8; element.element_size()])
    };
    let op = BuiltinConstantOp::new(ctx, zero);
    rewriter.append_op(ctx, &op);
    Ok(op.get_result(ctx))
}

/// Build `element_ty`'s lowest value as a `builtin.constant`.
///
/// - `-inf` for a float
/// - 0 for an unsigned integer
/// - the most negative value for a signed or signless integer.
fn lowest_scalar(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    element_type: TypeHandle,
) -> Result<Value> {
    let lowest: Box<dyn TypedAttrInterface> = {
        let ty = element_type.deref(ctx);
        if ty.is::<FP16Type>() {
            Box::new(FPHalfAttr(-Half::INFINITY))
        } else if ty.is::<FP32Type>() {
            Box::new(FPSingleAttr(-Single::INFINITY))
        } else if ty.is::<FP64Type>() {
            Box::new(FPDoubleAttr(-Double::INFINITY))
        } else if let Some(int_ty) = ty.downcast_ref::<IntegerType>() {
            let width = NonZero::new(int_ty.width() as usize)
                .expect("an integer must have a non-zero bitwidth");
            let lowest = if int_ty.signedness() == Signedness::Unsigned {
                APInt::zero(width)
            } else {
                APInt::imin(width)
            };
            let int_ty = TypedHandle::<IntegerType>::from_handle(element_type, ctx)?;
            Box::new(IntegerAttr::new(int_ty, lowest))
        } else {
            return Err(input_error_noloc!(OnnxToTensorErr::NoLowestValue(
                element_type.disp(ctx).to_string()
            )));
        }
    };
    let op = BuiltinConstantOp::new(ctx, lowest);
    rewriter.append_op(ctx, &op);
    Ok(op.get_result(ctx))
}
