// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The plironnx contributors

//! Build ONNX dialect IR from a topologically ordered burn-onnx graph.

use std::path::Path;

use onnx_ir::{
    ArgType, Argument, DType, DataId, Node, OnnxGraph, OnnxGraphBuilder, TensorData, TensorDataExt,
    ValueSource,
    node::{
        attention::AttentionNode,
        batch_norm::BatchNormConfig,
        constant_of_shape::ConstantOfShapeShape,
        expand::ExpandConfig,
        padding::{AutoPad, PaddingConfig1d, PaddingConfig2d},
        range::{RangeInput, RangeNode},
        reduce::{ReduceAxes, ReduceConfig},
        reshape::ReshapeInput,
        scatter_nd::ScatterNDReduction,
        slice::SliceInput,
        trilu::TriluDiagonal,
        unsqueeze::UnsqueezeConfig,
    },
};

use pliron::{
    builtin::{
        attributes::TypeAttr,
        op_interfaces::{OneResultInterface, SingleBlockRegionInterface},
        ops::{FuncOp, ModuleOp},
        types::FunctionType,
    },
    context::Context,
    identifier::Identifier,
    input_err_noloc, input_error_noloc,
    irbuild::{
        inserter::{IRInserter, Inserter},
        listener::DummyListener,
    },
    irfmt::printers::{enclosed, iter_with_sep_by},
    op::Op,
    printable::{ListSeparator, Printable},
    result::Result,
    r#type::{TypeHandle, Typed, TypedHandle},
    utils::table::HMap,
    value::Value,
};

use crate::onnx::{
    attributes::{constant_value_attr, constant_value_attr_from_bytes},
    dim_sizes::{
        DimSizeProduct, gen_add, gen_dim_size, gen_div_ceil, gen_index_constant, gen_min,
        gen_slice_sizes,
    },
    ops::{
        AddOp, AveragePoolOp, CastOp, CompareOpInterface, ConcatOp, ConstantOp, ConvOp, CosOp,
        DivOp, EqualOp, ErfOp, ExpOp, FloatUnaryOpInterface, GatherOp, GreaterOp, LogOp, MatMulOp,
        MaxPoolOp, MulOp, PadsAttr, RangeOp, ReduceMaxOp, ReduceSumOp, ReluOp, ReshapeOp, ReturnOp,
        ScatterNDOp, SinOp, SqrtOp, SubOp, TransposeOp, TriluOp, WhereOp, concat_shape,
        gather_shape, matmul_shapes, onnx_reduced_shape,
    },
    types::{
        arg_dtype, arg_type_to_type, dtype_to_type, is_arg_element_signed, is_arg_element_unsigned,
        value_element_type, value_shape,
    },
};
use pliron_common_dialects::index::ops::IndexToIntegerOp;
use pliron_tensor::memref::ops::SliceParam;
use pliron_tensor::memref::type_interfaces::{Dimension, MultiDimensionalType, Shape, ShapedType};
use pliron_tensor::tensor::attributes::{
    CastSignednessAttr, ConvParamsAttr, PoolParamsAttr, WindowParamsAttr,
};
use pliron_tensor::tensor::ops::{BroadcastOp, ExtractSliceOp, SplatOp, window_count};
use pliron_tensor::tensor::types::{RankedTensorType, broadcast_shapes, can_broadcast_to};

type OpInserter = IRInserter<DummyListener>;

#[derive(Debug, thiserror::Error)]
pub enum FromOnnxGraphErr {
    #[error("The ONNX operator `{0}` is not supported")]
    UnsupportedNode(String),
    #[error("The ONNX value `{0}` has no definition")]
    UndefinedValue(String),
    #[error("The ONNX value `{0}` has more than one definition in the same scope")]
    DuplicateValue(String),
    #[error("The node `{node}` has {got} input(s), but it must have {expected}")]
    NumInputs {
        node: String,
        expected: usize,
        got: usize,
    },
    #[error("The node `{node}` has {got} output(s), but it must have {expected}")]
    NumOutputs {
        node: String,
        expected: usize,
        got: usize,
    },
    #[error("The input `{0}` of the node `{1}` is optional. An optional input is not supported")]
    OptionalInput(String, String),
    #[error("The argument `{0}` must hold a constant, but it has no data")]
    MissingConstantData(String),
    #[error("The argument `{0}` of the node `{1}` must be a 2-D tensor")]
    NotAMatrix(String, String),
    #[error("The shape input `{name}` of the node `{node}` must be computed from tensor shapes")]
    NotAShapeValue { name: String, node: String },
    #[error(
        "The node `{node}` uses the shape value `{name}` as a tensor or a scalar, \
         which is not supported"
    )]
    ShapeValueAsOperand { name: String, node: String },
    #[error("The node `{0}` must select elements of a shape value with constant indices")]
    DynamicShapeIndex(String),
    #[error("The node `{0}` computes a shape value element that overflows a 64-bit integer")]
    ShapeValueOverflow(String),
    #[error("The node `{0}` compares shape values whose equality is not known at compile time")]
    UnknownShapeComparison(String),
    #[error("The node `{0}` selects shape value elements with a condition that is not constant")]
    UnknownShapeCondition(String),
    #[error("The node `{0}` has shape value operands whose lengths cannot be broadcast")]
    ShapeLengthMismatch(String),
    #[error("The node `{0}` needs a size that is not negative, but its size can be negative")]
    NegativeSize(String),
    #[error(
        "The node `{0}` compares unsigned integers or booleans for order, which is not supported"
    )]
    UnsignedIntegerCompare(String),
    #[error(
        "The node `{0}` needs integer start and limit values computed from shapes or constants, \
         and a positive constant delta"
    )]
    UnsupportedRange(String),
    #[error(
        "The node `{0}` must have a start that is a constant, or a runtime start of type int64"
    )]
    RangeStartType(String),
    #[error("The node `{0}` has a number of elements that cannot be computed at compile time")]
    UnknownRangeSize(String),
    #[error("The node `{node}` cannot expand the input shape <{input}> to the shape {target}")]
    NotExpandable {
        node: String,
        input: Shape,
        target: String,
    },
    #[error("The node `{0}` needs a compile-time diagonal offset")]
    DynamicTriluDiagonal(String),
    #[error("The node `{0}` uses a reduction, which is not supported")]
    UnsupportedScatterReduction(String),
    #[error("The node `{node}` uses an Attention feature that is not supported: {feature}")]
    UnsupportedAttention { node: String, feature: String },
    #[error("The node `{node}` selects element {index} of a shape value of length {len}")]
    ShapeIndexOutOfBounds {
        node: String,
        index: i64,
        len: usize,
    },
    #[error(
        "The node `{node}` reshapes to {result}, but the sizes of its dynamic dimensions \
         cannot be computed"
    )]
    DynamicReshapeResult { node: String, result: String },
    #[error("The node `{0}` divides unsigned integers, which is not supported")]
    UnsignedIntegerDiv(String),
    #[error("The node `{0}` applies Relu to unsigned integers, which ONNX does not permit")]
    UnsignedIntegerRelu(String),
    #[error(
        "The node `{0}` takes the maximum of unsigned integers or booleans, which is not supported"
    )]
    UnsignedIntegerMax(String),
    #[error("The node `{node}` uses auto_pad {auto_pad}, which is not supported")]
    UnsupportedAutoPad { node: String, auto_pad: String },
    #[error("The node `{0}` needs an input with static spatial sizes")]
    DynamicSpatialSizes(String),
    #[error("The window of the node `{0}` does not fit in its padded input")]
    WindowTooLarge(String),
    #[error("The inputs of the node `{node}` cannot be concatenated along axis {axis}")]
    NotConcatenable { node: String, axis: usize },
    #[error("The node `{0}` needs compile-time reduction axes")]
    DynamicReduceAxes(String),
    #[error("The node `{0}` computes the mean of non-float elements, which is not supported")]
    NonFloatMean(String),
    #[error(
        "The node `{0}` needs the constant 2 as its exponent. Other exponents are not supported"
    )]
    UnsupportedExponent(String),
    #[error("The node `{0}` needs compile-time axes")]
    DynamicUnsqueezeAxes(String),
    #[error(
        "The node `{0}` needs compile-time axes and steps, \
         and one start, end, axis and step for each sliced dimension"
    )]
    InvalidSliceParams(String),
    #[error("The node `{node}` slices with the step {step}, but only positive steps are supported")]
    UnsupportedSliceStep { node: String, step: i64 },
    #[error(
        "The node `{node}` slices dimension {dim} with a start or an end that must be \
         subtracted from a runtime size, which is not supported"
    )]
    UnsupportedSliceBound { node: String, dim: usize },
    #[error("The input of the node `{0}` must be a tensor")]
    NotATensor(String),
    #[error(
        "The node `{node}` scales {dtype} elements by {scale}, \
         which is not a value of that element type"
    )]
    ScaleNotRepresentable {
        node: String,
        dtype: String,
        scale: f32,
    },
    #[error("The node `{node}` has a bias of shape {bias}, which does not broadcast to {result}")]
    BiasNotBroadcastable {
        node: String,
        bias: String,
        result: String,
    },
    #[error(
        "The node `{node}` normalizes an input of type {input} with a parameter of type {param}, \
         but needs an input of rank at least 2 and a parameter of rank 1"
    )]
    ChannelParamShape {
        node: String,
        input: String,
        param: String,
    },
    #[error(
        "The node `{node}` declares the result shape <{declared}>, \
        but its operands give <{inferred}>"
    )]
    ShapeConflict {
        node: String,
        declared: Shape,
        inferred: Shape,
    },
}

/// Runtime size of a ranked `tensor`'s dynamic `dim`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorDimSize {
    pub tensor: Value,
    pub dim: usize,
}

impl TensorDimSize {
    /// Generate code to compute `self` as an index, and return it.
    fn gen_value(&self, ctx: &mut Context, ins: &mut OpInserter) -> Value {
        gen_dim_size(ctx, ins, self.tensor, self.dim)
    }
}

/// Element of a [Definition::Shape].
#[derive(Debug, Clone)]
pub enum ShapeElement {
    /// Compile time known Integer
    Constant(i64),
    /// Runtime size of a dimension.
    DimSize(TensorDimSize),
    /// `constant` + sum of `dims`.
    Sum {
        constant: i64,
        dims: Vec<TensorDimSize>,
    },
}

impl ShapeElement {
    /// Size of a ranked `tensor`'s `dim`, given its `dim_type`.
    fn of_dim(tensor: Value, dim: usize, dim_type: &Dimension) -> Self {
        match dim_type {
            Dimension::Static(size) => ShapeElement::Constant(*size as i64),
            Dimension::Dynamic => ShapeElement::DimSize(TensorDimSize { tensor, dim }),
        }
    }

    /// `constant` + sum of `dims`, in its simplest form.
    fn from_terms(constant: i64, dims: Vec<TensorDimSize>) -> Self {
        match (constant, &dims[..]) {
            (_, []) => ShapeElement::Constant(constant),
            (0, &[dim_size]) => ShapeElement::DimSize(dim_size),
            _ => ShapeElement::Sum { constant, dims },
        }
    }

    /// `self` separated out into a constant term and runtime dimension sizes.
    fn terms(&self) -> (i64, Vec<TensorDimSize>) {
        match self {
            ShapeElement::Constant(constant) => (*constant, vec![]),
            ShapeElement::DimSize(dim_size) => (0, vec![*dim_size]),
            ShapeElement::Sum { constant, dims } => (*constant, dims.clone()),
        }
    }

    /// Lowest value of `self`.
    ///
    /// This is just `self`'s [constant term](Self::terms)
    /// since the runtime dimension sizes are non-negative.
    fn lower_bound(&self) -> i64 {
        self.terms().0
    }

    /// `self + other`.
    ///
    /// Returns `None` on constant terms overflow.
    fn checked_add(&self, other: &Self) -> Option<Self> {
        let (constant, mut dims) = self.terms();
        let (other_constant, other_dims) = other.terms();
        dims.extend(other_dims);
        Some(Self::from_terms(
            constant.checked_add(other_constant)?,
            dims,
        ))
    }

    /// `self - other`.
    ///
    /// Returns `None` if
    /// - a runtime size of `other` is not a term of `self`, or
    /// - the constant terms overflow.
    fn checked_sub(&self, other: &Self) -> Option<Self> {
        let (constant, mut dims) = self.terms();
        let (other_constant, other_dims) = other.terms();
        for other_dim in other_dims {
            let position = dims.iter().position(|dim| *dim == other_dim)?;
            dims.remove(position);
        }
        Some(Self::from_terms(
            constant.checked_sub(other_constant)?,
            dims,
        ))
    }

    /// Generate code to compute `self` as an index, and return it.
    ///
    /// Returns `None` if `self`'s constant term is negative.
    fn gen_index(&self, ctx: &mut Context, ins: &mut OpInserter) -> Option<Value> {
        let (constant, dims) = self.terms();
        let constant = usize::try_from(constant).ok()?;
        let mut sum = None;
        for dim_size in dims {
            let size = dim_size.gen_value(ctx, ins);
            sum = Some(match sum {
                None => size,
                Some(sum) => gen_add(ctx, ins, sum, size),
            });
        }
        Some(match sum {
            None => gen_index_constant(ctx, ins, constant),
            Some(sum) if constant == 0 => sum,
            Some(sum) => {
                let constant = gen_index_constant(ctx, ins, constant);
                gen_add(ctx, ins, sum, constant)
            }
        })
    }

    /// `self`'s value when it is a compile time constant.
    fn constant(&self) -> Option<i64> {
        match self {
            ShapeElement::Constant(constant) => Some(*constant),
            _ => None,
        }
    }
}

/// Two elements are equal when they have
/// - the same constant term and
/// - the same runtime sizes in any order
impl PartialEq for ShapeElement {
    fn eq(&self, other: &Self) -> bool {
        let (constant, mut dims) = self.terms();
        let (other_constant, other_dims) = other.terms();
        if constant != other_constant || dims.len() != other_dims.len() {
            return false;
        }
        other_dims.iter().all(|other_dim| {
            dims.iter()
                .position(|dim| dim == other_dim)
                .map(|position| dims.swap_remove(position))
                .is_some()
        })
    }
}

impl Eq for ShapeElement {}

/// Definition of an ONNX name.
#[derive(Debug, Clone)]
pub enum Definition {
    /// Value in the generated IR.
    Value(Value),
    /// Elements of a [shape](ArgType::Shape), or the only element of a scalar extracted from one.
    Shape(Vec<ShapeElement>),
}

/// Values defined in one scope of [ValueScopes].
#[derive(Default)]
struct Scope {
    /// ONNX names mapped to their definitions.
    names: HMap<String, Definition>,
    /// Static constant data IDs mapped to their materialized pliron values.
    statics: HMap<DataId, Value>,
}

/// Scoped ONNX names and static constants.
#[derive(Default)]
pub struct ValueScopes {
    scopes: Vec<Scope>,
}

impl ValueScopes {
    /// Start with one empty scope.
    pub fn new() -> Self {
        ValueScopes {
            scopes: vec![Scope::default()],
        }
    }

    /// Enter a nested scope.
    pub fn push(&mut self) {
        self.scopes.push(Scope::default());
    }

    /// Leave the current nested scope.
    pub fn pop(&mut self) {
        assert!(self.scopes.len() > 1, "cannot remove the outermost scope");
        self.scopes.pop();
    }

    /// Insert in the current scope, rejecting duplicate definitions.
    pub fn insert(&mut self, name: &str, definition: Definition) -> Result<()> {
        if self
            .current()
            .names
            .insert(name.to_string(), definition)
            .is_some()
        {
            return input_err_noloc!(FromOnnxGraphErr::DuplicateValue(name.to_string()));
        }
        Ok(())
    }

    /// Look up a definition, starting from the innermost scope.
    pub fn lookup(&self, name: &str) -> Option<&Definition> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.names.get(name))
    }

    /// Insert the materialized static constant `id` in the current scope.
    pub fn insert_static(&mut self, id: DataId, value: Value) {
        self.current().statics.insert(id, value);
    }

    /// Look up the static constant `id`, starting from the innermost scope.
    pub fn lookup_static(&self, id: DataId) -> Option<Value> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.statics.get(&id).copied())
    }

    /// The innermost scope.
    fn current(&mut self) -> &mut Scope {
        self.scopes
            .last_mut()
            .expect("the stack always has one scope or more")
    }
}

/// Parse an ONNX model file into its [`OnnxGraph`] intermediate representation.
pub fn parse_onnx_file(path: impl AsRef<Path>) -> Result<OnnxGraph> {
    OnnxGraphBuilder::new()
        .parse_file(path)
        .map_err(|err| input_error_noloc!(err))
}

/// Wrap the graph in a module containing one function.
pub fn build_module(
    ctx: &mut Context,
    graph: &OnnxGraph,
    module_name: &str,
    func_name: &str,
) -> Result<ModuleOp> {
    let module = ModuleOp::new(ctx, to_identifier(module_name)?);
    let func = build_func(ctx, graph, func_name)?;
    module.append_operation(ctx, func.get_operation(), 0);
    Ok(module)
}

/// Build a function with parameters and results in graph input/output order.
pub fn build_func(ctx: &mut Context, graph: &OnnxGraph, func_name: &str) -> Result<FuncOp> {
    let arg_types = graph
        .inputs
        .iter()
        .map(|input| arg_type_to_type(ctx, &input.ty))
        .collect::<Result<Vec<TypeHandle>>>()?;
    // We don't set the result types until a little later, when the graph outputs are known.
    let func_ty = FunctionType::get(ctx, arg_types.clone(), vec![]);
    let func = FuncOp::new(ctx, to_identifier(func_name)?, func_ty);

    let entry = func.get_entry_block(ctx);
    let mut ins = OpInserter::new_at_block_end(entry);
    let mut scopes = ValueScopes::new();

    for (idx, input) in graph.inputs.iter().enumerate() {
        let arg = entry.deref(ctx).get_argument(idx);
        name_value(ctx, arg, &input.name);
        scopes.insert(&input.name, Definition::Value(arg))?;
    }

    build_nodes(ctx, &mut ins, &mut scopes, graph)?;

    let outputs = graph
        .outputs
        .iter()
        .map(|output| resolve_operand(ctx, &mut ins, &mut scopes, output, "<graph output>"))
        .collect::<Result<Vec<Value>>>()?;
    // Compute the result types now, from the outputs' refined types.
    let result_types = outputs.iter().map(|output| output.get_type(ctx)).collect();
    let func_ty = FunctionType::get(ctx, arg_types, result_types);
    func.set_attr_builtin_func_type(ctx, TypeAttr::new(func_ty.into()));
    let ret = ReturnOp::new(ctx, outputs);
    ins.append_op(ctx, &ret);

    Ok(func)
}

/// Materialize graph nodes and record each produced value.
fn build_nodes(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    graph: &OnnxGraph,
) -> Result<()> {
    for node in &graph.nodes {
        if let Some(elements) = build_shape_node(ctx, ins, scopes, node)? {
            scopes.insert(&node.outputs()[0].name, Definition::Shape(elements))?;
            continue;
        }
        let results = build_node(ctx, ins, scopes, node)?;
        for (output, result) in node.outputs().iter().zip(results) {
            name_value(ctx, result, &output.name);
            scopes.insert(&output.name, Definition::Value(result))?;
        }
    }
    Ok(())
}

/// Compute the elements of `node`'s result shape value.
///
/// Returns `None` if `node` doesn't compute a [shape value](Definition::Shape).
fn build_shape_node(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
) -> Result<Option<Vec<ShapeElement>>> {
    let elements = match node {
        Node::Shape(shape) => {
            expect_arity(node, shape.inputs.len(), 1, shape.outputs.len(), 1)?;
            let input = &shape.inputs[0];
            if let ArgType::Shape(len) = input.ty {
                // A shape is a 1-D tensor, so its own shape is its length.
                vec![ShapeElement::Constant(len as i64)]
            } else {
                let tensor = resolve_operand(ctx, ins, scopes, input, &shape.name)?;
                let dims = value_shape(ctx, tensor.get_type(ctx)).ok_or_else(|| {
                    input_error_noloc!(FromOnnxGraphErr::NotATensor(shape.name.clone()))
                })?;
                // onnx-ir ensures that `start` and `end` are not negative.
                dims.iter()
                    .enumerate()
                    .take(shape.config.end)
                    .skip(shape.config.start)
                    .map(|(dim, dim_type)| ShapeElement::of_dim(tensor, dim, dim_type))
                    .collect()
            }
        }

        Node::Gather(gather) if matches!(gather.inputs[0].ty, ArgType::Shape(_)) => {
            expect_arity(node, gather.inputs.len(), 2, gather.outputs.len(), 1)?;
            let data = resolve_shape_value(scopes, &gather.inputs[0], &gather.name)?;
            resolve_shape_value(scopes, &gather.inputs[1], &gather.name)?
                .into_iter()
                .map(|index| {
                    let ShapeElement::Constant(index) = index else {
                        return input_err_noloc!(FromOnnxGraphErr::DynamicShapeIndex(
                            gather.name.clone()
                        ));
                    };
                    // A negative index is relative to the end.
                    let position = if index < 0 {
                        index + data.len() as i64
                    } else {
                        index
                    };
                    usize::try_from(position)
                        .ok()
                        .and_then(|position| data.get(position).cloned())
                        .ok_or_else(|| {
                            input_error_noloc!(FromOnnxGraphErr::ShapeIndexOutOfBounds {
                                node: gather.name.clone(),
                                index,
                                len: data.len(),
                            })
                        })
                })
                .collect::<Result<Vec<_>>>()?
        }

        // A scalar becomes a shape of length 1.
        Node::Unsqueeze(unsqueeze) if matches!(unsqueeze.outputs[0].ty, ArgType::Shape(_)) => {
            // The optional second input holds the axes. Axis 0 is the only valid one.
            let num_inputs = unsqueeze.inputs.len().clamp(1, 2);
            expect_arity(
                node,
                unsqueeze.inputs.len(),
                num_inputs,
                unsqueeze.outputs.len(),
                1,
            )?;
            resolve_shape_value(scopes, &unsqueeze.inputs[0], &unsqueeze.name)?
        }

        Node::Concat(concat) if matches!(concat.outputs[0].ty, ArgType::Shape(_)) => {
            expect_arity(
                node,
                concat.inputs.len(),
                concat.inputs.len().max(1),
                concat.outputs.len(),
                1,
            )?;
            let mut elements = Vec::new();
            for input in &concat.inputs {
                elements.extend(resolve_shape_value(scopes, input, &concat.name)?);
            }
            elements
        }

        Node::Add(add) if is_shape_computation(scopes, &add.inputs) => {
            expect_arity(node, add.inputs.len(), 2, add.outputs.len(), 1)?;
            let operands = resolve_shape_operands(scopes, &add.inputs, &add.name)?;
            operands
                .iter()
                .map(|pair| {
                    pair[0].checked_add(&pair[1]).ok_or_else(|| {
                        input_error_noloc!(FromOnnxGraphErr::ShapeValueOverflow(add.name.clone()))
                    })
                })
                .collect::<Result<_>>()?
        }

        // An element is 1 iff the operand elements are equal.
        Node::Equal(equal) if is_shape_computation(scopes, &equal.inputs) => {
            expect_arity(node, equal.inputs.len(), 2, equal.outputs.len(), 1)?;
            let operands = resolve_shape_operands(scopes, &equal.inputs, &equal.name)?;
            operands
                .iter()
                .map(|pair| {
                    let equal = shape_elements_equal(&pair[0], &pair[1]).ok_or_else(|| {
                        input_error_noloc!(FromOnnxGraphErr::UnknownShapeComparison(
                            equal.name.clone()
                        ))
                    })?;
                    Ok(ShapeElement::Constant(equal.into()))
                })
                .collect::<Result<_>>()?
        }

        // A condition element must be a compile time constant.
        Node::Where(where_op) if is_shape_computation(scopes, &where_op.inputs) => {
            expect_arity(node, where_op.inputs.len(), 3, where_op.outputs.len(), 1)?;
            let operands = resolve_shape_operands(scopes, &where_op.inputs, &where_op.name)?;
            operands
                .into_iter()
                .map(|mut triple| match triple[0].constant() {
                    Some(0) => Ok(triple.swap_remove(2)),
                    Some(_) => Ok(triple.swap_remove(1)),
                    None => input_err_noloc!(FromOnnxGraphErr::UnknownShapeCondition(
                        where_op.name.clone()
                    )),
                })
                .collect::<Result<_>>()?
        }

        _ => return Ok(None),
    };
    Ok(Some(elements))
}

/// Build one supported ONNX node and return its results.
fn build_node(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
) -> Result<Vec<Value>> {
    match node {
        Node::Constant(constant) => {
            expect_arity(node, constant.inputs.len(), 1, constant.outputs.len(), 1)?;
            // Constants are materialized by `resolve_operand` at their first use.
            Ok(vec![])
        }

        Node::Add(add) => build_binary(
            ctx,
            ins,
            scopes,
            node,
            &add.inputs,
            &add.outputs,
            AddOp::new,
        ),
        Node::Sub(sub) => build_binary(
            ctx,
            ins,
            scopes,
            node,
            &sub.inputs,
            &sub.outputs,
            SubOp::new,
        ),
        Node::Mul(mul) => build_binary(
            ctx,
            ins,
            scopes,
            node,
            &mul.inputs,
            &mul.outputs,
            MulOp::new,
        ),
        Node::Div(div) => {
            expect_arity(node, div.inputs.len(), 2, div.outputs.len(), 1)?;
            // Integer types are signless, and signless division lowers to signed division.
            if is_arg_element_unsigned(&div.outputs[0].ty) {
                return input_err_noloc!(FromOnnxGraphErr::UnsignedIntegerDiv(div.name.clone()));
            }
            build_binary(
                ctx,
                ins,
                scopes,
                node,
                &div.inputs,
                &div.outputs,
                DivOp::new,
            )
        }

        Node::MatMul(matmul) => {
            expect_arity(node, matmul.inputs.len(), 2, matmul.outputs.len(), 1)?;
            let lhs = resolve_operand(ctx, ins, scopes, &matmul.inputs[0], &matmul.name)?;
            let rhs = resolve_operand(ctx, ins, scopes, &matmul.inputs[1], &matmul.name)?;
            let declared = arg_type_to_type(ctx, &matmul.outputs[0].ty)?;
            let result = gen_matmul(ctx, ins, node, lhs, rhs, declared)?;
            Ok(vec![result])
        }

        // ONNX doesn't have a `Linear` operator, but burn produces it in the following cases:
        // - A `Gemm` with `alpha = beta = 1`, `transA = 0` and `transB = 1`.
        //   Since its weight is `[out, in]` (`transB = 1`), it must be transposed.
        // - A `MatMul` with a constant 2-D weight, and an optional bias `Add` after it.
        Node::Linear(linear) => {
            let num_inputs = linear.inputs.len().clamp(2, 3);
            expect_arity(
                node,
                linear.inputs.len(),
                num_inputs,
                linear.outputs.len(),
                1,
            )?;
            let input = resolve_operand(ctx, ins, scopes, &linear.inputs[0], &linear.name)?;
            let weight = resolve_matrix_operand(
                ctx,
                ins,
                scopes,
                &linear.inputs[1],
                linear.config.transpose_weight,
                &linear.name,
            )?;
            let declared = arg_type_to_type(ctx, &linear.outputs[0].ty)?;
            let product = gen_matmul(ctx, ins, node, input, weight, declared)?;
            let result = match linear.inputs.get(2) {
                Some(bias) if !matches!(bias.value_source, ValueSource::Optional) => {
                    let bias = resolve_operand(ctx, ins, scopes, bias, &linear.name)?;
                    gen_binary(ctx, ins, node, product, bias, declared, AddOp::new)?
                }
                _ => product,
            };
            Ok(vec![result])
        }

        // `Y = alpha * A' * B' + beta * C`, where
        // - `A' = transpose(A) if transA else A`
        // - `B' = transpose(B) if transB else B`
        Node::Gemm(gemm) => {
            let num_inputs = gemm.inputs.len().clamp(2, 3);
            expect_arity(node, gemm.inputs.len(), num_inputs, gemm.outputs.len(), 1)?;
            let config = &gemm.config;
            let lhs = resolve_matrix_operand(
                ctx,
                ins,
                scopes,
                &gemm.inputs[0],
                config.trans_a != 0,
                &gemm.name,
            )?;
            let rhs = resolve_matrix_operand(
                ctx,
                ins,
                scopes,
                &gemm.inputs[1],
                config.trans_b != 0,
                &gemm.name,
            )?;
            let declared = arg_type_to_type(ctx, &gemm.outputs[0].ty)?;
            let dtype = arg_dtype(&gemm.outputs[0].ty)
                .expect("a Gemm result must be a tensor with an element type");

            let product = gen_matmul(ctx, ins, node, lhs, rhs, declared)?;
            let product_ty = product.get_type(ctx);
            let mut result = gen_scaled(ctx, ins, node, (product, dtype), config.alpha)?;

            // As in the ONNX reference, ignore `C` when `beta` is 0, even if `C` holds NaN.
            if let Some(bias) = gemm.inputs.get(2)
                && !matches!(bias.value_source, ValueSource::Optional)
                && config.beta != 0.0
            {
                let bias = resolve_operand(ctx, ins, scopes, bias, &gemm.name)?;
                // ONNX broadcasts the bias to the shape of the product, but not the reverse.
                let bias_shape = value_shape(ctx, bias.get_type(ctx));
                let product_shape = value_shape(ctx, product_ty);
                if let (Some(bias_shape), Some(product_shape)) = (bias_shape, product_shape)
                    && !can_broadcast_to(&bias_shape, &product_shape)
                {
                    return input_err_noloc!(FromOnnxGraphErr::BiasNotBroadcastable {
                        node: gemm.name.clone(),
                        bias: bias.get_type(ctx).disp(ctx).to_string(),
                        result: product_ty.disp(ctx).to_string(),
                    });
                }
                let bias = gen_scaled(ctx, ins, node, (bias, dtype), config.beta)?;
                result = gen_binary(ctx, ins, node, result, bias, product_ty, AddOp::new)?;
            }
            Ok(vec![result])
        }

        Node::Relu(relu) => {
            expect_arity(node, relu.inputs.len(), 1, relu.outputs.len(), 1)?;
            if is_arg_element_unsigned(&relu.inputs[0].ty) {
                // `dtype_to_type` converts unsigned types to signless integers.
                // `max` on signless integers is a signed comparison,
                // so we'll end up with an incorrect result.
                return input_err_noloc!(FromOnnxGraphErr::UnsignedIntegerRelu(relu.name.clone()));
            }
            let input = resolve_operand(ctx, ins, scopes, &relu.inputs[0], &relu.name)?;
            let op = ReluOp::new(ctx, input);
            let result = op.get_result(ctx);
            ins.append_op(ctx, &op);
            Ok(vec![result])
        }

        Node::Erf(erf) => build_unary::<ErfOp>(ctx, ins, scopes, node, &erf.inputs, &erf.outputs),
        Node::Exp(exp) => build_unary::<ExpOp>(ctx, ins, scopes, node, &exp.inputs, &exp.outputs),
        Node::Log(log) => build_unary::<LogOp>(ctx, ins, scopes, node, &log.inputs, &log.outputs),
        Node::Sqrt(sqrt) => {
            build_unary::<SqrtOp>(ctx, ins, scopes, node, &sqrt.inputs, &sqrt.outputs)
        }

        Node::ReduceMax(reduce) => {
            let not_signed = |input: &Argument| {
                is_arg_element_unsigned(&input.ty)
                    || matches!(arg_dtype(&input.ty), Some(DType::Bool(_)))
            };
            if reduce.inputs.first().is_some_and(not_signed) {
                // `dtype_to_type` converts unsigned and boolean types to signless integers.
                // `max` on signless integers is a signed comparison,
                // so we'll end up with an incorrect result.
                return input_err_noloc!(FromOnnxGraphErr::UnsignedIntegerMax(reduce.name.clone()));
            }
            build_reduce(
                ctx,
                ins,
                scopes,
                node,
                (&reduce.inputs, &reduce.outputs),
                &reduce.config,
                ReduceMaxOp::new,
            )
        }

        Node::ReduceSum(reduce) => build_reduce(
            ctx,
            ins,
            scopes,
            node,
            (&reduce.inputs, &reduce.outputs),
            &reduce.config,
            ReduceSumOp::new,
        ),

        Node::ReduceMean(reduce) => build_reduce_mean(
            ctx,
            ins,
            scopes,
            node,
            (&reduce.inputs, &reduce.outputs),
            &reduce.config,
        ),

        // `pow(x, 2) = x * x`
        Node::Pow(pow) => {
            let (inputs, outputs) = (&pow.inputs, &pow.outputs);
            expect_arity(node, inputs.len(), 2, outputs.len(), 1)?;
            let base = resolve_operand(ctx, ins, scopes, &inputs[0], &pow.name)?;
            let is_two = inputs[1]
                .value()
                .filter(|exponent| exponent.num_elements() == 1)
                .and_then(|exponent| exponent.scalar_f64().ok())
                .is_some_and(|exponent| exponent == 2.0);
            // The result has the base's shape when the exponent doesn't add dimensions.
            let exponent_rank = match &inputs[1].ty {
                ArgType::Tensor(ty) => ty.rank,
                _ => 0,
            };
            let base_rank = value_shape(ctx, base.get_type(ctx)).map_or(0, |shape| shape.rank());
            if !is_two || exponent_rank > base_rank {
                return input_err_noloc!(FromOnnxGraphErr::UnsupportedExponent(pow.name.clone()));
            }
            let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
            let result = gen_binary(ctx, ins, node, base, base, declared, MulOp::new)?;
            Ok(vec![result])
        }

        // `softmax(x) = exp(x - m) / sum(exp(x - m))` along `axis`, where
        // - `m` is the maximum of `x` along `axis`
        // - `x - m <= 0` -> `exp(x - m) <= 1`, ensuring that `exp` does not overflow
        Node::Softmax(softmax) => {
            expect_arity(node, softmax.inputs.len(), 1, softmax.outputs.len(), 1)?;
            let input = resolve_operand(ctx, ins, scopes, &softmax.inputs[0], &softmax.name)?;
            let declared = arg_type_to_type(ctx, &softmax.outputs[0].ty)?;
            let parts = gen_softmax_parts(ctx, ins, node, input, softmax.config.axis)?;
            let result = gen_binary(ctx, ins, node, parts.exp, parts.sum, declared, DivOp::new)?;
            Ok(vec![result])
        }

        // `log_softmax(x) = (x - m) - log(sum(exp(x - m)))` along `axis`, where
        // - `m` is the maximum of `x` along `axis`
        // - `x - m <= 0` -> `exp(x - m) <= 1`, ensuring that `exp` does not overflow
        Node::LogSoftmax(log_softmax) => {
            expect_arity(
                node,
                log_softmax.inputs.len(),
                1,
                log_softmax.outputs.len(),
                1,
            )?;
            let input =
                resolve_operand(ctx, ins, scopes, &log_softmax.inputs[0], &log_softmax.name)?;
            let declared = arg_type_to_type(ctx, &log_softmax.outputs[0].ty)?;
            let parts = gen_softmax_parts(ctx, ins, node, input, log_softmax.config.axis)?;
            let log = LogOp::new(ctx, parts.sum);
            ins.append_op(ctx, &log);
            let log_sum = log.get_result(ctx);
            let result = gen_binary(ctx, ins, node, parts.shifted, log_sum, declared, SubOp::new)?;
            Ok(vec![result])
        }

        // Batch normalization for inference,
        // `y = x * factor + shift` along the channel dimension 1, where
        // - `factor = scale / sqrt(var + epsilon)`
        // - `shift = bias - mean * factor`
        Node::BatchNormalization(batch_norm) => {
            let (inputs, outputs) = (&batch_norm.inputs, &batch_norm.outputs);
            expect_arity(node, inputs.len(), 5, outputs.len(), 1)?;
            let epsilon = match &batch_norm.config {
                BatchNormConfig::Static(config) => config.epsilon,
                BatchNormConfig::Runtime(config) => config.epsilon,
            };
            let [input, scale, bias, mean, var] = [0, 1, 2, 3, 4]
                .map(|i| resolve_operand(ctx, ins, scopes, &inputs[i], &batch_norm.name));
            let (input, scale, bias, mean, var) = (input?, scale?, bias?, mean?, var?);
            let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
            let dtype = arg_dtype(&inputs[1].ty)
                .expect("a BatchNormalization scale must be a tensor with an element type");

            let param_ty = scale.get_type(ctx);
            let epsilon = gen_scalar_constant_from_f64(ctx, ins, epsilon, dtype)?;
            let var_epsilon = gen_binary(ctx, ins, node, var, epsilon, param_ty, AddOp::new)?;
            let std_dev = SqrtOp::new(ctx, var_epsilon);
            ins.append_op(ctx, &std_dev);
            let std_dev = std_dev.get_result(ctx);
            let factor = gen_binary(ctx, ins, node, scale, std_dev, param_ty, DivOp::new)?;
            let mean_factor = gen_binary(ctx, ins, node, mean, factor, param_ty, MulOp::new)?;
            let shift = gen_binary(ctx, ins, node, bias, mean_factor, param_ty, SubOp::new)?;

            let factor = gen_channel_param(ctx, ins, node, factor, input)?;
            let shift = gen_channel_param(ctx, ins, node, shift, input)?;
            let input_ty = input.get_type(ctx);
            let scaled = gen_binary(ctx, ins, node, input, factor, input_ty, MulOp::new)?;
            let result = gen_binary(ctx, ins, node, scaled, shift, declared, AddOp::new)?;
            Ok(vec![result])
        }

        Node::MaxPool1d(pool) => {
            let config = &pool.config;
            let window = WindowConfig {
                kernel: vec![config.kernel_size],
                strides: vec![config.stride],
                dilations: vec![config.dilation],
                pads: pads_1d(&config.padding),
                auto_pad: config.auto_pad.clone(),
            };
            let io = (&pool.inputs[..], &pool.outputs[..]);
            build_max_pool(ctx, ins, scopes, node, io, window, config.ceil_mode)
        }

        Node::MaxPool2d(pool) => {
            let config = &pool.config;
            let window = WindowConfig {
                kernel: config.kernel_size.to_vec(),
                strides: config.strides.to_vec(),
                dilations: config.dilation.to_vec(),
                pads: pads_2d(&config.padding),
                auto_pad: config.auto_pad.clone(),
            };
            let io = (&pool.inputs[..], &pool.outputs[..]);
            build_max_pool(ctx, ins, scopes, node, io, window, config.ceil_mode)
        }

        Node::AveragePool1d(pool) => {
            let config = &pool.config;
            let window = WindowConfig {
                kernel: vec![config.kernel_size],
                strides: vec![config.stride],
                dilations: vec![config.dilation],
                pads: pads_1d(&config.padding),
                auto_pad: config.auto_pad.clone(),
            };
            let io = (&pool.inputs[..], &pool.outputs[..]);
            let modes = (config.ceil_mode, config.count_include_pad);
            build_average_pool(ctx, ins, scopes, node, io, window, modes)
        }

        Node::AveragePool2d(pool) => {
            let config = &pool.config;
            let window = WindowConfig {
                kernel: config.kernel_size.to_vec(),
                strides: config.strides.to_vec(),
                dilations: config.dilation.to_vec(),
                pads: pads_2d(&config.padding),
                auto_pad: config.auto_pad.clone(),
            };
            let io = (&pool.inputs[..], &pool.outputs[..]);
            let modes = (config.ceil_mode, config.count_include_pad);
            build_average_pool(ctx, ins, scopes, node, io, window, modes)
        }

        Node::Conv1d(conv) => {
            let config = &conv.config;
            let window = WindowConfig {
                kernel: vec![config.kernel_size],
                strides: vec![config.stride],
                dilations: vec![config.dilation],
                pads: pads_1d(&config.padding),
                auto_pad: config.auto_pad.clone(),
            };
            let io = (&conv.inputs[..], &conv.outputs[..]);
            build_conv(ctx, ins, scopes, node, io, window, config.groups)
        }

        Node::Conv2d(conv) => {
            let config = &conv.config;
            let window = WindowConfig {
                kernel: config.kernel_size.to_vec(),
                strides: config.stride.to_vec(),
                dilations: config.dilation.to_vec(),
                pads: pads_2d(&config.padding),
                auto_pad: config.auto_pad.clone(),
            };
            let io = (&conv.inputs[..], &conv.outputs[..]);
            build_conv(ctx, ins, scopes, node, io, window, config.groups)
        }

        Node::Concat(concat) => {
            let (inputs, outputs) = (&concat.inputs, &concat.outputs);
            expect_arity(node, inputs.len(), inputs.len().max(1), outputs.len(), 1)?;
            let axis = concat.config.axis;
            let inputs = inputs
                .iter()
                .map(|input| resolve_operand(ctx, ins, scopes, input, &concat.name))
                .collect::<Result<Vec<Value>>>()?;
            let shapes = inputs
                .iter()
                .map(|input| value_shape(ctx, input.get_type(ctx)).unwrap_or_default())
                .collect::<Vec<_>>();
            let inferred = concat_shape(&shapes, axis).ok_or_else(|| {
                input_error_noloc!(FromOnnxGraphErr::NotConcatenable {
                    node: concat.name.clone(),
                    axis,
                })
            })?;
            let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
            let result_ty = TypedHandle::<RankedTensorType>::from_handle(
                refine_result_type(ctx, node, declared, Some(inferred))?,
                ctx,
            )?;
            let op = ConcatOp::new(ctx, inputs, axis, result_ty);
            ins.append_op(ctx, &op);
            Ok(vec![op.get_result(ctx)])
        }

        Node::Cast(cast) => {
            expect_arity(node, cast.inputs.len(), 1, cast.outputs.len(), 1)?;
            let input = resolve_operand(ctx, ins, scopes, &cast.inputs[0], &cast.name)?;
            let declared = arg_type_to_type(ctx, &cast.outputs[0].ty)?;
            let inferred = value_shape(ctx, input.get_type(ctx));
            let result_ty = refine_result_type(ctx, node, declared, inferred)?;
            let signedness = CastSignednessAttr {
                input_is_signed: is_arg_element_signed(&cast.inputs[0].ty),
                result_is_signed: is_arg_element_signed(&cast.outputs[0].ty),
            };
            let op = CastOp::new(ctx, input, result_ty, signedness);
            let result = op.get_result(ctx);
            ins.append_op(ctx, &op);
            Ok(vec![result])
        }

        // Flatten is a reshape to `[product(dims[..axis]), product(dims[axis..])]`.
        Node::Flatten(flatten) => {
            expect_arity(node, flatten.inputs.len(), 1, flatten.outputs.len(), 1)?;
            let input = resolve_operand(ctx, ins, scopes, &flatten.inputs[0], &flatten.name)?;
            let declared = arg_type_to_type(ctx, &flatten.outputs[0].ty)?;
            let inferred = value_shape(ctx, input.get_type(ctx))
                .filter(|shape| flatten.config.axis <= shape.rank())
                .map(|shape| {
                    let (outer, inner) = shape.split_at(flatten.config.axis);
                    vec![dimension_product(outer), dimension_product(inner)].into()
                });
            let result_ty = TypedHandle::<RankedTensorType>::from_handle(
                refine_result_type(ctx, node, declared, inferred)?,
                ctx,
            )?;
            let axis = flatten.config.axis;
            let result_shape = result_ty.deref(ctx).shape().clone();
            let input_rank =
                value_shape(ctx, input.get_type(ctx)).map_or(axis, |shape| shape.rank());
            let dynamic_dims = [0..axis, axis..input_rank]
                .into_iter()
                .zip(&result_shape)
                .filter(|(_, size)| matches!(size, Dimension::Dynamic))
                .map(|(dims, _)| DimSizeProduct::of_dims(ctx, input, dims).gen_value(ctx, ins))
                .collect();
            let op = ReshapeOp::new(ctx, input, dynamic_dims, result_ty);
            let result = op.get_result(ctx);
            ins.append_op(ctx, &op);
            Ok(vec![result])
        }

        Node::Gather(gather) => {
            let (inputs, outputs) = (&gather.inputs, &gather.outputs);
            expect_arity(node, inputs.len(), 2, outputs.len(), 1)?;
            let data = resolve_operand(ctx, ins, scopes, &inputs[0], &gather.name)?;
            let mut indices = resolve_operand(ctx, ins, scopes, &inputs[1], &gather.name)?;
            if matches!(inputs[1].ty, ArgType::ScalarTensor(_)) {
                // This ONNX scalar is represented by a tensor of shape `[1]`.
                indices = gen_static_reshape(ctx, ins, indices, Shape::default())?;
            }
            let not_a_tensor =
                || input_error_noloc!(FromOnnxGraphErr::NotATensor(gather.name.clone()));
            let data_ty = TypedHandle::<RankedTensorType>::from_handle(data.get_type(ctx), ctx)
                .map_err(|_| not_a_tensor())?;
            let element_type = data_ty.deref(ctx).element_type();
            let data_shape = data_ty.deref(ctx).shape().clone();
            let inferred = value_shape(ctx, indices.get_type(ctx))
                .and_then(|indices| gather_shape(&data_shape, &indices, gather.config.axis))
                .ok_or_else(not_a_tensor)?;
            let is_scalar = inferred.rank() == 0;
            // onnx-ir does not declare any dimension size, so the inferred shape is complete.
            let result_ty = RankedTensorType::get(ctx, element_type, inferred);
            let op = GatherOp::new(ctx, data, indices, gather.config.axis, result_ty);
            ins.append_op(ctx, &op);
            let mut result = op.get_result(ctx);
            if is_scalar {
                result = gen_static_reshape(ctx, ins, result, vec![Dimension::Static(1)].into())?;
            }
            Ok(vec![result])
        }

        Node::Unsqueeze(unsqueeze) => {
            let (inputs, outputs) = (&unsqueeze.inputs, &unsqueeze.outputs);
            // Axes are an optional input. We read them through `config`.
            let num_inputs = inputs.len().clamp(1, 2);
            expect_arity(node, inputs.len(), num_inputs, outputs.len(), 1)?;
            let UnsqueezeConfig::Static(axes) = &unsqueeze.config else {
                return input_err_noloc!(FromOnnxGraphErr::DynamicUnsqueezeAxes(
                    unsqueeze.name.clone()
                ));
            };
            let input = resolve_operand(ctx, ins, scopes, &inputs[0], &unsqueeze.name)?;
            build_unsqueeze(ctx, ins, node, input, &inputs[0].ty, axes)
        }

        Node::Slice(slice) => {
            let (inputs, outputs) = (&slice.inputs, &slice.outputs);
            // Slice parameters are optional inputs. We read them through `config`.
            let num_inputs = inputs.len().clamp(1, 5);
            expect_arity(node, inputs.len(), num_inputs, outputs.len(), 1)?;
            let resolve_bounds = |bounds: &SliceInput| match bounds {
                SliceInput::Static(values) => {
                    Ok(values.iter().copied().map(ShapeElement::Constant).collect())
                }
                SliceInput::Runtime(input) => {
                    resolve_shape_value(scopes, &inputs[input.input_index], &slice.name)
                }
            };
            let starts: Vec<_> = resolve_bounds(&slice.config.starts)?;
            let ends: Vec<_> = resolve_bounds(&slice.config.ends)?;
            let (Some(SliceInput::Static(axes)), Some(SliceInput::Static(steps))) =
                (&slice.config.axes, &slice.config.steps)
            else {
                return input_err_noloc!(FromOnnxGraphErr::InvalidSliceParams(slice.name.clone()));
            };
            let input = resolve_operand(ctx, ins, scopes, &inputs[0], &slice.name)?;
            build_slice(ctx, ins, node, input, (&starts, &ends), (axes, steps))
        }

        Node::Transpose(transpose) => {
            expect_arity(node, transpose.inputs.len(), 1, transpose.outputs.len(), 1)?;
            let input = resolve_operand(ctx, ins, scopes, &transpose.inputs[0], &transpose.name)?;
            // onnx-ir ensures that `perm` is a permutation of the input dimensions.
            // If `perm` is absent, onnx-ir sets it to reverse the dimensions.
            let permutation = transpose
                .config
                .perm
                .iter()
                .map(|&dim| usize::try_from(dim).expect("onnx-ir ensures that `perm` is valid"))
                .collect();
            let op = TransposeOp::new(ctx, input, permutation);
            let result = op.get_result(ctx);
            ins.append_op(ctx, &op);
            Ok(vec![result])
        }

        Node::Reshape(reshape) => {
            expect_arity(node, reshape.inputs.len(), 2, reshape.outputs.len(), 1)?;
            let spec = match &reshape.config.shape {
                ReshapeInput::Static(spec) => {
                    spec.iter().copied().map(ShapeElement::Constant).collect()
                }
                ReshapeInput::Runtime(_) => {
                    resolve_shape_value(scopes, &reshape.inputs[1], &reshape.name)?
                }
            };
            let input = resolve_operand(ctx, ins, scopes, &reshape.inputs[0], &reshape.name)?;
            let declared = arg_type_to_type(ctx, &reshape.outputs[0].ty)?;
            let inferred = value_shape(ctx, input.get_type(ctx))
                .map(|input_shape| infer_reshape_shape(&input_shape, &spec));
            let result_ty = TypedHandle::<RankedTensorType>::from_handle(
                refine_result_type(ctx, node, declared, inferred)?,
                ctx,
            )?;
            let dynamic_dims =
                gen_reshape_dynamic_dim_sizes(ctx, ins, node, input, &spec, result_ty)?;
            let op = ReshapeOp::new(ctx, input, dynamic_dims, result_ty);
            let result = op.get_result(ctx);
            ins.append_op(ctx, &op);
            Ok(vec![result])
        }

        Node::Sin(sin) => build_unary::<SinOp>(ctx, ins, scopes, node, &sin.inputs, &sin.outputs),
        Node::Cos(cos) => build_unary::<CosOp>(ctx, ins, scopes, node, &cos.inputs, &cos.outputs),

        // `-x = x * -1`, which also gives `-0.0` for `0.0`.
        Node::Neg(neg) => {
            expect_arity(node, neg.inputs.len(), 1, neg.outputs.len(), 1)?;
            let input = resolve_operand(ctx, ins, scopes, &neg.inputs[0], &neg.name)?;
            let dtype = arg_dtype(&neg.inputs[0].ty)
                .expect("a Neg input must be a tensor or a scalar with an element type");
            Ok(vec![gen_scaled(ctx, ins, node, (input, dtype), -1.0)?])
        }

        // `sigmoid(x) = 1 / (1 + exp(-x))`
        Node::Sigmoid(sigmoid) => {
            expect_arity(node, sigmoid.inputs.len(), 1, sigmoid.outputs.len(), 1)?;
            let input = resolve_operand(ctx, ins, scopes, &sigmoid.inputs[0], &sigmoid.name)?;
            let dtype = arg_dtype(&sigmoid.inputs[0].ty)
                .expect("a Sigmoid input must be a tensor or a scalar with an element type");
            let negated = gen_scaled(ctx, ins, node, (input, dtype), -1.0)?;
            let exp = ExpOp::new(ctx, negated);
            ins.append_op(ctx, &exp);
            let one = gen_scalar_constant_from_f64(ctx, ins, 1.0, dtype)?;
            let input_ty = input.get_type(ctx);
            let denominator = gen_binary(
                ctx,
                ins,
                node,
                exp.get_result(ctx),
                one,
                input_ty,
                AddOp::new,
            )?;
            let declared = arg_type_to_type(ctx, &sigmoid.outputs[0].ty)?;
            let result = gen_binary(ctx, ins, node, one, denominator, declared, DivOp::new)?;
            Ok(vec![result])
        }

        Node::Equal(equal) => {
            build_compare::<EqualOp>(ctx, ins, scopes, node, (&equal.inputs, &equal.outputs))
        }
        Node::Greater(greater) => {
            let not_signed = |input: &Argument| {
                is_arg_element_unsigned(&input.ty)
                    || matches!(arg_dtype(&input.ty), Some(DType::Bool(_)))
            };
            if greater.inputs.iter().any(not_signed) {
                // `dtype_to_type` converts unsigned and boolean types to signless integers,
                // which are compared as signed integers.
                return input_err_noloc!(FromOnnxGraphErr::UnsignedIntegerCompare(
                    greater.name.clone()
                ));
            }
            build_compare::<GreaterOp>(ctx, ins, scopes, node, (&greater.inputs, &greater.outputs))
        }

        Node::Where(where_op) => {
            let (inputs, outputs) = (&where_op.inputs, &where_op.outputs);
            expect_arity(node, inputs.len(), 3, outputs.len(), 1)?;
            let [condition, on_true, on_false] =
                [0, 1, 2].map(|i| resolve_operand(ctx, ins, scopes, &inputs[i], &where_op.name));
            let operands = [condition?, on_true?, on_false?];
            let inferred = operands
                .iter()
                .try_fold(Shape::default(), |shape, operand| {
                    broadcast_shapes(&shape, &value_shape(ctx, operand.get_type(ctx))?)
                });
            let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
            let result_ty = refine_result_type(ctx, node, declared, inferred)?;
            let [condition, on_true, on_false] = operands;
            let op = WhereOp::new(ctx, condition, on_true, on_false, result_ty);
            ins.append_op(ctx, &op);
            Ok(vec![op.get_result(ctx)])
        }

        Node::Range(range) => build_range(ctx, ins, scopes, node, range),

        Node::ConstantOfShape(constant) => {
            let (inputs, outputs) = (&constant.inputs, &constant.outputs);
            // The shape is an optional input. We read it through `config`.
            let num_inputs = inputs.len().min(1);
            expect_arity(node, inputs.len(), num_inputs, outputs.len(), 1)?;
            let shape = match &constant.config.shape {
                ConstantOfShapeShape::Static(shape) => {
                    shape.iter().copied().map(ShapeElement::Constant).collect()
                }
                ConstantOfShapeShape::Runtime(input) => {
                    resolve_shape_value(scopes, &inputs[input.input_index], &constant.name)?
                }
            };
            // ONNX's default value is a float 0.
            let data = constant
                .config
                .value
                .clone()
                .unwrap_or_else(|| TensorData::new(vec![0f32], [1]));
            let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
            let element_type = value_element_type(ctx, declared)
                .expect("a ConstantOfShape result must have an element type");
            let value = ConstantOp::new(ctx, constant_value_attr(ctx, &data, element_type)?);
            ins.append_op(ctx, &value);
            let value = value.get_result(ctx);
            if TypedHandle::<RankedTensorType>::from_handle(declared, ctx).is_err() {
                return Ok(vec![value]);
            }
            let (result_ty, dynamic_dims) = gen_sized_result(ctx, ins, node, declared, shape)?;
            let op = SplatOp::new(ctx, value, dynamic_dims, result_ty);
            ins.append_op(ctx, &op);
            Ok(vec![op.get_result(ctx)])
        }

        Node::Expand(expand) => {
            expect_arity(node, expand.inputs.len(), 2, expand.outputs.len(), 1)?;
            let target = match &expand.config {
                ExpandConfig::Static(shape) => {
                    shape.iter().copied().map(ShapeElement::Constant).collect()
                }
                ExpandConfig::Runtime(input) => {
                    resolve_shape_value(scopes, &expand.inputs[input.input_index], &expand.name)?
                }
            };
            let input = resolve_operand(ctx, ins, scopes, &expand.inputs[0], &expand.name)?;
            let declared = arg_type_to_type(ctx, &expand.outputs[0].ty)?;
            build_expand(ctx, ins, node, input, &target, declared)
        }

        Node::Trilu(trilu) => {
            // The diagonal offset is an optional input. We read it through `config`.
            let num_inputs = trilu.inputs.len().clamp(1, 2);
            expect_arity(node, trilu.inputs.len(), num_inputs, trilu.outputs.len(), 1)?;
            let TriluDiagonal::Static(diagonal) = trilu.config.diagonal else {
                return input_err_noloc!(FromOnnxGraphErr::DynamicTriluDiagonal(
                    trilu.name.clone()
                ));
            };
            let input = resolve_operand(ctx, ins, scopes, &trilu.inputs[0], &trilu.name)?;
            let op = TriluOp::new(ctx, input, trilu.config.upper, diagonal);
            ins.append_op(ctx, &op);
            Ok(vec![op.get_result(ctx)])
        }

        Node::ScatterND(scatter) => {
            let (inputs, outputs) = (&scatter.inputs, &scatter.outputs);
            expect_arity(node, inputs.len(), 3, outputs.len(), 1)?;
            if scatter.config.reduction != ScatterNDReduction::None {
                return input_err_noloc!(FromOnnxGraphErr::UnsupportedScatterReduction(
                    scatter.name.clone()
                ));
            }
            let [data, indices, updates] =
                [0, 1, 2].map(|i| resolve_operand(ctx, ins, scopes, &inputs[i], &scatter.name));
            let op = ScatterNDOp::new(ctx, data?, indices?, updates?);
            ins.append_op(ctx, &op);
            Ok(vec![op.get_result(ctx)])
        }

        Node::Attention(attention) => build_attention(ctx, ins, scopes, node, attention),

        other => input_err_noloc!(FromOnnxGraphErr::UnsupportedNode(node_kind(other))),
    }
}

/// Build an elementwise unary float operation with one result.
fn build_unary<T: FloatUnaryOpInterface>(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
    inputs: &[Argument],
    outputs: &[Argument],
) -> Result<Vec<Value>> {
    expect_arity(node, inputs.len(), 1, outputs.len(), 1)?;
    let input = resolve_operand(ctx, ins, scopes, &inputs[0], node.name())?;
    let op = T::new(ctx, input);
    ins.append_op(ctx, &op);
    Ok(vec![op.get_result(ctx)])
}

/// Build a broadcasting binary operation with one result.
fn build_binary<T: Op>(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
    inputs: &[Argument],
    outputs: &[Argument],
    new_op: fn(&mut Context, Value, Value, TypeHandle) -> T,
) -> Result<Vec<Value>> {
    expect_arity(node, inputs.len(), 2, outputs.len(), 1)?;
    let lhs = resolve_operand(ctx, ins, scopes, &inputs[0], node.name())?;
    let rhs = resolve_operand(ctx, ins, scopes, &inputs[1], node.name())?;
    let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
    let result = gen_binary(ctx, ins, node, lhs, rhs, declared, new_op)?;
    Ok(vec![result])
}

/// Generate a broadcasting binary operation on `lhs` and `rhs`, and return its result.
///
/// The `declared` result type is refined with the broadcast shape of the operands.
fn gen_binary<T: Op>(
    ctx: &mut Context,
    ins: &mut OpInserter,
    node: &Node,
    lhs: Value,
    rhs: Value,
    declared: TypeHandle,
    new_op: fn(&mut Context, Value, Value, TypeHandle) -> T,
) -> Result<Value> {
    let inferred = value_shape(ctx, lhs.get_type(ctx))
        .zip(value_shape(ctx, rhs.get_type(ctx)))
        .and_then(|(lhs, rhs)| broadcast_shapes(&lhs, &rhs));
    let result_ty = refine_result_type(ctx, node, declared, inferred)?;
    let op = new_op(ctx, lhs, rhs, result_ty);
    let result = op.get_operation().deref(ctx).get_result(0);
    ins.append_op(ctx, &op);
    Ok(result)
}

/// Constructor of an ONNX reduction op, such as [ReduceMaxOp::new].
type ReduceOpBuilder<T> =
    fn(&mut Context, Value, Vec<usize>, bool, TypedHandle<RankedTensorType>) -> T;

/// Build an ONNX reduction node with the configuration `config`.
fn build_reduce<T: Op>(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
    (inputs, outputs): (&[Argument], &[Argument]),
    config: &ReduceConfig,
    new_op: ReduceOpBuilder<T>,
) -> Result<Vec<Value>> {
    let (input, reduced_dims) =
        resolve_reduction(ctx, ins, scopes, node, (inputs, outputs), config)?;
    let Some(reduced_dims) = reduced_dims else {
        return Ok(vec![input]);
    };
    let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
    let result = gen_reduce(
        ctx,
        ins,
        node,
        input,
        (reduced_dims, config.keepdims),
        Some(declared),
        new_op,
    )?;
    Ok(vec![result])
}

/// Build an ONNX `ReduceMean` node: the sum of the reduced elements divided by their count.
fn build_reduce_mean(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
    (inputs, outputs): (&[Argument], &[Argument]),
    config: &ReduceConfig,
) -> Result<Vec<Value>> {
    let (input, reduced_dims) =
        resolve_reduction(ctx, ins, scopes, node, (inputs, outputs), config)?;
    let Some(reduced_dims) = reduced_dims else {
        return Ok(vec![input]);
    };
    let Some(dtype) = arg_dtype(&inputs[0].ty).filter(DType::is_float) else {
        return input_err_noloc!(FromOnnxGraphErr::NonFloatMean(node.name().to_string()));
    };
    let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
    let sum = gen_reduce(
        ctx,
        ins,
        node,
        input,
        (reduced_dims.clone(), config.keepdims),
        Some(declared),
        ReduceSumOp::new,
    )?;

    let count = DimSizeProduct::of_dims(ctx, input, reduced_dims);
    let count = match count.static_value() {
        Some(count) => gen_scalar_constant_from_f64(ctx, ins, count as f64, dtype)?,
        None => {
            let i64_type = dtype_to_type(ctx, DType::I64)?;
            let count = count.gen_value(ctx, ins);
            let count = IndexToIntegerOp::new(ctx, count, i64_type);
            ins.append_op(ctx, &count);
            let count = count.get_result(ctx);
            let signedness = CastSignednessAttr {
                input_is_signed: true,
                result_is_signed: false,
            };
            let float_type = dtype_to_type(ctx, dtype)?;
            let count = CastOp::new(ctx, count, float_type, signedness);
            ins.append_op(ctx, &count);
            count.get_result(ctx)
        }
    };
    let sum_ty = sum.get_type(ctx);
    let mean = gen_binary(ctx, ins, node, sum, count, sum_ty, DivOp::new)?;
    Ok(vec![mean])
}

/// Resolve the input and the reduced dimensions of an ONNX reduction node.
///
/// `noop_with_empty_axes` behaviour on an empty `axes`:
/// - `true`: the node is a no-op and the caller must use the returned input as the node's result.
///   There are no reduced dimensions (`None`).
/// - `false`: all dimensions are reduced.
fn resolve_reduction(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
    (inputs, outputs): (&[Argument], &[Argument]),
    config: &ReduceConfig,
) -> Result<(Value, Option<Vec<usize>>)> {
    // Axes are an optional input. We read them through `config`.
    let num_inputs = inputs.len().clamp(1, 2);
    expect_arity(node, inputs.len(), num_inputs, outputs.len(), 1)?;
    let ReduceAxes::Static(axes) = &config.axes else {
        return input_err_noloc!(FromOnnxGraphErr::DynamicReduceAxes(node.name().to_string()));
    };
    let input = resolve_operand(ctx, ins, scopes, &inputs[0], node.name())?;
    let reduced_dims = match (axes.is_empty(), config.noop_with_empty_axes) {
        (true, true) => None,
        (true, false) => {
            let rank = value_shape(ctx, input.get_type(ctx)).map_or(0, |shape| shape.rank());
            Some((0..rank).collect())
        }
        (false, _) => Some(axes.clone()),
    };
    Ok((input, reduced_dims))
}

/// Spatial window of an ONNX sliding window node.
struct WindowConfig {
    kernel: Vec<usize>,
    strides: Vec<usize>,
    dilations: Vec<usize>,
    pads: PadsAttr,
    auto_pad: AutoPad,
}

/// Get [PadsAttr] of a 1-D window.
fn pads_1d(padding: &PaddingConfig1d) -> PadsAttr {
    match *padding {
        PaddingConfig1d::Valid => PadsAttr {
            begin: vec![0],
            end: vec![0],
        },
        PaddingConfig1d::Explicit(left, right) => PadsAttr {
            begin: vec![left],
            end: vec![right],
        },
    }
}

/// Get [PadsAttr] of a 2-D window.
fn pads_2d(padding: &PaddingConfig2d) -> PadsAttr {
    match *padding {
        PaddingConfig2d::Valid => PadsAttr {
            begin: vec![0, 0],
            end: vec![0, 0],
        },
        PaddingConfig2d::Explicit(top, left, bottom, right) => PadsAttr {
            begin: vec![top, left],
            end: vec![bottom, right],
        },
    }
}

impl WindowConfig {
    /// Get window parameters of a [WindowOpInterface] op.
    ///
    /// [WindowOpInterface]: crate::onnx::ops::WindowOpInterface
    fn window_params(&self) -> WindowParamsAttr {
        WindowParamsAttr {
            strides: self.strides.clone(),
            dilations: self.dilations.clone(),
        }
    }

    /// Get static spatial sizes of `input` (of shape `[N, C, x...]`).
    fn spatial_sizes(&self, ctx: &Context, node: &Node, input: Value) -> Result<Vec<usize>> {
        if matches!(self.auto_pad, AutoPad::SameUpper | AutoPad::SameLower) {
            return input_err_noloc!(FromOnnxGraphErr::UnsupportedAutoPad {
                node: node.name().to_string(),
                auto_pad: self.auto_pad.to_string(),
            });
        }
        let shape = value_shape(ctx, input.get_type(ctx))
            .filter(|shape| shape.rank() == self.kernel.len() + 2)
            .ok_or_else(|| input_error_noloc!(FromOnnxGraphErr::NotATensor(node.name().into())))?;
        shape[2..]
            .iter()
            .map(|dim| match dim {
                Dimension::Static(size) => Ok(*size),
                Dimension::Dynamic => input_err_noloc!(FromOnnxGraphErr::DynamicSpatialSizes(
                    node.name().to_string()
                )),
            })
            .collect()
    }

    /// Get static spatial result sizes for spatial `input_sizes`.
    fn output_sizes(&self, node: &Node, input_sizes: &[usize]) -> Result<Vec<usize>> {
        (0..input_sizes.len())
            .map(|i| {
                let padded = input_sizes[i] + self.pads.begin[i] + self.pads.end[i];
                window_count(padded, self.kernel[i], self.strides[i], self.dilations[i]).ok_or_else(
                    || {
                        input_error_noloc!(FromOnnxGraphErr::WindowTooLarge(
                            node.name().to_string()
                        ))
                    },
                )
            })
            .collect()
    }

    /// Extend the end pads to implement ONNX `ceil_mode`.
    ///
    /// The window count of each spatial dimension is rounded up.
    /// A window that starts in the end padding is not counted.
    fn pad_for_ceil_mode(&mut self, input_sizes: &[usize]) {
        for i in 0..input_sizes.len() {
            let padded = input_sizes[i] + self.pads.begin[i] + self.pads.end[i];
            let span = self.dilations[i] * (self.kernel[i] - 1) + 1;
            let Some(rest) = padded.checked_sub(span) else {
                // `output_sizes` reports that the window does not fit.
                continue;
            };
            let mut count = rest.div_ceil(self.strides[i]) + 1;
            if (count - 1) * self.strides[i] >= input_sizes[i] + self.pads.begin[i] {
                count -= 1;
            }
            let needed = (count - 1) * self.strides[i] + span;
            self.pads.end[i] += needed.saturating_sub(padded);
        }
    }
}

/// Build an ONNX `MaxPool` node.
///
/// Padding elements are excluded when computing the maximum.
fn build_max_pool(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
    (inputs, outputs): (&[Argument], &[Argument]),
    mut window: WindowConfig,
    ceil_mode: bool,
) -> Result<Vec<Value>> {
    // Optional `Indices` output is not supported.
    expect_arity(node, inputs.len(), 1, outputs.len(), 1)?;
    if is_arg_element_unsigned(&inputs[0].ty)
        || matches!(arg_dtype(&inputs[0].ty), Some(DType::Bool(_)))
    {
        // `dtype_to_type` converts unsigned and boolean types to signless integers.
        // `max` on signless integers is a signed comparison,
        // so we'll end up with an incorrect result.
        return input_err_noloc!(FromOnnxGraphErr::UnsignedIntegerMax(
            node.name().to_string()
        ));
    }
    let input = resolve_operand(ctx, ins, scopes, &inputs[0], node.name())?;
    let result_ty = prepare_pool(ctx, node, input, &outputs[0], &mut window, ceil_mode)?;
    let pool_params = PoolParamsAttr {
        window: window.kernel.clone(),
    };
    let params = (pool_params, window.window_params(), window.pads);
    let op = MaxPoolOp::new(ctx, input, params, result_ty);
    ins.append_op(ctx, &op);
    Ok(vec![op.get_result(ctx)])
}

/// Build an ONNX `AveragePool` node.
fn build_average_pool(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
    (inputs, outputs): (&[Argument], &[Argument]),
    mut window: WindowConfig,
    (ceil_mode, count_include_pad): (bool, bool),
) -> Result<Vec<Value>> {
    expect_arity(node, inputs.len(), 1, outputs.len(), 1)?;
    let input = resolve_operand(ctx, ins, scopes, &inputs[0], node.name())?;
    // The end pads added for `ceil_mode` are never counted.
    let counted_pads = if count_include_pad {
        window.pads.clone()
    } else {
        PadsAttr {
            begin: vec![0; window.kernel.len()],
            end: vec![0; window.kernel.len()],
        }
    };
    let result_ty = prepare_pool(ctx, node, input, &outputs[0], &mut window, ceil_mode)?;
    let pool_params = PoolParamsAttr {
        window: window.kernel.clone(),
    };
    let params = (pool_params, window.window_params(), window.pads);
    let op = AveragePoolOp::new(ctx, input, params, counted_pads, result_ty);
    ins.append_op(ctx, &op);
    Ok(vec![op.get_result(ctx)])
}

/// Extend the `window` pads for `ceil_mode`, and compute the result type of pooling `input`.
fn prepare_pool(
    ctx: &Context,
    node: &Node,
    input: Value,
    output: &Argument,
    window: &mut WindowConfig,
    ceil_mode: bool,
) -> Result<TypedHandle<RankedTensorType>> {
    let spatial = window.spatial_sizes(ctx, node, input)?;
    if ceil_mode {
        window.pad_for_ceil_mode(&spatial);
    }
    let input_shape = value_shape(ctx, input.get_type(ctx)).expect("checked to be ranked");
    let mut inferred = input_shape[..2].to_vec();
    inferred.extend(
        window
            .output_sizes(node, &spatial)?
            .into_iter()
            .map(Dimension::Static),
    );
    let declared = arg_type_to_type(ctx, &output.ty)?;
    TypedHandle::<RankedTensorType>::from_handle(
        refine_result_type(ctx, node, declared, Some(inferred.into()))?,
        ctx,
    )
}

/// Build an ONNX `Conv` node.
///
/// The optional bias is added along channel dimension 1.
fn build_conv(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
    (inputs, outputs): (&[Argument], &[Argument]),
    window: WindowConfig,
    group: usize,
) -> Result<Vec<Value>> {
    let num_inputs = inputs.len().clamp(2, 3);
    expect_arity(node, inputs.len(), num_inputs, outputs.len(), 1)?;
    let input = resolve_operand(ctx, ins, scopes, &inputs[0], node.name())?;
    let filter = resolve_operand(ctx, ins, scopes, &inputs[1], node.name())?;
    let spatial = window.spatial_sizes(ctx, node, input)?;
    let input_shape = value_shape(ctx, input.get_type(ctx)).expect("checked to be ranked");
    let filter_shape = value_shape(ctx, filter.get_type(ctx))
        .ok_or_else(|| input_error_noloc!(FromOnnxGraphErr::NotATensor(node.name().into())))?;
    let mut inferred = vec![input_shape[0].clone(), filter_shape[0].clone()];
    inferred.extend(
        window
            .output_sizes(node, &spatial)?
            .into_iter()
            .map(Dimension::Static),
    );
    let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
    let result_ty = TypedHandle::<RankedTensorType>::from_handle(
        refine_result_type(ctx, node, declared, Some(inferred.into()))?,
        ctx,
    )?;
    let params = (
        ConvParamsAttr { group },
        window.window_params(),
        window.pads,
    );
    let op = ConvOp::new(ctx, (input, filter), params, result_ty);
    ins.append_op(ctx, &op);
    let mut result = op.get_result(ctx);

    if let Some(bias) = inputs.get(2)
        && !matches!(bias.value_source, ValueSource::Optional)
    {
        let bias = resolve_operand(ctx, ins, scopes, bias, node.name())?;
        let bias = gen_channel_param(ctx, ins, node, bias, result)?;
        result = gen_binary(ctx, ins, node, result, bias, declared, AddOp::new)?;
    }
    Ok(vec![result])
}

/// Values shared by softmax variants.
struct SoftmaxParts {
    /// `x - m`, where `m` is the maximum of `x` along `axis`.
    /// `x - m <= 0` -> `exp(x - m) <= 1`, ensuring that `exp` does not overflow.
    shifted: Value,
    /// `exp(x - m)`.
    exp: Value,
    /// `sum(exp(x - m))` along `axis`, keeping the reduced dimension.
    sum: Value,
}

/// Build [SoftmaxParts] of `input` along `axis`.
fn gen_softmax_parts(
    ctx: &mut Context,
    ins: &mut OpInserter,
    node: &Node,
    input: Value,
    axis: usize,
) -> Result<SoftmaxParts> {
    let input_ty = input.get_type(ctx);
    let max = gen_reduce(
        ctx,
        ins,
        node,
        input,
        (vec![axis], true),
        None,
        ReduceMaxOp::new,
    )?;
    let shifted = gen_binary(ctx, ins, node, input, max, input_ty, SubOp::new)?;
    let exp = ExpOp::new(ctx, shifted);
    ins.append_op(ctx, &exp);
    let exp = exp.get_result(ctx);
    let sum = gen_reduce(
        ctx,
        ins,
        node,
        exp,
        (vec![axis], true),
        None,
        ReduceSumOp::new,
    )?;
    Ok(SoftmaxParts { shifted, exp, sum })
}

/// Generate a reduction of `reduced_dims` of the tensor `input` and return its result.
///
/// The result type is the ONNX result shape, refined with the `declared` type if
/// there is one. burn declares the rank-0 result of a full reduction without
/// `keepdims` as a tensor of shape `[1]`, so that result is reshaped to `declared`.
fn gen_reduce<T: Op>(
    ctx: &mut Context,
    ins: &mut OpInserter,
    node: &Node,
    input: Value,
    (reduced_dims, keepdims): (Vec<usize>, bool),
    declared: Option<TypeHandle>,
    new_op: ReduceOpBuilder<T>,
) -> Result<Value> {
    let Ok(input_ty) = TypedHandle::<RankedTensorType>::from_handle(input.get_type(ctx), ctx)
    else {
        return input_err_noloc!(FromOnnxGraphErr::NotATensor(node.name().to_string()));
    };
    let (element_type, inferred) = {
        let input_ty = input_ty.deref(ctx);
        (
            input_ty.element_type(),
            onnx_reduced_shape(input_ty.shape(), &reduced_dims, keepdims),
        )
    };
    let inferred_ty: TypeHandle = RankedTensorType::get(ctx, element_type, inferred.clone()).into();
    let result_ty = match declared {
        Some(declared) => refine_result_type(ctx, node, declared, Some(inferred.clone()))?,
        None => inferred_ty,
    };
    let reduce_ty =
        if value_shape(ctx, result_ty).is_some_and(|shape| shape.rank() == inferred.rank()) {
            result_ty
        } else {
            inferred_ty
        };

    let reduce_ty = TypedHandle::<RankedTensorType>::from_handle(reduce_ty, ctx)?;
    let op = new_op(ctx, input, reduced_dims, keepdims, reduce_ty);
    let mut result = op.get_operation().deref(ctx).get_result(0);
    ins.append_op(ctx, &op);

    if TypeHandle::from(reduce_ty) != result_ty {
        let result_ty = TypedHandle::<RankedTensorType>::from_handle(result_ty, ctx)?;
        require_static_reshape(ctx, node, result_ty)?;
        let reshape = ReshapeOp::new(ctx, result, vec![], result_ty);
        result = reshape.get_result(ctx);
        ins.append_op(ctx, &reshape);
    }
    Ok(result)
}

/// Build the comparison `node` of two broadcast operands, with an `i1` result.
fn build_compare<T: CompareOpInterface + Op>(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
    (inputs, outputs): (&[Argument], &[Argument]),
) -> Result<Vec<Value>> {
    expect_arity(node, inputs.len(), 2, outputs.len(), 1)?;
    let lhs = resolve_operand(ctx, ins, scopes, &inputs[0], node.name())?;
    let rhs = resolve_operand(ctx, ins, scopes, &inputs[1], node.name())?;
    let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
    let result = gen_binary(ctx, ins, node, lhs, rhs, declared, T::new)?;
    Ok(vec![result])
}

/// Build an ONNX `Range`: a rank 1 tensor of integers in `[start, limit)`, with the element
/// at position `i` being `start + i * delta`.
///
/// - `start` and `limit` must be constants or shape values.
/// - `delta` must be a positive constant.
///
/// The number of elements in the built range is `max(ceil((limit - start) / delta), 0)`.
/// Since the import computes `limit - start` symbolically, each runtime dimension size in
/// `start` must also be a summand of `limit`.
fn build_range(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
    range: &RangeNode,
) -> Result<Vec<Value>> {
    let (inputs, outputs) = (&range.inputs, &range.outputs);
    expect_arity(node, inputs.len(), 3, outputs.len(), 1)?;
    let unsupported = || input_error_noloc!(FromOnnxGraphErr::UnsupportedRange(range.name.clone()));
    let unknown_size =
        || input_error_noloc!(FromOnnxGraphErr::UnknownRangeSize(range.name.clone()));
    let resolve = |input: &RangeInput| match input {
        RangeInput::Static(value) => Ok(ShapeElement::Constant(*value)),
        RangeInput::StaticFloat(_) => Err(unsupported()),
        RangeInput::Runtime(input) => {
            match &resolve_shape_value(scopes, &inputs[input.input_index], &range.name)?[..] {
                [element] => Ok(element.clone()),
                _ => Err(unsupported()),
            }
        }
    };
    let config = &range.config;
    let start = resolve(&config.start)?;
    let limit = resolve(&config.limit)?;
    let delta = resolve(&config.delta)?
        .constant()
        .filter(|delta| *delta > 0)
        .ok_or_else(unsupported)?;
    let dtype = arg_dtype(&outputs[0].ty)
        .filter(|dtype| !dtype.is_float() && !matches!(dtype, DType::Bool(_)))
        .ok_or_else(unsupported)?;
    let delta_size = usize::try_from(delta).map_err(|_| unsupported())?;

    let distance = limit.checked_sub(&start).ok_or_else(unknown_size)?;
    let (size_dim, size) = match distance.constant() {
        Some(distance) => {
            let distance = usize::try_from(distance.max(0)).map_err(|_| unknown_size())?;
            (Dimension::Static(distance.div_ceil(delta_size)), None)
        }
        None => {
            let distance = distance.gen_index(ctx, ins).ok_or_else(unknown_size)?;
            let size = gen_div_ceil(ctx, ins, distance, delta_size);
            (Dimension::Dynamic, Some(size))
        }
    };

    let element_type = dtype_to_type(ctx, dtype)?;
    let start = match start.constant() {
        Some(start) => gen_scalar_constant_from_i64(ctx, ins, start, dtype)?,
        None => {
            if dtype != DType::I64 {
                return input_err_noloc!(FromOnnxGraphErr::RangeStartType(range.name.clone()));
            }
            let start = start.gen_index(ctx, ins).ok_or_else(unsupported)?;
            let op = IndexToIntegerOp::new(ctx, start, element_type);
            ins.append_op(ctx, &op);
            op.get_result(ctx)
        }
    };
    let delta = gen_scalar_constant_from_i64(ctx, ins, delta, dtype)?;
    let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
    let result_ty = TypedHandle::<RankedTensorType>::from_handle(
        refine_result_type(ctx, node, declared, Some(vec![size_dim].into()))?,
        ctx,
    )?;
    let size = size.filter(|_| result_ty.deref(ctx).num_dynamic_dimensions() != 0);
    let op = RangeOp::new(ctx, start, delta, size, result_ty);
    ins.append_op(ctx, &op);
    Ok(vec![op.get_result(ctx)])
}

/// [Refine](refine_result_type) `node`'s `declared` result tensor type
/// with dimension `sizes` and generate code to compute the result's
/// dynamic dimension sizes.
///
/// Returns the result type and the generated sizes.
fn gen_sized_result(
    ctx: &mut Context,
    ins: &mut OpInserter,
    node: &Node,
    declared: TypeHandle,
    sizes: Vec<ShapeElement>,
) -> Result<(TypedHandle<RankedTensorType>, Vec<Value>)> {
    let negative = || input_error_noloc!(FromOnnxGraphErr::NegativeSize(node.name().to_string()));
    let inferred = sizes
        .iter()
        .map(|size| match size {
            ShapeElement::Constant(size) => usize::try_from(*size)
                .map(Dimension::Static)
                .map_err(|_| negative()),
            size if size.lower_bound() < 0 => Err(negative()),
            _ => Ok(Dimension::Dynamic),
        })
        .collect::<Result<Shape>>()?;
    let result_ty = TypedHandle::<RankedTensorType>::from_handle(
        refine_result_type(ctx, node, declared, Some(inferred.clone()))?,
        ctx,
    )?;
    let result_shape = result_ty.deref(ctx).shape().clone();
    // The declared rank must equal the number of sizes.
    if result_shape.rank() != inferred.rank() {
        return input_err_noloc!(FromOnnxGraphErr::ShapeConflict {
            node: node.name().to_string(),
            declared: result_shape,
            inferred,
        });
    }
    let dynamic_dims = sizes
        .iter()
        .zip(result_shape.iter())
        .filter(|(_, dim_size)| matches!(dim_size, Dimension::Dynamic))
        .map(|(size, _)| {
            size.gen_index(ctx, ins)
                .expect("the lower bound of a size is not negative")
        })
        .collect();
    Ok((result_ty, dynamic_dims))
}

/// Build an ONNX `Expand` of `input` to the shape value `target`, with ONNX broadcasting.
///
/// Each result dimension's size is calculated by the first matching case:
///
/// ```text
/// t      if i is absent or i = 1
/// i      if t is absent or t = 1
/// error  if i and t are different constants
/// t      if t is a constant          (assumes i = t)
/// i      otherwise                   (assumes t = 1 or t = i)
/// ```
///
/// where:
/// - `i` is the aligned `input` dimension's size
/// - `t` is the aligned `target` size
fn build_expand(
    ctx: &mut Context,
    ins: &mut OpInserter,
    node: &Node,
    input: Value,
    target: &[ShapeElement],
    declared: TypeHandle,
) -> Result<Vec<Value>> {
    let input_shape = value_shape(ctx, input.get_type(ctx))
        .ok_or_else(|| input_error_noloc!(FromOnnxGraphErr::NotATensor(node.name().to_string())))?;
    let rank = input_shape.rank().max(target.len());
    let not_expandable = || {
        let target = iter_with_sep_by(
            target.iter(),
            ListSeparator::CharSpace(','),
            |element, _, _, f| match element.constant() {
                Some(size) => write!(f, "{size}"),
                None => write!(f, "?"),
            },
        );
        input_error_noloc!(FromOnnxGraphErr::NotExpandable {
            node: node.name().to_string(),
            input: input_shape.clone(),
            target: enclosed("[", "]", target).disp(ctx).to_string(),
        })
    };
    let sizes = (0..rank)
        .map(|dim| {
            let input_dim = (dim + input_shape.rank()).checked_sub(rank);
            let target_size = (dim + target.len()).checked_sub(rank).map(|i| &target[i]);
            let input_size =
                |input_dim: usize| ShapeElement::of_dim(input, input_dim, &input_shape[input_dim]);
            Ok(match (input_dim, target_size) {
                (None, Some(target_size)) => target_size.clone(),
                (Some(input_dim), None) => input_size(input_dim),
                (Some(input_dim), Some(target_size)) => {
                    match (&input_shape[input_dim], target_size.constant()) {
                        (_, Some(1)) => input_size(input_dim),
                        (Dimension::Static(1), _) => target_size.clone(),
                        (&Dimension::Static(size), Some(target_size))
                            if i64::try_from(size).ok() != Some(target_size) =>
                        {
                            return Err(not_expandable());
                        }
                        (Dimension::Static(_), _) => input_size(input_dim),
                        (Dimension::Dynamic, Some(_)) => target_size.clone(),
                        (Dimension::Dynamic, None) => input_size(input_dim),
                    }
                }
                (None, None) => unreachable!("each dimension is in the input or the target"),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let (result_ty, dynamic_dims) = gen_sized_result(ctx, ins, node, declared, sizes)?;
    let result = if TypedHandle::<RankedTensorType>::from_handle(input.get_type(ctx), ctx).is_ok() {
        let op = BroadcastOp::new(ctx, input, dynamic_dims, result_ty);
        ins.append_op(ctx, &op);
        op.get_result(ctx)
    } else {
        let op = SplatOp::new(ctx, input, dynamic_dims, result_ty);
        ins.append_op(ctx, &op);
        op.get_result(ctx)
    };
    Ok(vec![result])
}

/// Build an ONNX `Attention` of rank 4 inputs:
///
/// ```text
/// softmax(Q * transpose(K) * scale + mask) * V
/// ```
///
/// where the softmax is along the last dimension.
///
/// A boolean `mask` is replaced by `mask ? 0 : -inf`.
fn build_attention(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    node: &Node,
    attention: &AttentionNode,
) -> Result<Vec<Value>> {
    let (inputs, outputs, config) = (&attention.inputs, &attention.outputs, &attention.config);
    let unsupported = |feature: &str| {
        input_err_noloc!(FromOnnxGraphErr::UnsupportedAttention {
            node: attention.name.clone(),
            feature: feature.to_string(),
        })
    };
    let is_provided = |input: &&Argument| !matches!(input.value_source, ValueSource::Optional);
    // The mask is optional, and the past key and value inputs after it are checked below.
    let num_inputs = inputs.len().min(4);
    expect_arity(node, num_inputs, num_inputs.max(3), outputs.len(), 1)?;
    if inputs.iter().skip(4).any(|input| is_provided(&input)) {
        return unsupported("past key and value inputs");
    }
    if config.is_causal {
        return unsupported("a causal mask");
    }
    if config.softcap != 0.0 {
        return unsupported("a softcap");
    }

    let [query, key, value] =
        [0, 1, 2].map(|i| resolve_operand(ctx, ins, scopes, &inputs[i], &attention.name));
    let (query, key, value) = (query?, key?, value?);
    let shapes = [query, key, value].map(|operand| value_shape(ctx, operand.get_type(ctx)));
    let [Some(query_shape), Some(key_shape), Some(_)] = &shapes else {
        return unsupported("scalar inputs");
    };
    if shapes.iter().flatten().any(|shape| shape.rank() != 4) {
        return unsupported("inputs of a rank other than 4");
    }
    if let (Dimension::Static(query_heads), Dimension::Static(key_heads)) =
        (&query_shape[1], &key_shape[1])
        && query_heads != key_heads
    {
        return unsupported("different numbers of query and key heads");
    }
    let dtype = arg_dtype(&inputs[0].ty).expect("an Attention query has an element type");
    let scale = match (config.scale, &query_shape[3]) {
        (Some(scale), _) => scale,
        (None, Dimension::Static(head_size)) => 1.0 / (*head_size as f64).sqrt(),
        (None, Dimension::Dynamic) => {
            return unsupported("a default scale for a dynamic head size");
        }
    };
    let element_type = dtype_to_type(ctx, dtype)?;
    let unknown_shape: TypeHandle =
        RankedTensorType::get(ctx, element_type, vec![Dimension::Dynamic; 4]).into();

    let key_transposed = TransposeOp::new(ctx, key, vec![0, 1, 3, 2]);
    ins.append_op(ctx, &key_transposed);
    let scores = gen_matmul(
        ctx,
        ins,
        node,
        query,
        key_transposed.get_result(ctx),
        unknown_shape,
    )?;
    let mut scores = gen_scaled(ctx, ins, node, (scores, dtype), scale as f32)?;
    let scores_ty = scores.get_type(ctx);
    if let Some(mask) = inputs.get(3).filter(is_provided) {
        let mask_value = resolve_operand(ctx, ins, scopes, mask, &attention.name)?;
        let mask_value = match arg_dtype(&mask.ty) {
            Some(DType::Bool(_)) => {
                let keep = gen_scalar_constant_from_f64(ctx, ins, 0.0, dtype)?;
                let discard = gen_scalar_constant_from_f64(ctx, ins, f64::NEG_INFINITY, dtype)?;
                let mask_shape = value_shape(ctx, mask_value.get_type(ctx)).unwrap_or_default();
                let mask_ty = RankedTensorType::get(ctx, element_type, mask_shape).into();
                let op = WhereOp::new(ctx, mask_value, keep, discard, mask_ty);
                ins.append_op(ctx, &op);
                op.get_result(ctx)
            }
            Some(mask_dtype) if mask_dtype.is_float() => mask_value,
            _ => return unsupported("an integer mask"),
        };
        scores = gen_binary(ctx, ins, node, scores, mask_value, scores_ty, AddOp::new)?;
    }
    let parts = gen_softmax_parts(ctx, ins, node, scores, 3)?;
    let weights = gen_binary(ctx, ins, node, parts.exp, parts.sum, scores_ty, DivOp::new)?;
    let declared = arg_type_to_type(ctx, &outputs[0].ty)?;
    let result = gen_matmul(ctx, ins, node, weights, value, declared)?;
    Ok(vec![result])
}

/// Build an ONNX `Unsqueeze` of `input : input_ty`.
///
/// Sets `result_shape[axes[i]] = 1`, and fills the other dimensions from `input`, in order.
/// onnx-ir ensures that `axes` are in bounds and unique.
fn build_unsqueeze(
    ctx: &mut Context,
    ins: &mut OpInserter,
    node: &Node,
    input: Value,
    input_ty: &ArgType,
    axes: &[i64],
) -> Result<Vec<Value>> {
    let not_a_tensor = || input_error_noloc!(FromOnnxGraphErr::NotATensor(node.name().to_string()));
    let input_shape = match input_ty {
        // This ONNX scalar is represented by a tensor of shape `[1]`.
        ArgType::ScalarTensor(_) => Shape::default(),
        _ => value_shape(ctx, input.get_type(ctx)).ok_or_else(not_a_tensor)?,
    };
    let element_type = value_element_type(ctx, input.get_type(ctx)).ok_or_else(not_a_tensor)?;

    let result_rank = input_shape.rank() + axes.len();
    let mut result_shape: Shape = vec![Dimension::Static(1); result_rank].into();
    // The result dimension of each input dimension.
    let kept_dims = (0..result_rank as i64)
        .filter(|dim| !axes.contains(dim) && !axes.contains(&(dim - result_rank as i64)));
    let mut dynamic_dims = Vec::new();
    for (input_dim, result_dim) in kept_dims.enumerate() {
        let size = &input_shape[input_dim];
        result_shape[result_dim as usize] = size.clone();
        if matches!(size, Dimension::Dynamic) {
            dynamic_dims.push(gen_dim_size(ctx, ins, input, input_dim));
        }
    }
    let result_ty = RankedTensorType::get(ctx, element_type, result_shape);

    let is_tensor = TypedHandle::<RankedTensorType>::from_handle(input.get_type(ctx), ctx).is_ok();
    let result = if is_tensor {
        let op = ReshapeOp::new(ctx, input, dynamic_dims, result_ty);
        ins.append_op(ctx, &op);
        op.get_result(ctx)
    } else {
        // The result has only one element.
        let op = SplatOp::new(ctx, input, dynamic_dims, result_ty);
        ins.append_op(ctx, &op);
        op.get_result(ctx)
    };
    Ok(vec![result])
}

/// Build an ONNX `Slice` of `input`, as a `tensor.extract_slice`.
///
/// `axes[i]` is sliced to `[starts[i], ends[i])`, with `steps[i]`.
/// The other dimensions remain as-is.
fn build_slice(
    ctx: &mut Context,
    ins: &mut OpInserter,
    node: &Node,
    input: Value,
    (starts, ends): (&[ShapeElement], &[ShapeElement]),
    (axes, steps): (&[i64], &[i64]),
) -> Result<Vec<Value>> {
    let name = || node.name().to_string();
    if TypedHandle::<RankedTensorType>::from_handle(input.get_type(ctx), ctx).is_err() {
        return input_err_noloc!(FromOnnxGraphErr::NotATensor(name()));
    }
    let mut sizes = gen_slice_sizes(ctx, ins, input);
    let rank = sizes.len();
    let mut offsets = vec![SliceParam::Static(0); rank];
    let mut slice_steps = vec![SliceParam::Static(1); rank];
    if [starts.len(), ends.len(), steps.len()] != [axes.len(); 3] {
        return input_err_noloc!(FromOnnxGraphErr::InvalidSliceParams(name()));
    }

    for (i, &axis) in axes.iter().enumerate() {
        // onnx-ir makes `axes` non-negative.
        let dim = usize::try_from(axis)
            .ok()
            .filter(|dim| *dim < rank && !axes[..i].contains(&axis))
            .ok_or_else(|| input_error_noloc!(FromOnnxGraphErr::InvalidSliceParams(name())))?;
        let step = usize::try_from(steps[i])
            .ok()
            .filter(|step| *step != 0)
            .ok_or_else(|| {
                input_error_noloc!(FromOnnxGraphErr::UnsupportedSliceStep {
                    node: name(),
                    step: steps[i],
                })
            })?;
        let unsupported_bound =
            || input_error_noloc!(FromOnnxGraphErr::UnsupportedSliceBound { node: name(), dim });
        let start = gen_slice_bound(ctx, ins, &starts[i], (input, dim), &sizes[dim])
            .ok_or_else(unsupported_bound)?;
        let end = gen_slice_bound(ctx, ins, &ends[i], (input, dim), &sizes[dim])
            .ok_or_else(unsupported_bound)?;
        sizes[dim] = match (&start, end) {
            (SliceParam::Static(start), SliceParam::Static(end)) => {
                SliceParam::Static(end.saturating_sub(*start).div_ceil(step))
            }
            (SliceParam::Static(0), SliceParam::Dynamic(end)) => {
                SliceParam::Dynamic(gen_div_ceil(ctx, ins, end, step))
            }
            _ => return Err(unsupported_bound()),
        };
        offsets[dim] = start;
        slice_steps[dim] = SliceParam::Static(step);
    }

    // We ignore the type declared by onnx-ir since it is incorrect for runtime bounds:
    // it uses the input's size for a sliced dimension.
    let op = ExtractSliceOp::new(ctx, input, offsets, sizes, slice_steps);
    ins.append_op(ctx, &op);
    Ok(vec![op.get_result(ctx)])
}

/// Generate code to normalize an ONNX `Slice` start or end `bound`
/// in `dim` of `tensor`, given its `dim_size`.
///
/// - A negative `bound` is relative to the end of the dimension: `bound + dim_size`.
/// - The result is clamped to `[0, dim_size]`.
///
/// Returns `None` if it cannot normalize `bound`.
fn gen_slice_bound(
    ctx: &mut Context,
    ins: &mut OpInserter,
    bound: &ShapeElement,
    (tensor, dim): (Value, usize),
    dim_size: &SliceParam,
) -> Option<SliceParam> {
    let bound = match (bound, dim_size) {
        (&ShapeElement::Constant(bound), SliceParam::Static(dim_size)) => {
            let magnitude = usize::try_from(bound.unsigned_abs()).unwrap_or(usize::MAX);
            return Some(SliceParam::Static(if bound < 0 {
                dim_size.saturating_sub(magnitude)
            } else {
                magnitude.min(*dim_size)
            }));
        }
        (ShapeElement::Constant(0), _) => return Some(SliceParam::Static(0)),
        // ONNX uses the largest integer for the end of a dimension of unknown size.
        (ShapeElement::Constant(i64::MAX), _) => return Some(dim_size.clone()),
        (&ShapeElement::Constant(bound), _) => {
            let bound = usize::try_from(bound).ok()?;
            gen_index_constant(ctx, ins, bound)
        }
        (bound, _) if *bound == ShapeElement::DimSize(TensorDimSize { tensor, dim }) => {
            return Some(dim_size.clone());
        }
        (bound, _) => bound.gen_index(ctx, ins)?,
    };
    let dim_size = match dim_size {
        SliceParam::Static(size) => gen_index_constant(ctx, ins, *size),
        SliceParam::Dynamic(size) => *size,
    };
    Some(SliceParam::Dynamic(gen_min(ctx, ins, bound, dim_size)))
}

/// Generate the matrix product of `lhs` and `rhs`, and return its result.
///
/// The `declared` result type is refined with the product shape of the operands.
fn gen_matmul(
    ctx: &mut Context,
    ins: &mut OpInserter,
    node: &Node,
    lhs: Value,
    rhs: Value,
    declared: TypeHandle,
) -> Result<Value> {
    let inferred = value_shape(ctx, lhs.get_type(ctx))
        .zip(value_shape(ctx, rhs.get_type(ctx)))
        .and_then(|(lhs, rhs)| matmul_shapes(&lhs, &rhs))
        .map(|shapes| shapes.result);
    let result_ty = TypedHandle::<RankedTensorType>::from_handle(
        refine_result_type(ctx, node, declared, inferred)?,
        ctx,
    )?;
    let op = MatMulOp::new(ctx, lhs, rhs, result_ty);
    let result = op.get_result(ctx);
    ins.append_op(ctx, &op);
    Ok(result)
}

/// Generate a reshape of the ranked tensor `input` to the static `shape`, and return its result.
fn gen_static_reshape(
    ctx: &mut Context,
    ins: &mut OpInserter,
    input: Value,
    shape: Shape,
) -> Result<Value> {
    let input_ty = TypedHandle::<RankedTensorType>::from_handle(input.get_type(ctx), ctx)?;
    let element_type = input_ty.deref(ctx).element_type();
    let result_ty = RankedTensorType::get(ctx, element_type, shape);
    let op = ReshapeOp::new(ctx, input, vec![], result_ty);
    ins.append_op(ctx, &op);
    Ok(op.get_result(ctx))
}

/// Check that the reshape `node` has a static result type.
fn require_static_reshape(
    ctx: &Context,
    node: &Node,
    result_ty: TypedHandle<RankedTensorType>,
) -> Result<()> {
    if result_ty.deref(ctx).num_dynamic_dimensions() != 0 {
        let result_ty: TypeHandle = result_ty.into();
        return input_err_noloc!(FromOnnxGraphErr::DynamicReshapeResult {
            node: node.name().to_string(),
            result: result_ty.disp(ctx).to_string(),
        });
    }
    Ok(())
}

/// Infer the result shape of an ONNX `Reshape` of `input_shape`, given the shape input `spec`.
///
/// `spec` is described in [gen_reshape_dynamic_dim_sizes].
fn infer_reshape_shape(input_shape: &Shape, spec: &[ShapeElement]) -> Shape {
    let mut result: Shape = spec
        .iter()
        .enumerate()
        .map(|(dim, element)| match element {
            ShapeElement::Constant(0) => input_shape.get(dim).cloned(),
            ShapeElement::Constant(size) => usize::try_from(*size).ok().map(Dimension::Static),
            ShapeElement::DimSize(_) | ShapeElement::Sum { .. } => None,
        })
        .map(|size| size.unwrap_or(Dimension::Dynamic))
        .collect();

    // Compute the `-1` dimension if all the other sizes are static.
    if let Some(inferred_dim) = spec
        .iter()
        .position(|element| *element == ShapeElement::Constant(-1))
    {
        let others: Shape = result
            .iter()
            .enumerate()
            .filter(|(dim, _)| *dim != inferred_dim)
            .map(|(_, size)| size.clone())
            .collect();
        if let (Some(total), Some(others)) = (input_shape.num_elements(), others.num_elements())
            && others != 0
            && total % others == 0
        {
            result[inferred_dim] = Dimension::Static(total / others);
        }
    }
    result
}

/// Generate code for the dynamic dimension sizes of `reshape_result_ty`.
///
/// The size of a dynamic result dimension `i` is computed from the ONNX shape input element
/// `spec[i]`:
/// - a [runtime size](ShapeElement::DimSize), assumed to be non-zero
/// - `0`: the size of `reshape_input` dimension `i`
/// - `-1`: the number of `reshape_input` elements, divided by the sizes of the other
///   result dimensions
fn gen_reshape_dynamic_dim_sizes(
    ctx: &mut Context,
    ins: &mut OpInserter,
    reshape_node: &Node,
    reshape_input: Value,
    spec: &[ShapeElement],
    reshape_result_ty: TypedHandle<RankedTensorType>,
) -> Result<Vec<Value>> {
    let result_shape = reshape_result_ty.deref(ctx).shape().clone();
    let input_rank = value_shape(ctx, reshape_input.get_type(ctx)).map_or(0, |shape| shape.rank());
    let not_computable = |ctx: &Context| {
        let result_ty: TypeHandle = reshape_result_ty.into();
        input_err_noloc!(FromOnnxGraphErr::DynamicReshapeResult {
            node: reshape_node.name().to_string(),
            result: result_ty.disp(ctx).to_string(),
        })
    };
    if spec.len() != result_shape.rank() {
        return not_computable(ctx);
    }

    // The result `dim` size. `None` if `spec[dim]` is `-1`.
    let known_result_dim_size = |dim: usize| match (&result_shape[dim], &spec[dim]) {
        (Dimension::Static(size), _) => Some(DimSizeProduct::of_static(*size)),
        (Dimension::Dynamic, &ShapeElement::DimSize(TensorDimSize { tensor, dim })) => {
            Some(DimSizeProduct::of_dims(ctx, tensor, [dim]))
        }
        (Dimension::Dynamic, ShapeElement::Constant(0)) if dim < input_rank => {
            Some(DimSizeProduct::of_dims(ctx, reshape_input, [dim]))
        }
        (Dimension::Dynamic, _) => None,
    };

    let mut sizes = Vec::new();
    for (dim, size) in result_shape.iter().enumerate() {
        if !matches!(size, Dimension::Dynamic) {
            continue;
        }
        let size = if spec[dim] == ShapeElement::Constant(-1) {
            // `reshape_input` element count / product of the other result dimension sizes.
            (0..result_shape.rank())
                .filter(|other| *other != dim)
                .map(known_result_dim_size)
                .collect::<Option<Vec<_>>>()
                .map(|others| {
                    let divisor = others
                        .into_iter()
                        .fold(DimSizeProduct::of_static(1), |product, size| product * size);
                    let dividend = DimSizeProduct::of_dims(ctx, reshape_input, 0..input_rank);
                    (dividend, Some(divisor))
                })
        } else {
            // `spec[dim]` is a runtime size or `0`.
            known_result_dim_size(dim).map(|size| (size, None))
        };
        let Some(size) = size else {
            return not_computable(ctx);
        };
        sizes.push(size);
    }
    Ok(sizes
        .into_iter()
        .map(|(dividend, divisor)| match divisor {
            Some(divisor) => dividend.gen_quotient(divisor, ctx, ins),
            None => dividend.gen_value(ctx, ins),
        })
        .collect())
}

/// Product of `dims`, or [Dimension::Dynamic] if one of `dims` is dynamic.
fn dimension_product(dims: &[Dimension]) -> Dimension {
    Shape::from(dims.to_vec())
        .num_elements()
        .map_or(Dimension::Dynamic, Dimension::Static)
}

/// Resolve the matrix operand `arg`, and `transpose` it if set.
///
/// A constant is transposed at import time, and a runtime value with `onnx.transpose`.
fn resolve_matrix_operand(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    arg: &Argument,
    transpose: bool,
    node_name: &str,
) -> Result<Value> {
    let is_constant = matches!(
        arg.value_source,
        ValueSource::Constant | ValueSource::Static(_)
    );
    if transpose && is_constant {
        return materialize_transposed_constant(ctx, ins, arg, node_name);
    }
    let value = resolve_operand(ctx, ins, scopes, arg, node_name)?;
    if value_shape(ctx, value.get_type(ctx)).is_none_or(|shape| shape.rank() != 2) {
        return input_err_noloc!(FromOnnxGraphErr::NotAMatrix(
            arg.name.clone(),
            node_name.to_string()
        ));
    }
    if !transpose {
        return Ok(value);
    }
    let op = TransposeOp::new(ctx, value, vec![1, 0]);
    let result = op.get_result(ctx);
    ins.append_op(ctx, &op);
    Ok(result)
}

/// Generate `value * scale` and return its result.
///
/// For an integer `dtype`, `scale` must be an integer in the range of `dtype`.
/// `dtype` provides signedness that was lost in [dtype_to_type] for `value`.
fn gen_scaled(
    ctx: &mut Context,
    ins: &mut OpInserter,
    node: &Node,
    (value, dtype): (Value, DType),
    scale: f32,
) -> Result<Value> {
    if scale == 1.0 {
        return Ok(value);
    }
    if !dtype.is_float() {
        let (min, max): (i128, i128) = match dtype {
            DType::I8 => (i8::MIN.into(), i8::MAX.into()),
            DType::I16 => (i16::MIN.into(), i16::MAX.into()),
            DType::I32 => (i32::MIN.into(), i32::MAX.into()),
            DType::I64 => (i64::MIN.into(), i64::MAX.into()),
            DType::U8 => (0, u8::MAX.into()),
            DType::U16 => (0, u16::MAX.into()),
            DType::U32 => (0, u32::MAX.into()),
            DType::U64 => (0, u64::MAX.into()),
            _ => (1, 0),
        };
        // `as` saturates, and the range of `i128` contains all the ranges above.
        if scale.fract() != 0.0 || !(min..=max).contains(&(scale as i128)) {
            return input_err_noloc!(FromOnnxGraphErr::ScaleNotRepresentable {
                node: node.name().to_string(),
                dtype: format!("{dtype:?}"),
                scale,
            });
        }
    }
    let scale = gen_scalar_constant_from_f64(ctx, ins, scale.into(), dtype)?;
    let value_ty = value.get_type(ctx);
    gen_binary(ctx, ins, node, value, scale, value_ty, MulOp::new)
}

/// Generate a scalar constant of `dtype` from `value`.
fn gen_scalar_constant_from_i64(
    ctx: &mut Context,
    ins: &mut OpInserter,
    value: i64,
    dtype: DType,
) -> Result<Value> {
    let data = TensorData::new(vec![value], Vec::<usize>::new()).convert_dtype(dtype);
    let element_type = dtype_to_type(ctx, dtype)?;
    let op = ConstantOp::new(ctx, constant_value_attr(ctx, &data, element_type)?);
    ins.append_op(ctx, &op);
    Ok(op.get_result(ctx))
}

/// Generate a scalar constant of `dtype` from `value`.
fn gen_scalar_constant_from_f64(
    ctx: &mut Context,
    ins: &mut OpInserter,
    value: f64,
    dtype: DType,
) -> Result<Value> {
    let data = TensorData::new(vec![value], Vec::<usize>::new()).convert_dtype(dtype);
    let element_type = dtype_to_type(ctx, dtype)?;
    let op = ConstantOp::new(ctx, constant_value_attr(ctx, &data, element_type)?);
    ins.append_op(ctx, &op);
    Ok(op.get_result(ctx))
}

/// Reshape the per-channel vector `param` of shape `[C]` to `[C, 1, ...]`,
/// with one dimension for each dimension of `input`, except its batch dimension 0.
fn gen_channel_param(
    ctx: &mut Context,
    ins: &mut OpInserter,
    node: &Node,
    param: Value,
    input: Value,
) -> Result<Value> {
    let input_shape = value_shape(ctx, input.get_type(ctx)).unwrap_or_default();
    let param_shape = value_shape(ctx, param.get_type(ctx)).unwrap_or_default();
    if input_shape.rank() < 2 || param_shape.rank() != 1 {
        return input_err_noloc!(FromOnnxGraphErr::ChannelParamShape {
            node: node.name().to_string(),
            input: input.get_type(ctx).disp(ctx).to_string(),
            param: param.get_type(ctx).disp(ctx).to_string(),
        });
    }
    if input_shape.rank() == 2 {
        // `[N, C]` broadcasts `[C]` along dimension 1.
        return Ok(param);
    }
    let element_type = TypedHandle::<RankedTensorType>::from_handle(param.get_type(ctx), ctx)?
        .deref(ctx)
        .element_type();
    let mut shape = vec![Dimension::Static(1); input_shape.rank() - 1];
    shape[0] = param_shape[0].clone();
    let result_ty = RankedTensorType::get(ctx, element_type, shape);
    let dynamic_dims = if matches!(param_shape[0], Dimension::Dynamic) {
        vec![DimSizeProduct::of_dims(ctx, param, 0..1).gen_value(ctx, ins)]
    } else {
        vec![]
    };
    let op = ReshapeOp::new(ctx, param, dynamic_dims, result_ty);
    ins.append_op(ctx, &op);
    Ok(op.get_result(ctx))
}

/// Refine the `declared` tensor type of a node result with its `inferred` shape.
///
/// Each dimension size is computed as `declared ⊓ inferred`,
/// where `?` is ⊤ and `n ⊓ m` is ⊥ (an error) for `n ≠ m`.
///
/// If `declared` is not a tensor or has a different rank than `inferred`,
/// it is returned unchanged.
fn refine_result_type(
    ctx: &Context,
    node: &Node,
    declared: TypeHandle,
    inferred: Option<Shape>,
) -> Result<TypeHandle> {
    let Ok(declared_tensor) = TypedHandle::<RankedTensorType>::from_handle(declared, ctx) else {
        return Ok(declared);
    };
    let (element_type, declared_shape) = {
        let tensor = declared_tensor.deref(ctx);
        (tensor.element_type(), tensor.shape().clone())
    };
    let Some(inferred) = inferred.filter(|inferred| inferred.rank() == declared_shape.rank())
    else {
        return Ok(declared);
    };

    let Some(shape) = declared_shape.merge(&inferred) else {
        return input_err_noloc!(FromOnnxGraphErr::ShapeConflict {
            node: node.name().to_string(),
            declared: declared_shape,
            inferred,
        });
    };
    Ok(RankedTensorType::get(ctx, element_type, shape).into())
}

/// Resolve an argument to an existing or newly materialized SSA value.
fn resolve_operand(
    ctx: &mut Context,
    ins: &mut OpInserter,
    scopes: &mut ValueScopes,
    arg: &Argument,
    node_name: &str,
) -> Result<Value> {
    let as_value = |definition: &Definition| match definition {
        Definition::Value(value) => Ok(*value),
        Definition::Shape(_) => input_err_noloc!(FromOnnxGraphErr::ShapeValueAsOperand {
            name: arg.name.clone(),
            node: node_name.to_string(),
        }),
    };
    match arg.value_source {
        ValueSource::Dynamic => scopes
            .lookup(&arg.name)
            .ok_or_else(|| input_error_noloc!(FromOnnxGraphErr::UndefinedValue(arg.name.clone())))
            .and_then(as_value),

        // Materialize a constant at its first use, and share it with all its other uses.
        ValueSource::Constant => match scopes.lookup(&arg.name) {
            Some(definition) => as_value(definition),
            None => {
                let value = materialize_constant(ctx, ins, arg)?;
                name_value(ctx, value, &arg.name);
                scopes.insert(&arg.name, Definition::Value(value))?;
                Ok(value)
            }
        },

        ValueSource::Static(id) => match scopes.lookup_static(id) {
            Some(value) => Ok(value),
            None => {
                let value = materialize_constant(ctx, ins, arg)?;
                scopes.insert_static(id, value);
                Ok(value)
            }
        },

        ValueSource::Optional => input_err_noloc!(FromOnnxGraphErr::OptionalInput(
            arg.name.clone(),
            node_name.to_string()
        )),
    }
}

/// Resolve `arg`'s elements.
///
/// `arg` must be a constant integer tensor or scalar, or a [shape value](Definition::Shape).
fn resolve_shape_value(
    scopes: &ValueScopes,
    arg: &Argument,
    node_name: &str,
) -> Result<Vec<ShapeElement>> {
    let not_a_shape = || {
        input_error_noloc!(FromOnnxGraphErr::NotAShapeValue {
            name: arg.name.clone(),
            node: node_name.to_string(),
        })
    };
    if !matches!(arg.value_source, ValueSource::Dynamic) {
        let values = arg
            .value()
            .and_then(|data| data.to_i64_vec().ok())
            .ok_or_else(not_a_shape)?;
        return Ok(values.into_iter().map(ShapeElement::Constant).collect());
    }
    match scopes.lookup(&arg.name) {
        Some(Definition::Shape(elements)) => Ok(elements.clone()),
        Some(Definition::Value(_)) => Err(not_a_shape()),
        None => input_err_noloc!(FromOnnxGraphErr::UndefinedValue(arg.name.clone())),
    }
}

/// Does a node with `inputs` compute a [shape value](Definition::Shape)?
///
/// Returns true when at least one input is a shape value and all inputs are either a shape
/// value or an integer constant.
fn is_shape_computation(scopes: &ValueScopes, inputs: &[Argument]) -> bool {
    let is_shape = |input: &Argument| {
        matches!(input.value_source, ValueSource::Dynamic)
            && matches!(scopes.lookup(&input.name), Some(Definition::Shape(_)))
    };
    let is_integer_constant = |input: &Argument| {
        !matches!(input.value_source, ValueSource::Dynamic)
            && input.value().is_some_and(|data| !data.dtype().is_float())
    };
    inputs.iter().any(is_shape)
        && inputs
            .iter()
            .all(|input| is_shape(input) || is_integer_constant(input))
}

/// Resolve the shape value `inputs` of `node_name`, and return their elements at each
/// position of their broadcast. An input of length 1 is repeated at each position.
fn resolve_shape_operands(
    scopes: &ValueScopes,
    inputs: &[Argument],
    node_name: &str,
) -> Result<Vec<Vec<ShapeElement>>> {
    let operands = inputs
        .iter()
        .map(|input| resolve_shape_value(scopes, input, node_name))
        .collect::<Result<Vec<_>>>()?;
    let len = operands.iter().map(Vec::len).max().unwrap_or(0);
    if operands
        .iter()
        .any(|operand| operand.len() != len && operand.len() != 1)
    {
        return input_err_noloc!(FromOnnxGraphErr::ShapeLengthMismatch(node_name.to_string()));
    }
    Ok((0..len)
        .map(|position| {
            operands
                .iter()
                .map(|operand| operand[position.min(operand.len() - 1)].clone())
                .collect()
        })
        .collect())
}

/// Try and determine `lhs == rhs` statically.
fn shape_elements_equal(lhs: &ShapeElement, rhs: &ShapeElement) -> Option<bool> {
    if lhs == rhs {
        return Some(true);
    }
    match (lhs.constant(), rhs.constant()) {
        (Some(_), Some(_)) => Some(false),
        // A constant can't equal an element whose lowest value is larger.
        (Some(constant), None) if constant < rhs.lower_bound() => Some(false),
        (None, Some(constant)) if constant < lhs.lower_bound() => Some(false),
        _ => None,
    }
}

/// Materialize the constant `arg` as a new `onnx.constant`.
fn materialize_constant(ctx: &mut Context, ins: &mut OpInserter, arg: &Argument) -> Result<Value> {
    let data = arg.value().ok_or_else(|| {
        input_error_noloc!(FromOnnxGraphErr::MissingConstantData(arg.name.clone()))
    })?;
    let result_ty = arg_type_to_type(ctx, &arg.ty)?;
    let value_attr = constant_value_attr(ctx, &data, result_ty)?;

    let op = ConstantOp::new(ctx, value_attr);
    let result = op.get_result(ctx);
    ins.append_op(ctx, &op);
    Ok(result)
}

/// Swap `arg`'s two dimensions into a new result.
fn materialize_transposed_constant(
    ctx: &mut Context,
    ins: &mut OpInserter,
    arg: &Argument,
    node_name: &str,
) -> Result<Value> {
    let data = arg.value().ok_or_else(|| {
        input_error_noloc!(FromOnnxGraphErr::MissingConstantData(arg.name.clone()))
    })?;
    let element_size = data.dtype().size();
    let bytes = data.as_bytes();
    let &[rows, cols] = &data.shape()[..] else {
        return input_err_noloc!(FromOnnxGraphErr::NotAMatrix(
            arg.name.clone(),
            node_name.to_string()
        ));
    };
    if bytes.len() != rows * cols * element_size {
        return input_err_noloc!(FromOnnxGraphErr::MissingConstantData(arg.name.clone()));
    }

    let mut transposed = Vec::with_capacity(bytes.len());
    for col in 0..cols {
        for row in 0..rows {
            let start = (row * cols + col) * element_size;
            transposed.extend_from_slice(&bytes[start..start + element_size]);
        }
    }

    let ArgType::Tensor(tensor_ty) = &arg.ty else {
        return input_err_noloc!(FromOnnxGraphErr::NotAMatrix(
            arg.name.clone(),
            node_name.to_string()
        ));
    };
    let element_type = dtype_to_type(ctx, tensor_ty.dtype)?;
    let result_ty: TypeHandle = RankedTensorType::get(
        ctx,
        element_type,
        vec![Dimension::Static(cols), Dimension::Static(rows)],
    )
    .into();
    let value_attr = constant_value_attr_from_bytes(ctx, data.dtype(), transposed, result_ty)?;

    let op = ConstantOp::new(ctx, value_attr);
    let result = op.get_result(ctx);
    ins.append_op(ctx, &op);
    Ok(result)
}

/// Convert an ONNX name to a pliron identifier.
fn to_identifier(name: &str) -> Result<Identifier> {
    Identifier::try_from(name).map_err(|err| input_error_noloc!(err))
}

/// Preserve ONNX names that are valid pliron identifiers.
fn name_value(ctx: &Context, value: Value, name: &str) {
    if let Ok(identifier) = Identifier::try_from(name) {
        value.set_name(ctx, Some(identifier));
    }
}

/// Validate a node's input and output counts.
fn expect_arity(
    node: &Node,
    num_inputs: usize,
    expected_inputs: usize,
    num_outputs: usize,
    expected_outputs: usize,
) -> Result<()> {
    if num_inputs != expected_inputs {
        return input_err_noloc!(FromOnnxGraphErr::NumInputs {
            node: node.name().to_string(),
            expected: expected_inputs,
            got: num_inputs,
        });
    }
    if num_outputs != expected_outputs {
        return input_err_noloc!(FromOnnxGraphErr::NumOutputs {
            node: node.name().to_string(),
            expected: expected_outputs,
            got: num_outputs,
        });
    }
    Ok(())
}

/// NodeType is private; extract the operator and name from Display output.
fn node_kind(node: &Node) -> String {
    node.to_string()
        .lines()
        .next()
        .unwrap_or_default()
        .trim()
        .to_string()
}
