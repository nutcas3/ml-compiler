use super::shared::{
    ctype, emit_flat_thread_prologue, linear_index_expr, node_at, static_shape, usize_literal,
};
use crate::backend::cuda::CudaKernel;
use crate::ir::{CompilerIr, DType, Diagnostic, NodeId, Op, ReduceOp};
use std::collections::BTreeSet;
use std::fmt::Write as _;

pub(super) fn emit_reduce_body(
    ir: &CompilerIr,
    kernel: &CudaKernel,
    source: &mut String,
) -> Result<(), Vec<Diagnostic>> {
    emit_flat_thread_prologue(source, kernel.output_shape());
    let output_node = node_at(ir, kernel.output());
    let Op::Reduce {
        op,
        input,
        axes,
        keepdims,
    } = &output_node.op
    else {
        return Err(vec![Diagnostic::error(
            "invalid_cuda_kernel_ir",
            "reduction kernel output is not a reduction operation",
            Some(kernel.output()),
        )]);
    };
    let input_node = node_at(ir, *input);
    let input_shape = static_shape(&input_node.ty.shape).ok_or_else(|| {
        vec![Diagnostic::error(
            "unsupported_cuda_dynamic_shape",
            "CUDA reduction emission requires static input shapes",
            Some(*input),
        )]
    })?;

    let dtype = output_node.ty.dtype;
    if !matches!(
        (dtype, *op),
        (DType::F32, _) | (DType::I32, ReduceOp::Max | ReduceOp::Min)
    ) {
        return Err(vec![Diagnostic::error(
            "unsupported_cuda_lowering",
            format!(
                "reduction {op} over dtype {dtype} does not have a correctness-preserving CUDA lowering"
            ),
            Some(kernel.output()),
        )]);
    }
    let identity = reduction_identity(dtype, *op);
    let _ = writeln!(source, "        {} mlc_acc = {identity};", ctype(dtype));

    let input_coords = reduction_coordinate_template(
        input_shape.len(),
        kernel.output_shape().len(),
        axes,
        *keepdims,
    );
    emit_reduction_loops(
        source,
        *input,
        &input_shape,
        axes,
        0,
        &input_coords,
        dtype,
        *op,
        4,
    );

    if matches!(op, ReduceOp::Mean) {
        let count = axes
            .iter()
            .map(|axis| input_shape[*axis])
            .product::<usize>()
            .max(1);
        let _ = writeln!(source, "        mlc_acc = __fdiv_rn(mlc_acc, {count}.0f);");
    }
    let _ = writeln!(
        source,
        "        mlc_tensor_{}[mlc_linear] = mlc_acc;",
        kernel.output().index()
    );
    source.push_str(
        "    }
",
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_reduction_loops(
    source: &mut String,
    input: NodeId,
    input_shape: &[usize],
    axes: &[usize],
    level: usize,
    input_coords: &[String],
    dtype: DType,
    op: ReduceOp,
    indent: usize,
) {
    let padding = "  ".repeat(indent);
    if level == axes.len() {
        let index = linear_index_expr(input_coords, input_shape);
        let value = format!("mlc_tensor_{}[{index}]", input.index());
        let update = match (dtype, op) {
            (DType::F32, ReduceOp::Sum | ReduceOp::Mean) => {
                format!("mlc_acc = __fadd_rn(mlc_acc, {value});")
            }
            (DType::F32, ReduceOp::Max) => format!("mlc_acc = fmaxf(mlc_acc, {value});"),
            (DType::F32, ReduceOp::Min) => format!("mlc_acc = fminf(mlc_acc, {value});"),
            (DType::I32, ReduceOp::Max) => {
                format!("mlc_acc = mlc_acc > {value} ? mlc_acc : {value};")
            }
            (DType::I32, ReduceOp::Min) => {
                format!("mlc_acc = mlc_acc < {value} ? mlc_acc : {value};")
            }
            (DType::I32, ReduceOp::Sum | ReduceOp::Mean) | (DType::Bool, _) => {
                unreachable!("unsupported reduction combinations are rejected before emission")
            }
        };
        let _ = writeln!(source, "{padding}{update}");
        return;
    }

    let reduction_axis = axes[level];
    let extent = input_shape[reduction_axis];
    let _ = writeln!(
        source,
        "{padding}for (size_t mlc_reduce_{reduction_axis} = 0; mlc_reduce_{reduction_axis} < {}; ++mlc_reduce_{reduction_axis}) {{",
        usize_literal(extent)
    );
    emit_reduction_loops(
        source,
        input,
        input_shape,
        axes,
        level + 1,
        input_coords,
        dtype,
        op,
        indent + 1,
    );
    let _ = writeln!(source, "{padding}}}");
}

fn reduction_coordinate_template(
    input_rank: usize,
    _output_rank: usize,
    axes: &[usize],
    keepdims: bool,
) -> Vec<String> {
    let reduced = axes.iter().copied().collect::<BTreeSet<_>>();
    let mut nonreduced_output_axis = 0usize;
    (0..input_rank)
        .map(|axis| {
            if reduced.contains(&axis) {
                format!("mlc_reduce_{axis}")
            } else {
                let output_axis = if keepdims {
                    axis
                } else {
                    nonreduced_output_axis
                };
                nonreduced_output_axis += 1;
                format!("mlc_coord_{output_axis}")
            }
        })
        .collect()
}

fn reduction_identity(dtype: DType, op: ReduceOp) -> &'static str {
    match (dtype, op) {
        (DType::F32, ReduceOp::Sum | ReduceOp::Mean) => "0.0f",
        (DType::F32, ReduceOp::Max) => "-INFINITY",
        (DType::F32, ReduceOp::Min) => "INFINITY",
        (DType::I32, ReduceOp::Max) => "INT_MIN",
        (DType::I32, ReduceOp::Min) => "INT_MAX",
        (DType::I32, ReduceOp::Sum | ReduceOp::Mean) | (DType::Bool, _) => {
            unreachable!("unsupported reduction combinations are rejected before emission")
        }
    }
}
