use super::shared::{
    binary_expression, broadcast_coordinate_index_expr, ctype, node_at, static_shape,
    unary_expression, usize_literal,
};
use crate::backend::cuda::CudaKernel;
use crate::ir::{CompilerIr, Diagnostic, Node, NodeId, Op};
use std::fmt::Write as _;

struct MatmulFacts {
    matmul_id: NodeId,
    lhs: NodeId,
    rhs: NodeId,
    inner: usize,
    rhs_columns: usize,
}

pub(super) fn emit_matmul_body(
    ir: &CompilerIr,
    kernel: &CudaKernel,
    source: &mut String,
) -> Result<(), Vec<Diagnostic>> {
    let facts = validate_matmul_kernel(ir, kernel)?;
    let rows = kernel.output_shape()[0];
    let columns = kernel.output_shape()[1];
    let tile_rows = kernel.tile_sizes()[0];
    let tile_columns = kernel.tile_sizes()[1];

    emit_matmul_prologue(source, rows, columns, facts.inner, tile_rows, tile_columns);
    emit_matmul_accumulation(source, &facts);

    if kernel.nodes().len() == 1 {
        let _ = writeln!(
            source,
            "        mlc_tensor_{}[mlc_row * mlc_columns + mlc_column] = mlc_acc;",
            kernel.output().index()
        );
    } else {
        emit_epilogue(ir, kernel, facts.matmul_id, source)?;
    }

    source.push_str(
        "    }
",
    );
    Ok(())
}

fn validate_matmul_kernel(
    ir: &CompilerIr,
    kernel: &CudaKernel,
) -> Result<MatmulFacts, Vec<Diagnostic>> {
    let matmul_id = kernel.nodes().first().copied().ok_or_else(|| {
        vec![Diagnostic::error(
            "invalid_cuda_kernel_ir",
            "matmul kernel has no operations",
            None,
        )]
    })?;
    let matmul_node = node_at(ir, matmul_id);
    let Op::Matmul { lhs, rhs } = &matmul_node.op else {
        return Err(vec![Diagnostic::error(
            "invalid_cuda_kernel_ir",
            "matmul kernel root is not a matmul operation",
            Some(matmul_id),
        )]);
    };
    if kernel.nodes()[1..]
        .iter()
        .any(|node| !matches!(node_at(ir, *node).op, Op::Unary { .. } | Op::Binary { .. }))
    {
        return Err(vec![Diagnostic::error(
            "invalid_cuda_kernel_ir",
            "matmul epilogue operations must be unary or binary pointwise operations",
            Some(kernel.output()),
        )]);
    }

    let lhs_shape = static_shape(&node_at(ir, *lhs).ty.shape).ok_or_else(|| {
        vec![Diagnostic::error(
            "unsupported_cuda_dynamic_shape",
            "CUDA matmul emission requires static operand shapes",
            Some(*lhs),
        )]
    })?;
    let rhs_shape = static_shape(&node_at(ir, *rhs).ty.shape).ok_or_else(|| {
        vec![Diagnostic::error(
            "unsupported_cuda_dynamic_shape",
            "CUDA matmul emission requires static operand shapes",
            Some(*rhs),
        )]
    })?;
    let matmul_shape = static_shape(&matmul_node.ty.shape).ok_or_else(|| {
        vec![Diagnostic::error(
            "unsupported_cuda_dynamic_shape",
            "CUDA matmul emission requires static output shapes",
            Some(matmul_id),
        )]
    })?;
    if matmul_shape != kernel.output_shape() {
        return Err(vec![Diagnostic::error(
            "invalid_cuda_kernel_ir",
            "matmul epilogue operations must preserve the matmul output shape",
            Some(kernel.output()),
        )]);
    }

    Ok(MatmulFacts {
        matmul_id,
        lhs: *lhs,
        rhs: *rhs,
        inner: lhs_shape[1],
        rhs_columns: rhs_shape[1],
    })
}

fn emit_matmul_prologue(
    source: &mut String,
    rows: usize,
    columns: usize,
    inner: usize,
    tile_rows: usize,
    tile_columns: usize,
) {
    let _ = writeln!(
        source,
        "    constexpr size_t mlc_rows = {};",
        usize_literal(rows)
    );
    let _ = writeln!(
        source,
        "    constexpr size_t mlc_columns = {};",
        usize_literal(columns)
    );
    let _ = writeln!(
        source,
        "    constexpr size_t mlc_inner = {};",
        usize_literal(inner)
    );
    let _ = writeln!(
        source,
        "    const size_t mlc_row = static_cast<size_t>(blockIdx.y) * {} + static_cast<size_t>(threadIdx.y);",
        usize_literal(tile_rows)
    );
    let _ = writeln!(
        source,
        "    const size_t mlc_column = static_cast<size_t>(blockIdx.x) * {} + static_cast<size_t>(threadIdx.x);",
        usize_literal(tile_columns)
    );
    source.push_str(
        "    if (mlc_row < mlc_rows && mlc_column < mlc_columns) {
        float mlc_acc = 0.0f;
        for (size_t mlc_k = 0; mlc_k < mlc_inner; ++mlc_k) {
",
    );
}

fn emit_matmul_accumulation(source: &mut String, facts: &MatmulFacts) {
    let _ = writeln!(
        source,
        "            mlc_acc = __fadd_rn(mlc_acc, __fmul_rn(mlc_tensor_{}[mlc_row * mlc_inner + mlc_k], mlc_tensor_{}[mlc_k * {} + mlc_column]));",
        facts.lhs.index(),
        facts.rhs.index(),
        usize_literal(facts.rhs_columns)
    );
    source.push_str(
        "        }
",
    );
}

fn emit_epilogue(
    ir: &CompilerIr,
    kernel: &CudaKernel,
    matmul_id: NodeId,
    source: &mut String,
) -> Result<(), Vec<Diagnostic>> {
    let matmul_node = node_at(ir, matmul_id);
    let _ = writeln!(
        source,
        "        const {} mlc_value_{} = mlc_acc;",
        ctype(matmul_node.ty.dtype),
        matmul_id.index()
    );
    let mut diagnostics = Vec::new();
    for node_id in &kernel.nodes()[1..] {
        let node = node_at(ir, *node_id);
        match epilogue_expression(ir, kernel, node) {
            Ok(expression) => {
                let _ = writeln!(
                    source,
                    "        const {} mlc_value_{} = {};",
                    ctype(node.ty.dtype),
                    node.id.index(),
                    expression
                );
            }
            Err(mut errors) => diagnostics.append(&mut errors),
        }
    }
    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }
    let _ = writeln!(
        source,
        "        mlc_tensor_{}[mlc_row * mlc_columns + mlc_column] = mlc_value_{};",
        kernel.output().index(),
        kernel.output().index()
    );
    Ok(())
}

fn epilogue_expression(
    ir: &CompilerIr,
    kernel: &CudaKernel,
    node: &Node,
) -> Result<String, Vec<Diagnostic>> {
    let operand = |operand: NodeId| epilogue_operand(ir, kernel, node, operand);

    match &node.op {
        Op::Unary { op, input } => {
            let input = operand(*input)?;
            Ok(unary_expression(*op, &input))
        }
        Op::Binary { op, lhs, rhs } => {
            let lhs = operand(*lhs)?;
            let rhs = operand(*rhs)?;
            Ok(binary_expression(*op, &lhs, &rhs))
        }
        _ => Err(vec![Diagnostic::error(
            "invalid_cuda_kernel_ir",
            "matmul epilogue operations must be unary or binary pointwise operations",
            Some(node.id),
        )]),
    }
}

fn epilogue_operand(
    ir: &CompilerIr,
    kernel: &CudaKernel,
    parent: &Node,
    operand: NodeId,
) -> Result<String, Vec<Diagnostic>> {
    if kernel.nodes().contains(&operand) {
        return Ok(format!("mlc_value_{}", operand.index()));
    }

    let operand_node = node_at(ir, operand);
    let input_shape = static_shape(&operand_node.ty.shape).ok_or_else(|| {
        vec![Diagnostic::error(
            "unsupported_cuda_dynamic_shape",
            "CUDA matmul epilogue emission requires static operand shapes",
            Some(operand),
        )]
    })?;
    let index = broadcast_coordinate_index_expr(
        &input_shape,
        kernel.output_shape(),
        &["mlc_row", "mlc_column"],
    )
    .map_err(|message| {
        vec![Diagnostic::error(
            "unsupported_cuda_lowering",
            message,
            Some(parent.id),
        )]
    })?;
    Ok(format!("mlc_tensor_{}[{index}]", operand.index()))
}
