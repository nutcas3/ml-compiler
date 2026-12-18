use super::shared::{node_at, static_shape};
use crate::backend::cuda::CudaKernel;
use crate::ir::{CompilerIr, Diagnostic, Op};
use std::fmt::Write as _;

pub(super) fn emit_matmul_body(
    ir: &CompilerIr,
    kernel: &CudaKernel,
    source: &mut String,
) -> Result<(), Vec<Diagnostic>> {
    let output_node = node_at(ir, kernel.output());
    let Op::Matmul { lhs, rhs } = &output_node.op else {
        return Err(vec![Diagnostic::error(
            "invalid_cuda_kernel_ir",
            "matmul kernel output is not a matmul operation",
            Some(kernel.output()),
        )]);
    };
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
    let rows = kernel.output_shape()[0];
    let columns = kernel.output_shape()[1];
    let inner = lhs_shape[1];
    let tile_rows = kernel.tile_sizes()[0];
    let tile_columns = kernel.tile_sizes()[1];

    let _ = writeln!(source, "    constexpr size_t mlc_rows = {rows};");
    let _ = writeln!(source, "    constexpr size_t mlc_columns = {columns};");
    let _ = writeln!(source, "    constexpr size_t mlc_inner = {inner};");
    let _ = writeln!(
        source,
        "    const size_t mlc_row = blockIdx.y * {tile_rows} + threadIdx.y;"
    );
    let _ = writeln!(
        source,
        "    const size_t mlc_column = blockIdx.x * {tile_columns} + threadIdx.x;"
    );
    source.push_str(
        "    if (mlc_row < mlc_rows && mlc_column < mlc_columns) {
",
    );
    source.push_str(
        "        float mlc_acc = 0.0f;
",
    );
    source.push_str(
        "        for (size_t mlc_k = 0; mlc_k < mlc_inner; ++mlc_k) {
",
    );
    let _ = writeln!(
        source,
        "            mlc_acc = __fadd_rn(mlc_acc, __fmul_rn(mlc_tensor_{}[mlc_row * mlc_inner + mlc_k], mlc_tensor_{}[mlc_k * {} + mlc_column]));",
        lhs.index(),
        rhs.index(),
        rhs_shape[1]
    );
    source.push_str(
        "        }
",
    );
    let _ = writeln!(
        source,
        "        mlc_tensor_{}[mlc_row * mlc_columns + mlc_column] = mlc_acc;",
        kernel.output().index()
    );
    source.push_str(
        "    }
",
    );
    Ok(())
}
