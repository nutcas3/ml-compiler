use crate::backend::cuda::CudaKernel;
use crate::ir::{BinaryOp, CompilerIr, DType, Dim, Node, NodeId, UnaryOp};
use std::fmt::Write as _;

pub(super) fn parameter_list(ir: &CompilerIr, kernel: &CudaKernel) -> String {
    let output_ty = node_at(ir, kernel.output()).ty.dtype;
    let mut params = vec![format!(
        "{}* __restrict__ mlc_tensor_{}",
        ctype(output_ty),
        kernel.output().index()
    )];
    for input in kernel.inputs() {
        let dtype = node_at(ir, *input).ty.dtype;
        params.push(format!(
            "const {}* __restrict__ mlc_tensor_{}",
            ctype(dtype),
            input.index()
        ));
    }
    params.join(", ")
}

pub(super) fn broadcast_index_expr(
    input_shape: &[usize],
    output_shape: &[usize],
) -> Result<String, String> {
    if input_shape == output_shape {
        return Ok("mlc_linear".to_string());
    }
    let coordinates = (0..output_shape.len())
        .map(|axis| format!("mlc_coord_{axis}"))
        .collect::<Vec<_>>();
    let coordinate_refs = coordinates.iter().map(String::as_str).collect::<Vec<_>>();
    broadcast_coordinate_index_expr(input_shape, output_shape, &coordinate_refs)
}

pub(super) fn broadcast_coordinate_index_expr(
    input_shape: &[usize],
    output_shape: &[usize],
    coordinates: &[&str],
) -> Result<String, String> {
    if coordinates.len() != output_shape.len() {
        return Err("coordinate names must match the output rank".to_string());
    }
    if input_shape.is_empty() {
        return Ok("0".to_string());
    }
    if input_shape.len() > output_shape.len() {
        return Err(format!(
            "cannot project operand shape {input_shape:?} from smaller output shape {output_shape:?}"
        ));
    }

    let offset = output_shape.len() - input_shape.len();
    let strides = row_major_strides(input_shape);
    let mut terms = Vec::new();
    for (axis, (extent, stride)) in input_shape.iter().zip(strides).enumerate() {
        if *extent == 1 {
            continue;
        }
        let output_axis = offset + axis;
        terms.push(format!(
            "({} * {})",
            coordinates[output_axis],
            usize_literal(stride)
        ));
    }
    if terms.is_empty() {
        Ok("0".to_string())
    } else {
        Ok(terms.join(" + "))
    }
}

pub(super) fn unary_expression(op: UnaryOp, input: &str) -> String {
    match op {
        UnaryOp::Neg => format!("-({input})"),
        UnaryOp::Exp => format!("expf({input})"),
        UnaryOp::Log => format!("logf({input})"),
        UnaryOp::Sqrt => format!("sqrtf({input})"),
        UnaryOp::Tanh => format!("tanhf({input})"),
        UnaryOp::Sigmoid => {
            format!("__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-({input}))))")
        }
        UnaryOp::Relu => format!("mlc_relu_f32({input})"),
    }
}

pub(super) fn binary_expression(op: BinaryOp, lhs: &str, rhs: &str) -> String {
    let function = match op {
        BinaryOp::Add => "__fadd_rn",
        BinaryOp::Sub => "__fsub_rn",
        BinaryOp::Mul => "__fmul_rn",
        BinaryOp::Div => "__fdiv_rn",
    };
    format!("{function}({lhs}, {rhs})")
}

pub(super) fn transpose_index_expr(input_shape: &[usize], permutation: &[usize]) -> String {
    if input_shape.is_empty() {
        return "0".to_string();
    }
    let strides = row_major_strides(input_shape);
    let mut inverse = vec![0usize; permutation.len()];
    for (output_axis, input_axis) in permutation.iter().enumerate() {
        inverse[*input_axis] = output_axis;
    }
    let terms = inverse
        .iter()
        .zip(strides)
        .filter(|(_, stride)| *stride != 0)
        .map(|(output_axis, stride)| {
            format!("(mlc_coord_{output_axis} * {})", usize_literal(stride))
        })
        .collect::<Vec<_>>();
    if terms.is_empty() {
        "0".to_string()
    } else {
        terms.join(" + ")
    }
}

pub(super) fn emit_flat_thread_prologue(source: &mut String, output_shape: &[usize]) {
    let total = output_shape.iter().product::<usize>();
    source.push_str(
        "    const size_t mlc_linear = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
",
    );
    let _ = writeln!(source, "    if (mlc_linear < {}) {{", usize_literal(total));
    if !output_shape.is_empty() {
        source.push_str("        size_t mlc_remainder = mlc_linear;\n");
        let strides = row_major_strides(output_shape);
        for (axis, stride) in strides.iter().enumerate() {
            let _ = writeln!(
                source,
                "        const size_t mlc_coord_{axis} = mlc_remainder / {};",
                usize_literal(*stride)
            );
            if axis + 1 < output_shape.len() {
                let _ = writeln!(
                    source,
                    "        mlc_remainder %= {};",
                    usize_literal(*stride)
                );
            }
        }
    }
}

pub(super) fn linear_index_expr(coords: &[String], shape: &[usize]) -> String {
    if coords.is_empty() {
        return "0".to_string();
    }
    let strides = row_major_strides(shape);
    let terms = coords
        .iter()
        .zip(strides)
        .filter(|(_, stride)| *stride != 0)
        .map(|(coord, stride)| format!("({coord} * {})", usize_literal(stride)))
        .collect::<Vec<_>>();
    if terms.is_empty() {
        "0".to_string()
    } else {
        terms.join(" + ")
    }
}

pub(super) fn usize_literal(value: usize) -> String {
    let largest_signed_literal = usize::try_from(i64::MAX).unwrap_or(usize::MAX);
    if value <= largest_signed_literal {
        value.to_string()
    } else {
        format!("{value}ULL")
    }
}

pub(super) fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut result = vec![1usize; shape.len()];
    for index in (0..shape.len().saturating_sub(1)).rev() {
        result[index] = result[index + 1] * shape[index + 1];
    }
    result
}

pub(super) fn static_shape(shape: &[Dim]) -> Option<Vec<usize>> {
    shape.iter().map(Dim::as_const).collect()
}

pub(super) fn ctype(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "float",
        DType::I32 => "int",
        DType::Bool => "bool",
    }
}

pub(super) fn cast_expression(from: DType, to: DType, input: &str) -> String {
    match (from, to) {
        (DType::F32, DType::I32) => format!("mlc_f32_to_i32_saturating({input})"),
        (DType::F32, DType::Bool) => format!("(({input}) != 0.0f)"),
        (DType::I32, DType::Bool) => format!("(({input}) != 0)"),
        (_, DType::F32) => format!("static_cast<float>({input})"),
        (_, DType::I32) => format!("static_cast<int>({input})"),
        (_, DType::Bool) => format!("static_cast<bool>({input})"),
    }
}

pub(super) fn format_nodes(nodes: &[NodeId]) -> String {
    nodes
        .iter()
        .map(|node| node.index().to_string())
        .collect::<Vec<_>>()
        .join(",")
}

pub(super) fn node_at(ir: &CompilerIr, id: NodeId) -> &Node {
    ir.node(id).expect("node IDs in compiler IR are valid")
}
