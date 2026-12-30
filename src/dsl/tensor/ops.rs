use super::Tensor;
use crate::dsl::{DtypeOf, provenance::provenance};
use crate::ir::{
    BinaryOp, DType, IntoShape, Op, Provenance, ReduceOp, TensorType, UnaryOp, broadcast_shapes,
    reduce_shape,
};

impl<T: DtypeOf> Tensor<T> {
    /// Adds two tensors with broadcasting.
    ///
    /// # Panics
    ///
    /// Panics if `rhs` belongs to a different graph.
    #[track_caller]
    pub fn add(&self, rhs: &Tensor<T>) -> Tensor<T> {
        self.binary(BinaryOp::Add, rhs, provenance())
    }

    /// Subtracts one tensor from another with broadcasting.
    ///
    /// # Panics
    ///
    /// Panics if `rhs` belongs to a different graph.
    #[track_caller]
    pub fn subtract(&self, rhs: &Tensor<T>) -> Tensor<T> {
        self.binary(BinaryOp::Sub, rhs, provenance())
    }

    /// Multiplies two tensors elementwise with broadcasting.
    ///
    /// # Panics
    ///
    /// Panics if `rhs` belongs to a different graph.
    #[track_caller]
    pub fn multiply(&self, rhs: &Tensor<T>) -> Tensor<T> {
        self.binary(BinaryOp::Mul, rhs, provenance())
    }

    /// Divides one tensor by another elementwise with broadcasting.
    ///
    /// # Panics
    ///
    /// Panics if `rhs` belongs to a different graph.
    #[track_caller]
    pub fn divide(&self, rhs: &Tensor<T>) -> Tensor<T> {
        self.binary(BinaryOp::Div, rhs, provenance())
    }

    /// Computes a sum reduction over the supplied axes.
    #[track_caller]
    pub fn sum_axes(&self, axes: &[usize]) -> Tensor<T> {
        self.reduce(ReduceOp::Sum, axes, false, provenance())
    }

    /// Computes a mean reduction over the supplied axes.
    #[track_caller]
    pub fn mean_axes(&self, axes: &[usize]) -> Tensor<T> {
        self.reduce(ReduceOp::Mean, axes, false, provenance())
    }

    /// Computes a maximum reduction over the supplied axes.
    ///
    /// For `f32` inputs, NaN elements are ignored, matching `f32::max` in the
    /// reference interpreter and `fmaxf` in generated CUDA.
    #[track_caller]
    pub fn max_axes(&self, axes: &[usize]) -> Tensor<T> {
        self.reduce(ReduceOp::Max, axes, false, provenance())
    }

    /// Computes a minimum reduction over the supplied axes.
    ///
    /// For `f32` inputs, NaN elements are ignored, matching `f32::min` in the
    /// reference interpreter and `fminf` in generated CUDA.
    #[track_caller]
    pub fn min_axes(&self, axes: &[usize]) -> Tensor<T> {
        self.reduce(ReduceOp::Min, axes, false, provenance())
    }

    /// Computes the mean over all tensor axes.
    #[track_caller]
    pub fn mean_all(&self) -> Tensor<T> {
        let rank = self.ty().rank();
        let axes = (0..rank).collect::<Vec<_>>();
        self.reduce(ReduceOp::Mean, &axes, false, provenance())
    }

    /// Broadcasts this tensor to a compatible target shape.
    #[track_caller]
    pub fn broadcast_to<S: IntoShape>(&self, shape: S) -> Tensor<T> {
        let target_shape = shape.into_shape();
        let id = self.graph.add_node(
            Op::BroadcastTo {
                input: self.id,
                target_shape: target_shape.clone(),
            },
            TensorType {
                dtype: T::DTYPE,
                shape: target_shape,
            },
            provenance(),
        );
        Tensor::new(self.graph.clone(), id)
    }

    /// Reshapes this tensor without changing element order.
    #[track_caller]
    pub fn reshape<S: IntoShape>(&self, shape: S) -> Tensor<T> {
        let target_shape = shape.into_shape();
        let id = self.graph.add_node(
            Op::Reshape {
                input: self.id,
                target_shape: target_shape.clone(),
            },
            TensorType {
                dtype: T::DTYPE,
                shape: target_shape,
            },
            provenance(),
        );
        Tensor::new(self.graph.clone(), id)
    }

    /// Permutes tensor axes according to the supplied permutation.
    #[track_caller]
    pub fn transpose(&self, permutation: &[usize]) -> Tensor<T> {
        let input_ty = self.ty();
        let mut output_shape = input_ty.shape.clone();
        if permutation.len() == input_ty.rank()
            && permutation.iter().all(|axis| *axis < input_ty.rank())
        {
            output_shape = permutation
                .iter()
                .map(|axis| input_ty.shape[*axis].clone())
                .collect();
        }
        let id = self.graph.add_node(
            Op::Transpose {
                input: self.id,
                permutation: permutation.to_vec(),
            },
            TensorType {
                dtype: T::DTYPE,
                shape: output_shape,
            },
            provenance(),
        );
        Tensor::new(self.graph.clone(), id)
    }

    /// Casts tensor elements to another supported scalar dtype.
    ///
    /// Numeric conversions use Rust's `as` conversion semantics. In
    /// particular, floating-to-integer conversion truncates toward zero with
    /// saturation, and integer-to-floating conversion may round large values.
    #[track_caller]
    pub fn cast<U: DtypeOf>(&self) -> Tensor<U> {
        let input_ty = self.ty();
        let id = self.graph.add_node(
            Op::Cast {
                input: self.id,
                dtype: U::DTYPE,
            },
            TensorType {
                dtype: U::DTYPE,
                shape: input_ty.shape,
            },
            provenance(),
        );
        Tensor::new(self.graph.clone(), id)
    }

    fn binary(&self, op: BinaryOp, rhs: &Tensor<T>, prov: Provenance) -> Tensor<T> {
        self.assert_same_graph_as(rhs);
        let lhs_ty = self.ty();
        let rhs_ty = rhs.ty();
        let shape =
            broadcast_shapes(&lhs_ty.shape, &rhs_ty.shape).unwrap_or_else(|_| lhs_ty.shape.clone());
        let id = self.graph.add_node(
            Op::Binary {
                op,
                lhs: self.id,
                rhs: rhs.id,
            },
            TensorType {
                dtype: T::DTYPE,
                shape,
            },
            prov,
        );
        Tensor::new(self.graph.clone(), id)
    }

    fn reduce(&self, op: ReduceOp, axes: &[usize], keepdims: bool, prov: Provenance) -> Tensor<T> {
        let input_ty = self.ty();
        let shape = reduce_shape(&input_ty.shape, axes, keepdims)
            .unwrap_or_else(|_| input_ty.shape.clone());
        let id = self.graph.add_node(
            Op::Reduce {
                op,
                input: self.id,
                axes: axes.to_vec(),
                keepdims,
            },
            TensorType {
                dtype: T::DTYPE,
                shape,
            },
            prov,
        );
        Tensor::new(self.graph.clone(), id)
    }
}

impl Tensor<f32> {
    /// Negates tensor elements.
    #[track_caller]
    pub fn neg(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Neg, provenance())
    }

    /// Computes the exponential of each element.
    #[track_caller]
    pub fn exp(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Exp, provenance())
    }

    /// Computes the natural logarithm of each element.
    #[track_caller]
    pub fn log(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Log, provenance())
    }

    /// Computes the square root of each element.
    #[track_caller]
    pub fn sqrt(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Sqrt, provenance())
    }

    /// Computes the hyperbolic tangent of each element.
    #[track_caller]
    pub fn tanh(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Tanh, provenance())
    }

    /// Computes the logistic sigmoid of each element.
    #[track_caller]
    pub fn sigmoid(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Sigmoid, provenance())
    }

    /// Applies the rectified linear unit elementwise.
    #[track_caller]
    pub fn relu(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Relu, provenance())
    }

    /// Multiplies two rank-2 matrices.
    ///
    /// # Panics
    ///
    /// Panics if `rhs` belongs to a different graph.
    #[track_caller]
    pub fn matmul(&self, rhs: &Tensor<f32>) -> Tensor<f32> {
        self.assert_same_graph_as(rhs);
        let lhs_ty = self.ty();
        let rhs_ty = rhs.ty();
        let output_shape = if lhs_ty.rank() == 2 && rhs_ty.rank() == 2 {
            vec![lhs_ty.shape[0].clone(), rhs_ty.shape[1].clone()]
        } else {
            lhs_ty.shape.clone()
        };
        let id = self.graph.add_node(
            Op::Matmul {
                lhs: self.id,
                rhs: rhs.id,
            },
            TensorType {
                dtype: DType::F32,
                shape: output_shape,
            },
            provenance(),
        );
        Tensor::new(self.graph.clone(), id)
    }

    fn unary(&self, op: UnaryOp, prov: Provenance) -> Tensor<f32> {
        let input_ty = self.ty();
        let id = self
            .graph
            .add_node(Op::Unary { op, input: self.id }, input_ty, prov);
        Tensor::new(self.graph.clone(), id)
    }
}
