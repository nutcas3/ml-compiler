use std::fmt;

/// A tensor dimension, either statically known or symbolic.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Dim {
    /// A dimension whose extent is known at compile time.
    Const(usize),
    /// A dimension named by a symbolic variable.
    Symbol(String),
}

impl Dim {
    /// Creates a symbolic dimension with the supplied name.
    #[must_use]
    pub fn symbol(name: impl Into<String>) -> Self {
        Self::Symbol(name.into())
    }

    /// Returns the static extent, or `None` for a symbolic dimension.
    #[must_use]
    pub fn as_const(&self) -> Option<usize> {
        match self {
            Dim::Const(value) => Some(*value),
            Dim::Symbol(_) => None,
        }
    }

    /// Returns whether this dimension is statically known to be one.
    #[must_use]
    pub fn is_one(&self) -> bool {
        matches!(self, Dim::Const(1))
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dim::Const(value) => write!(f, "{value}"),
            Dim::Symbol(name) => write!(f, "{name}"),
        }
    }
}

impl From<usize> for Dim {
    fn from(value: usize) -> Self {
        Dim::Const(value)
    }
}

impl From<String> for Dim {
    fn from(name: String) -> Self {
        Dim::Symbol(name)
    }
}

impl From<&str> for Dim {
    fn from(name: &str) -> Self {
        Dim::Symbol(name.to_string())
    }
}

/// Converts common Rust shape representations into compiler dimensions.
pub trait IntoShape {
    /// Converts this value into a vector of tensor dimensions.
    fn into_shape(self) -> Vec<Dim>;
}

impl<const N: usize> IntoShape for [usize; N] {
    fn into_shape(self) -> Vec<Dim> {
        self.into_iter().map(Dim::Const).collect()
    }
}

impl<const N: usize> IntoShape for [Dim; N] {
    fn into_shape(self) -> Vec<Dim> {
        self.into_iter().collect()
    }
}

impl<const N: usize> IntoShape for &[usize; N] {
    fn into_shape(self) -> Vec<Dim> {
        self.iter().copied().map(Dim::Const).collect()
    }
}

impl<const N: usize> IntoShape for &[Dim; N] {
    fn into_shape(self) -> Vec<Dim> {
        self.to_vec()
    }
}

impl IntoShape for &[usize] {
    fn into_shape(self) -> Vec<Dim> {
        self.iter().copied().map(Dim::Const).collect()
    }
}

impl IntoShape for &[Dim] {
    fn into_shape(self) -> Vec<Dim> {
        self.to_vec()
    }
}

impl IntoShape for Vec<usize> {
    fn into_shape(self) -> Vec<Dim> {
        self.into_iter().map(Dim::Const).collect()
    }
}

impl IntoShape for Vec<Dim> {
    fn into_shape(self) -> Vec<Dim> {
        self
    }
}
