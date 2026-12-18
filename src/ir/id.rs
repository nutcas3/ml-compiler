use std::fmt;

/// A stable numeric identifier for a node in the tensor IR arena.
///
/// Node identifiers remain attached to the same operation across rewrites within
/// one compilation. After dead-code removal they are not necessarily contiguous
/// vector positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(usize);

impl NodeId {
    /// Creates a node identifier from its numeric value.
    pub(crate) const fn new(index: usize) -> Self {
        Self(index)
    }

    /// Returns the underlying numeric identifier.
    ///
    /// Despite the historical method name, this is not guaranteed to be a
    /// position in the post-pass node vector.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}
