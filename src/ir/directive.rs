use std::fmt;

/// A memory space requested for a tensor or temporary value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemorySpace {
    /// Device global memory.
    Global,
    /// CUDA-style per-block shared memory.
    Shared,
    /// Thread-local registers.
    Register,
    /// Read-only constant memory.
    Constant,
    /// Thread-local local memory.
    Local,
}

impl fmt::Display for MemorySpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            MemorySpace::Global => "global",
            MemorySpace::Shared => "shared",
            MemorySpace::Register => "register",
            MemorySpace::Constant => "constant",
            MemorySpace::Local => "local",
        };
        f.write_str(name)
    }
}

/// A user-authored optimization or scheduling constraint attached to an IR node.
///
/// Directives are constraints rather than profitability hints. The compiler
/// must honor them or produce a diagnostic explaining why they cannot be met.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Directive {
    /// Do not fuse across this operation boundary.
    NoFuse,
    /// Require operations with the same group name to fuse when legal.
    FuseGroup(String),
    /// Request exact tile sizes for supported loop dimensions.
    Tile(Vec<usize>),
    /// Request placement in a specific memory space.
    MemorySpace(MemorySpace),
    /// Require deterministic scheduling and transformation behavior.
    Deterministic,
}

impl Directive {
    /// Returns a stable lowercase directive-kind name.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Directive::NoFuse => "no_fuse",
            Directive::FuseGroup(_) => "fuse_group",
            Directive::Tile(_) => "tile",
            Directive::MemorySpace(_) => "memory_space",
            Directive::Deterministic => "deterministic",
        }
    }
}

impl fmt::Display for Directive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Directive::NoFuse => f.write_str("no_fuse"),
            Directive::FuseGroup(name) => write!(f, "fuse_group({name})"),
            Directive::Tile(sizes) => write!(f, "tile({sizes:?})"),
            Directive::MemorySpace(space) => write!(f, "memory_space({space})"),
            Directive::Deterministic => f.write_str("deterministic"),
        }
    }
}
