/// Target and compilation configuration for CUDA C++ generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaConfig {
    architecture: String,
    optimization_level: String,
    max_block_threads: usize,
    max_shared_memory_bytes: usize,
    fast_math: bool,
}

impl CudaConfig {
    /// Creates a conservative CUDA generation configuration.
    ///
    /// The default target is `sm_80`, optimization is `-O3`, fast math is
    /// disabled, blocks are limited to 256 threads, and shared memory is
    /// limited to 48 KiB.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the target CUDA architecture, such as `sm_80`.
    #[must_use]
    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    /// Returns the recorded external compiler optimization flag.
    ///
    /// Valid values are exactly `-O0`, `-O1`, `-O2`, and `-O3`.
    #[must_use]
    pub fn optimization_level(&self) -> &str {
        &self.optimization_level
    }

    /// Returns the maximum threads allowed in one generated block.
    #[must_use]
    pub fn max_block_threads(&self) -> usize {
        self.max_block_threads
    }

    /// Returns the maximum shared memory allowed per generated block.
    #[must_use]
    pub fn max_shared_memory_bytes(&self) -> usize {
        self.max_shared_memory_bytes
    }

    /// Returns whether precision-changing fast-math compilation is enabled.
    #[must_use]
    pub fn fast_math(&self) -> bool {
        self.fast_math
    }

    /// Returns a configuration targeting the supplied CUDA architecture.
    #[must_use]
    pub fn with_architecture(mut self, architecture: impl Into<String>) -> Self {
        self.architecture = architecture.into();
        self
    }

    /// Returns a configuration using the supplied optimization flag.
    ///
    /// CUDA lowering rejects values other than `-O0`, `-O1`, `-O2`, and `-O3`
    /// so numerically significant compiler flags cannot be hidden in this setting.
    #[must_use]
    pub fn with_optimization_level(mut self, optimization_level: impl Into<String>) -> Self {
        self.optimization_level = optimization_level.into();
        self
    }

    /// Returns a configuration with a different block-thread resource limit.
    #[must_use]
    pub fn with_max_block_threads(mut self, max_block_threads: usize) -> Self {
        self.max_block_threads = max_block_threads;
        self
    }

    /// Returns a configuration with a different shared-memory resource limit.
    #[must_use]
    pub fn with_max_shared_memory_bytes(mut self, max_shared_memory_bytes: usize) -> Self {
        self.max_shared_memory_bytes = max_shared_memory_bytes;
        self
    }

    /// Returns a configuration with fast-math compilation enabled or disabled.
    ///
    /// Fast math can change floating-point results. It is disabled by default
    /// and is always recorded in generated artifact metadata when enabled.
    #[must_use]
    pub fn with_fast_math(mut self, enabled: bool) -> Self {
        self.fast_math = enabled;
        self
    }
}

impl Default for CudaConfig {
    fn default() -> Self {
        Self {
            architecture: "sm_80".to_string(),
            optimization_level: "-O3".to_string(),
            max_block_threads: 256,
            max_shared_memory_bytes: 48 * 1024,
            fast_math: false,
        }
    }
}
