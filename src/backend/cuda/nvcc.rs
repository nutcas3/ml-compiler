use crate::backend::cuda::{CudaArtifact, CudaError};
use crate::ir::Diagnostic;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The binary format requested from external `nvcc` compilation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NvccOutputKind {
    /// A loadable CUDA cubin binary.
    #[default]
    Cubin,
    /// Portable PTX assembly.
    Ptx,
}

impl NvccOutputKind {
    fn flag(self) -> &'static str {
        match self {
            Self::Cubin => "-cubin",
            Self::Ptx => "-ptx",
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Cubin => "cubin",
            Self::Ptx => "ptx",
        }
    }
}

/// Configuration for invoking `nvcc` as an external process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvccOptions {
    nvcc_path: PathBuf,
    output_kind: NvccOutputKind,
}

impl NvccOptions {
    /// Creates options invoking `nvcc` from `PATH` and producing a cubin.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the executable path used for external compilation.
    #[must_use]
    pub fn nvcc_path(&self) -> &Path {
        &self.nvcc_path
    }

    /// Returns the requested output binary kind.
    #[must_use]
    pub fn output_kind(&self) -> NvccOutputKind {
        self.output_kind
    }

    /// Returns options using a specific `nvcc` executable path.
    #[must_use]
    pub fn with_nvcc_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.nvcc_path = path.into();
        self
    }

    /// Returns options producing the requested output binary kind.
    #[must_use]
    pub fn with_output_kind(mut self, output_kind: NvccOutputKind) -> Self {
        self.output_kind = output_kind;
        self
    }
}

impl Default for NvccOptions {
    fn default() -> Self {
        Self {
            nvcc_path: PathBuf::from("nvcc"),
            output_kind: NvccOutputKind::Cubin,
        }
    }
}

/// The result of a successful external `nvcc` compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvccCompilation {
    source_path: PathBuf,
    output_path: PathBuf,
    output_kind: NvccOutputKind,
    command: Vec<String>,
    stdout: String,
    stderr: String,
}

impl NvccCompilation {
    /// Returns the generated CUDA source file path.
    #[must_use]
    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    /// Returns the compiled cubin or PTX file path.
    #[must_use]
    pub fn output_path(&self) -> &Path {
        &self.output_path
    }

    /// Returns the output binary kind produced by `nvcc`.
    #[must_use]
    pub fn output_kind(&self) -> NvccOutputKind {
        self.output_kind
    }

    /// Returns the exact command arguments as display strings, including the executable.
    #[must_use]
    pub fn command(&self) -> &[String] {
        &self.command
    }

    /// Returns process standard output decoded lossily as UTF-8.
    #[must_use]
    pub fn stdout(&self) -> &str {
        &self.stdout
    }

    /// Returns process standard error decoded lossily as UTF-8.
    #[must_use]
    pub fn stderr(&self) -> &str {
        &self.stderr
    }
}

/// Writes generated CUDA source and invokes `nvcc` without using a shell.
///
/// `output_dir` is the artifact root. Source and binary files are written
/// beneath its `cuda/` subdirectory, matching the paths recorded in the
/// artifact manifest. Source generation itself remains pure and does not
/// invoke external tools. This function is an explicit opt-in operation.
/// Arguments are passed directly to the operating system, so paths and flags
/// are not shell-expanded or shell-interpreted.
///
/// # Errors
///
/// Returns [`CudaError`] if the output directory or source cannot be written,
/// `nvcc` cannot be started, or `nvcc` exits unsuccessfully. A stale file at
/// the requested binary path is removed before invocation so failed compilation
/// cannot leave it looking like a fresh artifact.
pub fn compile_cuda_with_nvcc(
    artifact: &CudaArtifact,
    options: &NvccOptions,
    output_dir: impl AsRef<Path>,
) -> Result<NvccCompilation, CudaError> {
    let output_dir = output_dir.as_ref().join("cuda");
    fs::create_dir_all(&output_dir).map_err(|error| {
        io_diagnostic(
            "nvcc_output_unavailable",
            "create the CUDA output directory",
            &output_dir,
            &error,
        )
    })?;

    let source_path = output_dir.join("kernels.cu");
    let output_path = output_dir.join(format!("kernels.{}", options.output_kind().extension()));
    fs::write(&source_path, artifact.source()).map_err(|error| {
        io_diagnostic(
            "nvcc_output_unavailable",
            "write generated CUDA source",
            &source_path,
            &error,
        )
    })?;
    match fs::remove_file(&output_path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(io_diagnostic(
                "nvcc_output_unavailable",
                "remove a stale compiled artifact",
                &output_path,
                &error,
            ));
        }
    }

    let arguments = nvcc_arguments(artifact, options, &source_path, &output_path);
    let command_display = std::iter::once(options.nvcc_path().to_string_lossy().into_owned())
        .chain(
            arguments
                .iter()
                .map(|argument| argument.to_string_lossy().into_owned()),
        )
        .collect::<Vec<_>>();
    let output = Command::new(options.nvcc_path())
        .args(&arguments)
        .output()
        .map_err(|error| {
            io_diagnostic(
                "nvcc_unavailable",
                "start nvcc",
                options.nvcc_path(),
                &error,
            )
        })?;

    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if output.status.success() && !output_path.is_file() {
        return Err(CudaError::new(vec![Diagnostic::error(
            "nvcc_output_unavailable",
            format!(
                "nvcc exited successfully but did not create expected output '{}'",
                output_path.display()
            ),
            None,
        )]));
    }
    if !output.status.success() {
        let detail = stderr.trim();
        let detail = if detail.is_empty() {
            "no stderr output".to_string()
        } else {
            detail.chars().take(512).collect::<String>()
        };
        return Err(CudaError::new(vec![Diagnostic::error(
            "nvcc_compile_failed",
            format!("nvcc exited with status {}: {detail}", output.status),
            None,
        )]));
    }

    Ok(NvccCompilation {
        source_path,
        output_path,
        output_kind: options.output_kind(),
        command: command_display,
        stdout,
        stderr,
    })
}

fn nvcc_arguments(
    artifact: &CudaArtifact,
    options: &NvccOptions,
    source_path: &Path,
    output_path: &Path,
) -> Vec<OsString> {
    let config = artifact.config();
    let mut arguments = vec![
        OsString::from(format!("-arch={}", config.architecture())),
        OsString::from(config.optimization_level()),
    ];
    if config.fast_math() {
        arguments.push(OsString::from("--use_fast_math"));
    }
    arguments.push(OsString::from(options.output_kind().flag()));
    arguments.push(source_path.as_os_str().to_os_string());
    arguments.push(OsString::from("-o"));
    arguments.push(output_path.as_os_str().to_os_string());
    arguments
}

fn io_diagnostic(
    code: &'static str,
    action: &str,
    path: &Path,
    error: &std::io::Error,
) -> CudaError {
    CudaError::new(vec![Diagnostic::error(
        code,
        format!("failed to {action} '{}': {error}", path.display()),
        None,
    )])
}
