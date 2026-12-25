#![cfg(unix)]

use ml_compiler::{
    CompileConfig, CudaConfig, Graph, NvccOptions, NvccOutputKind, compile, compile_cuda_with_nvcc,
    generate_cuda,
};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_TEMPORARY_ID: AtomicU64 = AtomicU64::new(0);

struct TemporaryDirectory {
    path: PathBuf,
}

impl TemporaryDirectory {
    fn new() -> Self {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let sequence = NEXT_TEMPORARY_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "ml-compiler-nvcc-test-{}-{unique}-{sequence}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_fake_nvcc(directory: &Path, body: &str) -> PathBuf {
    let path = directory.join("fake-nvcc");
    fs::write(&path, body).unwrap();
    let mut permissions = fs::metadata(&path).unwrap().permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&path, permissions).unwrap();
    path
}

fn artifact() -> ml_compiler::CudaArtifact {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().exp();
    graph.output("y", &y);
    let compilation = compile(&graph, &CompileConfig::new()).unwrap();
    generate_cuda(&compilation, &CudaConfig::new()).unwrap()
}

#[test]
fn nvcc_compilation_writes_source_and_invokes_tool_without_shell() {
    let temporary = TemporaryDirectory::new();
    let fake_nvcc = write_fake_nvcc(
        temporary.path(),
        r#"#!/bin/sh
output=""
consume_output=0
for argument in "$@"; do
    if [ "$consume_output" = "1" ]; then
        output="$argument"
        consume_output=0
    elif [ "$argument" = "-o" ]; then
        consume_output=1
    fi
done
if [ -z "$output" ]; then
    echo "missing output" >&2
    exit 2
fi
printf 'fake cubin' > "$output"
echo "fake nvcc completed"
"#,
    );
    let artifact = artifact();
    let options = NvccOptions::new().with_nvcc_path(&fake_nvcc);

    let compiled = compile_cuda_with_nvcc(&artifact, &options, temporary.path().join("out"))
        .expect("fake nvcc should succeed");

    assert_eq!(compiled.output_kind(), NvccOutputKind::Cubin);
    assert_eq!(
        fs::read_to_string(compiled.source_path()).unwrap(),
        artifact.source()
    );
    assert_eq!(fs::read(compiled.output_path()).unwrap(), b"fake cubin");
    assert!(
        compiled
            .command()
            .iter()
            .any(|argument| argument == "-cubin")
    );
    assert!(
        compiled
            .command()
            .iter()
            .any(|argument| argument == "-arch=sm_80")
    );
    assert!(
        !compiled
            .command()
            .iter()
            .any(|argument| argument == "--use_fast_math")
    );
    assert_eq!(compiled.stdout(), "fake nvcc completed\n");
}

#[test]
fn nvcc_compilation_records_explicit_fast_math_and_ptx_kind() {
    let temporary = TemporaryDirectory::new();
    let fake_nvcc = write_fake_nvcc(
        temporary.path(),
        r#"#!/bin/sh
output=""
consume_output=0
for argument in "$@"; do
    if [ "$consume_output" = "1" ]; then
        output="$argument"
        consume_output=0
    elif [ "$argument" = "-o" ]; then
        consume_output=1
    fi
done
printf 'fake ptx' > "$output"
"#,
    );
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu();
    graph.output("y", &y);
    let compilation = compile(&graph, &CompileConfig::new()).unwrap();
    let artifact = generate_cuda(&compilation, &CudaConfig::new().with_fast_math(true)).unwrap();
    let options = NvccOptions::new()
        .with_nvcc_path(&fake_nvcc)
        .with_output_kind(NvccOutputKind::Ptx);

    let compiled = compile_cuda_with_nvcc(&artifact, &options, temporary.path()).unwrap();

    assert_eq!(compiled.output_kind(), NvccOutputKind::Ptx);
    assert!(compiled.output_path().ends_with("kernels.ptx"));
    assert!(compiled.command().iter().any(|argument| argument == "-ptx"));
    assert!(
        compiled
            .command()
            .iter()
            .any(|argument| argument == "--use_fast_math")
    );
}

#[test]
fn unsuccessful_nvcc_exit_is_a_structured_diagnostic() {
    let temporary = TemporaryDirectory::new();
    let fake_nvcc = write_fake_nvcc(
        temporary.path(),
        "#!/bin/sh\necho 'simulated compiler failure' >&2\nexit 7\n",
    );
    let artifact = artifact();
    let options = NvccOptions::new().with_nvcc_path(&fake_nvcc);

    let error = compile_cuda_with_nvcc(&artifact, &options, temporary.path()).unwrap_err();

    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "nvcc_compile_failed"
                && diagnostic.message.contains("simulated compiler failure"))
    );
}

#[test]
fn successful_nvcc_without_output_is_a_structured_diagnostic() {
    let temporary = TemporaryDirectory::new();
    let fake_nvcc = write_fake_nvcc(temporary.path(), "#!/bin/sh\nexit 0\n");
    let artifact = artifact();
    let options = NvccOptions::new().with_nvcc_path(&fake_nvcc);

    let error = compile_cuda_with_nvcc(&artifact, &options, temporary.path()).unwrap_err();

    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "nvcc_output_unavailable")
    );
}

#[test]
fn missing_nvcc_is_a_structured_diagnostic() {
    let temporary = TemporaryDirectory::new();
    let artifact = artifact();
    let options = NvccOptions::new().with_nvcc_path(temporary.path().join("missing-nvcc"));

    let error = compile_cuda_with_nvcc(&artifact, &options, temporary.path()).unwrap_err();

    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "nvcc_unavailable")
    );
}

#[test]
fn failed_nvcc_compilation_cannot_leave_a_stale_binary() {
    let temporary = TemporaryDirectory::new();
    let fake_nvcc = write_fake_nvcc(temporary.path(), "#!/bin/sh\nexit 7\n");
    let artifact = artifact();
    let options = NvccOptions::new().with_nvcc_path(&fake_nvcc);
    let artifact_root = temporary.path().join("out");
    let stale_output = artifact_root.join("cuda").join("kernels.cubin");
    fs::create_dir_all(stale_output.parent().unwrap()).unwrap();
    fs::write(&stale_output, b"stale cubin").unwrap();

    let error = compile_cuda_with_nvcc(&artifact, &options, &artifact_root).unwrap_err();

    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "nvcc_compile_failed")
    );
    assert!(!stale_output.exists());
}
