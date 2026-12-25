mod fast_bpe;

use clap::Parser;
use fast_bpe::{
    file_fingerprint16, mmap_file_static, prune_cache_dir, runtime_cache_dir, LacunaTokenizer,
};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use ort::AsPointer;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};
use std::env;
use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const BIO_LABELS: [&str; 21] = [
    "O",
    "B-CLOUD_KEY",
    "I-CLOUD_KEY",
    "B-AI_API_KEY",
    "I-AI_API_KEY",
    "B-PAYMENT_SAAS_KEY",
    "I-PAYMENT_SAAS_KEY",
    "B-DEV_CICD_TOKEN",
    "I-DEV_CICD_TOKEN",
    "B-DB_CONNECTION_URI",
    "I-DB_CONNECTION_URI",
    "B-PRIVATE_KEY_MATERIAL",
    "I-PRIVATE_KEY_MATERIAL",
    "B-AUTH_BEARER_JWT",
    "I-AUTH_BEARER_JWT",
    "B-SIGNING_APP_SECRET",
    "I-SIGNING_APP_SECRET",
    "B-GENERIC_PASSWORD_SECRET",
    "I-GENERIC_PASSWORD_SECRET",
    "B-WEB_PII_SENSITIVE",
    "I-WEB_PII_SENSITIVE",
];

const RUBRIC_FLAGS: [&str; 4] = [
    "HAS_REAL_SECRET",
    "PLACEHOLDER_OR_BENIGN_DECOY",
    "OBFUSCATED_SECRET",
    "CRITICAL_BLOCK_TRIGGER",
];

const CHAR_PAD_ID: i64 = 256;
const MIN_SPAN_CONFIDENCE: f32 = 0.50;
const MIN_REAL_SECRET_PROB: f32 = 0.45;
const CHUNK_TRIGGER_TOKENS: usize = 512;
const CHUNK_CHARS: usize = 650;
const CHUNK_OVERLAP_CHARS: usize = 150;
const MAX_CONTEXT_CHARS: usize = 120;

#[derive(Parser, Debug)]
#[command(
    name = "lacuna",
    version,
    about = "Native Rust CLI for Lacuna (100% pure-neural ONNX + Linear-Chain CRF)."
)]
struct Cli {
    /// Optional file path(s) to scan. Reads stdin when omitted (and --text is not set).
    files: Vec<PathBuf>,

    /// Redact detected secrets (<REDACTED_LABEL_N>) to stdout and exit 0 instead of blocking.
    #[arg(short = 'r', long = "redact")]
    redact: bool,

    /// Scan an inline text string directly instead of stdin or files.
    #[arg(short = 't', long = "text", allow_hyphen_values = true)]
    text: Option<String>,

    /// Suppress passthrough stdout in check mode (exit code 0 if clean, 1 if secret detected).
    #[arg(short = 'q', long = "quiet")]
    quiet: bool,

    /// Emit structured JSON output (never includes raw secrets in audit findings).
    #[arg(long = "json")]
    as_json: bool,

    /// Specific ONNX model filename inside model dir (default from config.json / model_int8.onnx).
    #[arg(long = "onnx-file")]
    onnx_file: Option<String>,

    /// Optional custom ONNX model directory (overrides LACUNA_MODEL_DIR / default search).
    #[arg(long = "checkpoint")]
    checkpoint: Option<PathBuf>,

    /// Optional 1-line command context header (e.g. '$ git rev-parse HEAD') for short shell outputs.
    #[arg(long = "context", allow_hyphen_values = true)]
    context: Option<String>,

    /// Persistent warm NDJSON worker mode over stdin/stdout (loads model once, serves ~6-15ms scans).
    #[arg(long = "serve")]
    serve: bool,
}

#[derive(Deserialize)]
struct BundleConfig {
    #[serde(default = "default_max_length")]
    max_length: usize,
    #[serde(default = "default_onnx_file")]
    default_onnx_file: String,
    #[serde(default = "default_max_token_chars")]
    max_token_chars: usize,
}

fn default_max_length() -> usize {
    2048
}
fn default_onnx_file() -> String {
    "model_int8.onnx".to_string()
}
fn default_max_token_chars() -> usize {
    16
}

#[derive(Deserialize)]
struct CrfParams {
    transitions: Vec<Vec<f32>>,
    start_transitions: Vec<f32>,
    end_transitions: Vec<f32>,
}

#[derive(Clone, Debug)]
struct DetectedSpan {
    start: usize, // byte offset into UTF-8 text
    end: usize,   // byte offset into UTF-8 text
    label: String,
    text: String,
    confidence: f32,
}

#[derive(Serialize)]
struct AuditFinding {
    label: String,
    severity: String,
    start: usize,
    end: usize,
    confidence: f64,
    source: String,
    encoding: String,
    secret_sha256_prefix: String,
}

#[derive(Serialize)]
struct BlockJson<'a> {
    source: &'a str,
    action: &'a str,
    blocked_reason: String,
    latency_ms: f64,
    findings: Vec<AuditFinding>,
    redaction_count: usize,
}

#[derive(Serialize)]
struct ResultJson {
    source: String,
    action: String,
    sanitized_text: String,
    latency_ms: f64,
    findings: Vec<AuditFinding>,
    redaction_count: usize,
}

#[derive(Deserialize)]
struct ServeRequest {
    #[serde(default)]
    id: serde_json::Value,
    text: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    context: Option<String>,
}

#[derive(Serialize)]
struct ServeReady<'a> {
    ready: bool,
    version: &'a str,
}

#[derive(Serialize)]
struct ServeResponse {
    id: serde_json::Value,
    action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    blocked_reason: Option<String>,
    sanitized_text: String,
    latency_ms: f64,
    findings: Vec<AuditFinding>,
    redaction_count: usize,
}

#[derive(Serialize)]
struct ServeError {
    id: serde_json::Value,
    error: String,
}

fn severity_str(label: &str) -> &'static str {
    match label {
        "PRIVATE_KEY_MATERIAL" | "CLOUD_KEY" | "DB_CONNECTION_URI" | "PAYMENT_SAAS_KEY" => {
            "critical"
        }
        "AI_API_KEY"
        | "DEV_CICD_TOKEN"
        | "SIGNING_APP_SECRET"
        | "AUTH_BEARER_JWT"
        | "GENERIC_PASSWORD_SECRET" => "high",
        _ => "medium",
    }
}

fn severity_rank(label: &str) -> u8 {
    match severity_str(label) {
        "critical" => 3,
        "high" => 2,
        _ => 1,
    }
}

fn sha256_prefix16(value: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(value.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

fn resolve_model_dir(explicit: Option<&Path>) -> Result<PathBuf, String> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit {
        cands.push(p.to_path_buf());
    }
    if let Ok(env_dir) = env::var("LACUNA_MODEL_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            cands.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(cwd) = env::current_dir() {
        cands.push(cwd.join("checkpoints").join("v9_onnx"));
        cands.push(cwd.join("checkpoints").join("v8_onnx"));
        cands.push(cwd.join("checkpoints").join("v7_onnx"));
        cands.push(cwd.join("checkpoints").join("v6_onnx"));
        cands.push(cwd.join("checkpoints").join("v5_onnx"));
        cands.push(cwd.join("checkpoints").join("v4_onnx"));
        cands.push(cwd.join("checkpoints").join("v3_onnx"));
        cands.push(cwd.join("checkpoints").join("v2_onnx"));
        cands.push(cwd.join("checkpoints").join("v1_onnx"));
        cands.push(cwd.join("checkpoints").join("gen_13_onnx"));
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            if let Some(prefix) = bin_dir.parent() {
                cands.push(prefix.join("share").join("lacuna").join("v9_onnx"));
                cands.push(prefix.join("share").join("lacuna").join("v8_onnx"));
                cands.push(prefix.join("share").join("lacuna").join("v7_onnx"));
                cands.push(prefix.join("share").join("lacuna").join("v6_onnx"));
                cands.push(prefix.join("share").join("lacuna").join("v5_onnx"));
                cands.push(prefix.join("share").join("lacuna").join("v4_onnx"));
                cands.push(prefix.join("share").join("lacuna").join("v3_onnx"));
                cands.push(prefix.join("share").join("lacuna").join("v2_onnx"));
                cands.push(prefix.join("share").join("lacuna").join("v1_onnx"));
                cands.push(prefix.join("share").join("lacuna").join("gen_13_onnx"));
            }
        }
        if let Some(root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()).and_then(|p| p.parent()) {
            cands.push(root.join("checkpoints").join("v9_onnx"));
            cands.push(root.join("checkpoints").join("v8_onnx"));
            cands.push(root.join("checkpoints").join("v7_onnx"));
            cands.push(root.join("checkpoints").join("v6_onnx"));
            cands.push(root.join("checkpoints").join("v5_onnx"));
            cands.push(root.join("checkpoints").join("v4_onnx"));
            cands.push(root.join("checkpoints").join("v3_onnx"));
            cands.push(root.join("checkpoints").join("v2_onnx"));
            cands.push(root.join("checkpoints").join("v1_onnx"));
            cands.push(root.join("checkpoints").join("gen_13_onnx"));
        }
    }
    if let Ok(home) = env::var("HOME") {
        let base = env::var("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(home).join(".cache"));
        cands.push(base.join("lacuna").join("v9_onnx"));
        cands.push(base.join("lacuna").join("v8_onnx"));
        cands.push(base.join("lacuna").join("v7_onnx"));
        cands.push(base.join("lacuna").join("v6_onnx"));
        cands.push(base.join("lacuna").join("v5_onnx"));
        cands.push(base.join("lacuna").join("v4_onnx"));
        cands.push(base.join("lacuna").join("v3_onnx"));
        cands.push(base.join("lacuna").join("v2_onnx"));
        cands.push(base.join("lacuna").join("v1_onnx"));
        cands.push(base.join("lacuna").join("gen_13_onnx"));
    }

    for c in &cands {
        if c.join("crf_params.json").exists()
            && (c.join("model_int8.onnx").exists() || c.join("model.onnx").exists())
        {
            return Ok(c.clone());
        }
    }
    Err(format!(
        "Model bundle (crf_params.json + model_int8.onnx) not found in: {:?}",
        cands
    ))
}

fn default_intra_threads() -> usize {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut std::ffi::c_void,
                oldlenp: *mut usize,
                newp: *mut std::ffi::c_void,
                newlen: usize,
            ) -> std::ffi::c_int;
        }
        let mut pcores: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        let key = b"hw.perflevel0.physicalcpu\0";
        let rc = unsafe {
            sysctlbyname(
                key.as_ptr() as *const std::ffi::c_char,
                (&mut pcores as *mut i32) as *mut std::ffi::c_void,
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && pcores > 0 {
            return (pcores as usize).min(6);
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().min(6))
        .unwrap_or(4)
}

struct RustOnnxCrfEngine {
    _ort_env: Environment,
    threads: usize,
    session: Session,
    tokenizer: LacunaTokenizer,
    transitions_t: Vec<f32>, // transposed [to_tag * C + from_tag] for contiguous Viterbi inner loop
    start_transitions: Vec<f32>,
    end_transitions: Vec<f32>,
    num_tags: usize,
    max_length: usize,
    use_char_cnn: bool,
    use_char_boundary: bool,
    max_token_chars: usize,
}

fn default_chunk_workers(n_windows: usize, min_threads: usize) -> usize {
    if n_windows <= 1 {
        return 1;
    }
    if let Ok(v) = env::var("LACUNA_CHUNK_WORKERS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            if n >= 1 {
                return n.min(n_windows);
            }
        }
    }
    let total_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(min_threads);
    n_windows.min(total_cpus.max(min_threads).min(16))
}

fn build_ort_base(
    ort_env: &Environment,
    intra_threads: usize,
) -> Result<ort::session::builder::SessionBuilder, String> {
    Session::builder(ort_env)
        .map_err(|e| format!("ORT session builder error: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ORT opt level error: {e}"))?
        .with_parallel_execution(false)
        .map_err(|e| format!("ORT exec mode error: {e}"))?
        .with_intra_threads(intra_threads.max(1))
        .map_err(|e| format!("ORT intra threads error: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("ORT inter threads error: {e}"))
}

fn commit_ort_mmap(
    ort_env: &Environment,
    bytes: &'static [u8],
    intra_threads: usize,
) -> Result<Session, String> {
    build_ort_base(ort_env, intra_threads)?
        .with_config_entry("session.load_model_format", "ORT")
        .map_err(|e| format!("ORT load format config error: {e}"))?
        .with_config_entry("session.use_ort_model_bytes_directly", "1")
        .map_err(|e| format!("ORT bytes_directly config error: {e}"))?
        .with_config_entry("session.use_ort_model_bytes_for_initializers", "1")
        .map_err(|e| format!("ORT bytes_for_init config error: {e}"))?
        .commit_from_memory(bytes)
        .map_err(|e| format!("ORT commit_from_memory failed: {e}"))
}

fn ort_status_to_result(st: ort::sys::OrtStatusPtr, ctx: &str) -> Result<(), String> {
    if st.0.is_null() {
        return Ok(());
    }
    let api = ort::api();
    let msg = unsafe {
        let c = (api.GetErrorMessage)(st.0);
        let s = std::ffi::CStr::from_ptr(c).to_string_lossy().into_owned();
        (api.ReleaseStatus)(st.0);
        s
    };
    Err(format!("{ctx}: {msg}"))
}

/// RAII guard for raw `OrtValue*` outputs returned by concurrent `OrtApi::Run`.
struct OwnedOrtOutputs {
    ptrs: [*mut ort::sys::OrtValue; 3],
    len: usize,
}

impl OwnedOrtOutputs {
    fn extract_f32_slice(&self, idx: usize, min_len: usize, name: &str) -> Result<&[f32], String> {
        if idx >= self.len || self.ptrs[idx].is_null() {
            return Err(format!("Missing ORT output tensor '{name}'"));
        }
        let api = ort::api();
        let val_ptr = self.ptrs[idx];
        let mut info_ptr: *mut ort::sys::OrtTensorTypeAndShapeInfo = std::ptr::null_mut();
        ort_status_to_result(
            unsafe { (api.GetTensorTypeAndShape)(val_ptr, &mut info_ptr) },
            &format!("GetTensorTypeAndShape('{name}')"),
        )?;
        let mut elem_type =
            ort::sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        let st_ty = unsafe { (api.GetTensorElementType)(info_ptr, &mut elem_type) };
        let mut count: usize = 0;
        let st_cnt = if st_ty.0.is_null() {
            unsafe { (api.GetTensorShapeElementCount)(info_ptr, &mut count) }
        } else {
            st_ty
        };
        unsafe { (api.ReleaseTensorTypeAndShapeInfo)(info_ptr) };
        ort_status_to_result(st_cnt, &format!("Tensor metadata error for '{name}'"))?;
        if elem_type != ort::sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT {
            return Err(format!("Expected float32 output for '{name}', got {elem_type:?}"));
        }
        if count < min_len {
            return Err(format!("Output '{name}' too small: {count} < {min_len}"));
        }
        let mut data_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        ort_status_to_result(
            unsafe { (api.GetTensorMutableData)(val_ptr, &mut data_ptr) },
            &format!("GetTensorMutableData('{name}')"),
        )?;
        if data_ptr.is_null() {
            return Err(format!("Null tensor buffer for '{name}'"));
        }
        Ok(unsafe { std::slice::from_raw_parts(data_ptr as *const f32, count) })
    }
}

impl Drop for OwnedOrtOutputs {
    fn drop(&mut self) {
        let api = ort::api();
        for i in 0..self.len {
            if !self.ptrs[i].is_null() {
                unsafe { (api.ReleaseValue)(self.ptrs[i]) };
                self.ptrs[i] = std::ptr::null_mut();
            }
        }
    }
}

/// Run an immutable CPUExecutionProvider ORT session concurrently via `OrtApi::Run`.
///
/// Mirrors Python `onnxruntime.InferenceSession.run()` (which releases the GIL and calls
/// `InferenceSession::Run` concurrently across worker threads on CPUExecutionProvider with
/// profiling disabled — safe per microsoft/onnxruntime#114) while avoiding multi-session
/// weight-prepacking latency and RAM duplication.
fn run_cpu_session_shared(
    session: &Session,
    t_ids: &Tensor<i64>,
    t_mask: &Tensor<i64>,
    t_chars: Option<&Tensor<i64>>,
    want_char_logits: bool,
) -> Result<OwnedOrtOutputs, String> {
    let api = ort::api();
    let in_names_3 = [
        c"input_ids".as_ptr(),
        c"attention_mask".as_ptr(),
        c"char_ids".as_ptr(),
    ];
    let in_ptrs_3 = [
        t_ids.ptr(),
        t_mask.ptr(),
        t_chars.map_or(std::ptr::null(), |t| t.ptr()),
    ];
    let in_len = if t_chars.is_some() { 3 } else { 2 };

    let out_names_3 = [
        c"emissions".as_ptr(),
        c"rubric_logits".as_ptr(),
        c"char_logits".as_ptr(),
    ];
    let out_len = if want_char_logits { 3 } else { 2 };
    let mut out = OwnedOrtOutputs {
        ptrs: [std::ptr::null_mut(); 3],
        len: out_len,
    };

    let status = unsafe {
        (api.Run)(
            session.ptr().cast_mut(),
            std::ptr::null(),
            in_names_3.as_ptr(),
            in_ptrs_3.as_ptr(),
            in_len,
            out_names_3.as_ptr(),
            out_len,
            out.ptrs.as_mut_ptr(),
        )
    };
    ort_status_to_result(status, "ORT run error")?;
    Ok(out)
}

impl RustOnnxCrfEngine {
    fn load(model_dir: &Path, onnx_file: Option<&str>) -> Result<Self, String> {
        let cfg: BundleConfig = if model_dir.join("config.json").exists() {
            let raw = fs::read_to_string(model_dir.join("config.json"))
                .map_err(|e| format!("Failed reading config.json: {e}"))?;
            serde_json::from_str(&raw).map_err(|e| format!("Invalid config.json: {e}"))?
        } else {
            BundleConfig {
                max_length: default_max_length(),
                default_onnx_file: default_onnx_file(),
                max_token_chars: default_max_token_chars(),
            }
        };

        let chosen = onnx_file
            .map(String::from)
            .or_else(|| env::var("LACUNA_ONNX_FILE").ok().filter(|s| !s.is_empty()))
            .unwrap_or(cfg.default_onnx_file);

        let mut onnx_path = model_dir.join(&chosen);
        if !onnx_path.exists() {
            let fallback_name = if chosen == "model.onnx" {
                "model_int8.onnx"
            } else {
                "model.onnx"
            };
            let fallback = model_dir.join(fallback_name);
            if !fallback.exists() {
                return Err(format!("ONNX file not found: {}", onnx_path.display()));
            }
            onnx_path = fallback;
        }

        let tok_path = model_dir.join("tokenizer.json");
        let crf_path = model_dir.join("crf_params.json");
        let threads = default_intra_threads();

        let timing = env::var_os("LACUNA_TIMING").is_some();
        let t_load0 = Instant::now();
        // Load tokenizer + CRF on worker threads while ORT loads on the main thread!
        let (tok_res, sess_res, crf_res) = std::thread::scope(|s| {
            let h_tok = s.spawn(|| {
                let t0 = Instant::now();
                let r = LacunaTokenizer::load(&tok_path);
                if timing {
                    let kind = match &r {
                        Ok(LacunaTokenizer::Fast(_)) => "fast_bpe",
                        Ok(LacunaTokenizer::Hf(_)) => "hf_json",
                        Err(_) => "err",
                    };
                    eprintln!("[lacuna timing] tok ({kind}): {:.1}ms", t0.elapsed().as_secs_f64() * 1000.0);
                }
                r
            });
            let h_crf = s.spawn(|| -> Result<CrfParams, String> {
                let crf_raw = fs::read_to_string(&crf_path)
                    .map_err(|e| format!("Failed reading crf_params.json: {e}"))?;
                serde_json::from_str(&crf_raw)
                    .map_err(|e| format!("Invalid crf_params.json: {e}"))
            });

            let sess_out: Result<(Environment, Session), String> = (|| {
                let t0 = Instant::now();
                let ort_env = ort::init()
                    .with_name("lacuna")
                    .build()
                    .map_err(|e| format!("ORT env init error: {e}"))?;
                let t_env = t0.elapsed().as_secs_f64() * 1000.0;

                let is_onnx = onnx_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("onnx"))
                    .unwrap_or(false);
                if is_onnx {
                    if let (Some(cache_dir), Ok(fp)) = (runtime_cache_dir(), file_fingerprint16(&onnx_path)) {
                        let arch = env::consts::ARCH;
                        let ort_cache = cache_dir.join(format!(
                            "model_{fp}_{arch}_ort1.{}.ort",
                            ort::MINOR_VERSION
                        ));
                        if ort_cache.exists()
                            && fs::metadata(&ort_cache).map(|m| m.len() > 0).unwrap_or(false)
                        {
                            if let Ok(mapped) = mmap_file_static(&ort_cache) {
                                if let Ok(sess) = commit_ort_mmap(&ort_env, mapped, threads) {
                                    if timing {
                                        eprintln!(
                                            "[lacuna timing] ort (mmap .ort, env={t_env:.1}ms, {threads}t): {:.1}ms",
                                            t0.elapsed().as_secs_f64() * 1000.0
                                        );
                                    }
                                    return Ok((ort_env, sess));
                                }
                            }
                            let _ = fs::remove_file(&ort_cache);
                        }

                        let tmp_ort = cache_dir.join(format!(
                            "{}.tmp.{}",
                            ort_cache
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("model.ort"),
                            process::id()
                        ));
                        let saved = build_ort_base(&ort_env, threads)?
                            .with_optimized_model_path(&tmp_ort)
                            .map_err(|e| format!("ORT opt path error: {e}"))?
                            .with_config_entry("session.save_model_format", "ORT")
                            .map_err(|e| format!("ORT save format config error: {e}"))?
                            .commit_from_file(&onnx_path);
                        if let Ok(sess) = saved {
                            if fs::metadata(&tmp_ort).map(|m| m.len() > 0).unwrap_or(false) {
                                if fs::rename(&tmp_ort, &ort_cache).is_ok() {
                                    prune_cache_dir(&cache_dir, "model_", ".ort", 4);
                                } else {
                                    let _ = fs::remove_file(&tmp_ort);
                                }
                            } else {
                                let _ = fs::remove_file(&tmp_ort);
                            }
                            if timing {
                                eprintln!(
                                    "[lacuna timing] ort (.onnx -> saved .ort, {threads}t): {:.1}ms",
                                    t0.elapsed().as_secs_f64() * 1000.0
                                );
                            }
                            return Ok((ort_env, sess));
                        }
                        let _ = fs::remove_file(&tmp_ort);
                    }
                }

                let sess = build_ort_base(&ort_env, threads)?
                    .commit_from_file(&onnx_path)
                    .map_err(|e| format!("ORT load {} failed: {e}", onnx_path.display()))?;
                if timing {
                    eprintln!(
                        "[lacuna timing] ort (.onnx direct, {threads}t): {:.1}ms",
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
                Ok((ort_env, sess))
            })();

            (
                h_tok.join().map_err(|_| "Tokenizer thread panicked".to_string()),
                sess_out,
                h_crf.join().map_err(|_| "CRF thread panicked".to_string()),
            )
        });
        if timing {
            eprintln!("[lacuna timing] load total: {:.1}ms", t_load0.elapsed().as_secs_f64() * 1000.0);
        }
        let tokenizer = tok_res??;
        let (_ort_env, session) = sess_res?;
        let crf = crf_res??;

        let num_tags = crf.start_transitions.len();
        let mut transitions_t = vec![0.0f32; num_tags * num_tags];
        for (from_tag, row) in crf.transitions.iter().enumerate() {
            for (to_tag, &val) in row.iter().enumerate() {
                transitions_t[to_tag * num_tags + from_tag] = val;
            }
        }

        let use_char_cnn = session.inputs().iter().any(|inp| inp.name() == "char_ids");
        let use_char_boundary = session.outputs().iter().any(|out| out.name() == "char_logits");

        Ok(Self {
            _ort_env,
            threads,
            session,
            tokenizer,
            transitions_t,
            start_transitions: crf.start_transitions,
            end_transitions: crf.end_transitions,
            num_tags,
            max_length: cfg.max_length,
            use_char_cnn,
            use_char_boundary,
            max_token_chars: cfg.max_token_chars,
        })
    }

    fn viterbi_decode_with(
        transitions_t: &[f32],
        start_transitions: &[f32],
        end_transitions: &[f32],
        c: usize,
        emissions: &[f32],
        seq_len: usize,
    ) -> Vec<usize> {
        let mut score = vec![0.0f32; c];
        for j in 0..c {
            score[j] = start_transitions[j] + emissions[j];
        }
        let mut backpointers = vec![0usize; seq_len.saturating_sub(1) * c];
        let mut next_score = vec![0.0f32; c];

        for t in 1..seq_len {
            let emit_row = &emissions[t * c..(t + 1) * c];
            let bp_row = &mut backpointers[(t - 1) * c..t * c];
            for to_tag in 0..c {
                let trans_col = &transitions_t[to_tag * c..(to_tag + 1) * c];
                let mut best_val = f32::NEG_INFINITY;
                let mut best_prev = 0usize;
                for from_tag in 0..c {
                    let v = score[from_tag] + trans_col[from_tag];
                    if v > best_val {
                        best_val = v;
                        best_prev = from_tag;
                    }
                }
                bp_row[to_tag] = best_prev;
                next_score[to_tag] = best_val + emit_row[to_tag];
            }
            score.copy_from_slice(&next_score);
        }

        let mut last_tag = 0usize;
        let mut best_final = f32::NEG_INFINITY;
        for j in 0..c {
            let v = score[j] + end_transitions[j];
            if v > best_final {
                best_final = v;
                last_tag = j;
            }
        }

        let mut path = Vec::with_capacity(seq_len);
        path.push(last_tag);
        for t in (0..seq_len.saturating_sub(1)).rev() {
            last_tag = backpointers[t * c + last_tag];
            path.push(last_tag);
        }
        path.reverse();
        path
    }

    fn tags_to_spans_with(
        c: usize,
        max_c: usize,
        text: &str,
        tag_ids: &[usize],
        emissions: &[f32],
        offsets: &[(usize, usize)],
        char_logits: Option<&[f32]>,
    ) -> Vec<DetectedSpan> {
        let half = max_c / 2;
        let mut spans: Vec<DetectedSpan> = Vec::new();
        let mut cur_label: Option<&str> = None;
        let mut cur_start: usize = 0;
        let mut cur_end: usize = 0;
        let mut cur_confs: Vec<f32> = Vec::new();
        let mut cur_toks: Vec<usize> = Vec::new();

        let flush = |spans: &mut Vec<DetectedSpan>,
                     cur_label: &mut Option<&str>,
                     cur_start: &mut usize,
                     cur_end: &mut usize,
                     cur_confs: &mut Vec<f32>,
                     cur_toks: &mut Vec<usize>| {
            if let Some(lbl) = *cur_label {
                if *cur_start < *cur_end && *cur_end <= text.len() {
                    let mut rs = *cur_start;
                    let mut re = *cur_end;
                    if let Some(cl) = char_logits {
                        if !cur_toks.is_empty() {
                            let mut left: usize = 0;
                            let mut right: usize = cur_toks.len() - 1;
                            let mut valid_span = true;

                            // Pure-neural left byte-boundary trim (bit-for-bit identical to Python)
                            // Exact maximum-likelihood contiguous byte-boundary decoding on `char_logits`
                            while left < right {
                                let ti = cur_toks[left];
                                let (ts, te) = offsets[ti];
                                let nb = te.saturating_sub(ts);
                                if nb == 0 {
                                    left += 1;
                                    continue;
                                }
                                let lead_lim = if nb > max_c { half } else { nb };
                                let row = &cl[ti * max_c..(ti + 1) * max_c];
                                let mut best_c = lead_lim;
                                let mut best_s = 0.0_f64;
                                let mut cur = 0.0_f64;
                                for k in (0..lead_lim).rev() {
                                    cur += row[k] as f64;
                                    if cur >= best_s {
                                        best_s = cur;
                                        best_c = k;
                                    }
                                }
                                if best_c >= lead_lim && nb <= max_c {
                                    left += 1;
                                    continue;
                                }
                                let mut ns = (ts + best_c).min(te);
                                while ns < te && !text.is_char_boundary(ns) {
                                    ns += 1;
                                }
                                rs = ns;
                                break;
                            }

                            while right > left {
                                let ti = cur_toks[right];
                                let (ts, te) = offsets[ti];
                                let nb = te.saturating_sub(ts);
                                if nb == 0 {
                                    right -= 1;
                                    continue;
                                }
                                let row = &cl[ti * max_c..(ti + 1) * max_c];
                                if nb <= max_c {
                                    let mut best_c = 0usize;
                                    let mut best_s = 0.0_f64;
                                    let mut cur = 0.0_f64;
                                    for k in 0..nb {
                                        cur += row[k] as f64;
                                        if cur >= best_s {
                                            best_s = cur;
                                            best_c = k + 1;
                                        }
                                    }
                                    if best_c == 0 {
                                        right -= 1;
                                        continue;
                                    }
                                    let mut ne = (ts + best_c).min(te);
                                    while ne > ts && !text.is_char_boundary(ne) {
                                        ne -= 1;
                                    }
                                    re = ne;
                                    break;
                                } else {
                                    let tail_n = max_c - half;
                                    let mut best_c = 0usize;
                                    let mut best_s = 0.0_f64;
                                    let mut cur = 0.0_f64;
                                    for j in 0..tail_n {
                                        cur += row[half + j] as f64;
                                        if cur >= best_s {
                                            best_s = cur;
                                            best_c = j + 1;
                                        }
                                    }
                                    let mut ne = (ts + (nb - tail_n) + best_c).min(te);
                                    while ne > ts && !text.is_char_boundary(ne) {
                                        ne -= 1;
                                    }
                                    re = ne;
                                    break;
                                }
                            }

                            if left == right {
                                let ti = cur_toks[left];
                                let (ts, te) = offsets[ti];
                                let nb = te.saturating_sub(ts);
                                let row = &cl[ti * max_c..(ti + 1) * max_c];
                                if nb == 0 {
                                    valid_span = false;
                                } else if nb <= max_c {
                                    let mut best_s = 0.0_f64;
                                    let mut best_a = 0usize;
                                    let mut best_b = 0usize;
                                    let mut cur = 0.0_f64;
                                    let mut cur_a = 0usize;
                                    for k in 0..nb {
                                        let v = row[k] as f64;
                                        if cur + v < v {
                                            cur = v;
                                            cur_a = k;
                                        } else {
                                            cur += v;
                                        }
                                        if cur > best_s {
                                            best_s = cur;
                                            best_a = cur_a;
                                            best_b = k + 1;
                                        }
                                    }
                                    if best_b <= best_a {
                                        valid_span = false;
                                    } else {
                                        let mut ns = (ts + best_a).min(te);
                                        while ns < te && !text.is_char_boundary(ns) {
                                            ns += 1;
                                        }
                                        let mut ne = (ts + best_b).min(te);
                                        while ne > ts && !text.is_char_boundary(ne) {
                                            ne -= 1;
                                        }
                                        rs = ns;
                                        re = ne;
                                    }
                                } else {
                                    let mut best_a = half;
                                    let mut best_ls = 0.0_f64;
                                    let mut cur = 0.0_f64;
                                    for k in (0..half).rev() {
                                        cur += row[k] as f64;
                                        if cur >= best_ls {
                                            best_ls = cur;
                                            best_a = k;
                                        }
                                    }
                                    let tail_n = max_c - half;
                                    let mut best_rc = 0usize;
                                    let mut best_rs = 0.0_f64;
                                    cur = 0.0_f64;
                                    for j in 0..tail_n {
                                        cur += row[half + j] as f64;
                                        if cur >= best_rs {
                                            best_rs = cur;
                                            best_rc = j + 1;
                                        }
                                    }
                                    let best_b = (nb - tail_n) + best_rc;
                                    if best_b <= best_a {
                                        valid_span = false;
                                    } else {
                                        let mut ns = (ts + best_a).min(te);
                                        while ns < te && !text.is_char_boundary(ns) {
                                            ns += 1;
                                        }
                                        let mut ne = (ts + best_b).min(te);
                                        while ne > ts && !text.is_char_boundary(ne) {
                                            ne -= 1;
                                        }
                                        rs = ns;
                                        re = ne;
                                    }
                                }
                            } else if left > right {
                                valid_span = false;
                            }
                            if !valid_span {
                                rs = 0;
                                re = 0;
                            }
                        }
                    }

                    if rs < re && re <= text.len() && text.is_char_boundary(rs) && text.is_char_boundary(re) {
                        let slice = &text[rs..re];
                        let trim_front = slice.len() - slice.trim_start().len();
                        let trim_back = slice.len() - slice.trim_end().len();
                        let s = rs + trim_front;
                        let e = re.saturating_sub(trim_back);
                        if e > s && text.is_char_boundary(s) && text.is_char_boundary(e) {
                            let conf = if cur_confs.is_empty() {
                                0.0
                            } else {
                                cur_confs.iter().sum::<f32>() / cur_confs.len() as f32
                            };
                            spans.push(DetectedSpan {
                                start: s,
                                end: e,
                                label: lbl.to_string(),
                                text: text[s..e].to_string(),
                                confidence: conf,
                            });
                        }
                    }
                }
            }
            *cur_label = None;
            *cur_start = 0;
            *cur_end = 0;
            cur_confs.clear();
            cur_toks.clear();
        };

        let limit = tag_ids.len().min(offsets.len());
        for i in 0..limit {
            let (s, e) = offsets[i];
            if e <= s {
                flush(&mut spans, &mut cur_label, &mut cur_start, &mut cur_end, &mut cur_confs, &mut cur_toks);
                continue;
            }
            let tid = tag_ids[i];
            let tag = BIO_LABELS[tid];
            if tag == "O" {
                flush(&mut spans, &mut cur_label, &mut cur_start, &mut cur_end, &mut cur_confs, &mut cur_toks);
                continue;
            }
            let (prefix, lbl) = tag.split_once('-').unwrap_or(("O", ""));
            // Softmax p_secret = 1 - P(O)
            let row = &emissions[i * c..(i + 1) * c];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_e: f32 = row.iter().map(|&v| (v - max_v).exp()).sum();
            let p_o = (row[0] - max_v).exp() / sum_e;
            let p_secret = 1.0 - p_o;

            if prefix == "I" && cur_label == Some(lbl) {
                cur_end = e;
                cur_confs.push(p_secret);
                cur_toks.push(i);
            } else if prefix == "B" && cur_label == Some(lbl) && s == cur_end {
                cur_end = e;
                cur_confs.push(p_secret);
                cur_toks.push(i);
            } else {
                flush(&mut spans, &mut cur_label, &mut cur_start, &mut cur_end, &mut cur_confs, &mut cur_toks);
                cur_label = Some(lbl);
                cur_start = s;
                cur_end = e;
                cur_confs.push(p_secret);
                cur_toks.push(i);
            }
        }
        flush(&mut spans, &mut cur_label, &mut cur_start, &mut cur_end, &mut cur_confs, &mut cur_toks);
        spans
    }

    fn scan_window_with_session(
        session: &Session,
        transitions_t: &[f32],
        start_transitions: &[f32],
        end_transitions: &[f32],
        num_tags: usize,
        max_length: usize,
        use_char_cnn: bool,
        use_char_boundary: bool,
        max_token_chars: usize,
        text: &str,
        ids_slice: &[u32],
        mask_slice: &[u32],
        offsets_slice: &[(usize, usize)],
    ) -> Result<(Vec<DetectedSpan>, [f32; 4]), String> {
        let seq_len = ids_slice.len().min(max_length);
        let ids_i64: Vec<i64> = ids_slice[..seq_len].iter().map(|&v| v as i64).collect();
        let mask_i64: Vec<i64> = mask_slice[..seq_len].iter().map(|&v| v as i64).collect();
        let offsets = &offsets_slice[..seq_len];

        let t_ids = Tensor::from_array(([1usize, seq_len], ids_i64))
            .map_err(|e| format!("Tensor input_ids error: {e}"))?;
        let t_mask = Tensor::from_array(([1usize, seq_len], mask_i64))
            .map_err(|e| format!("Tensor attention_mask error: {e}"))?;

        let t_chars = if use_char_cnn {
            let max_c = max_token_chars;
            let half = max_c / 2;
            let mut char_buf = vec![CHAR_PAD_ID; seq_len * max_c];
            let t_bytes = text.as_bytes();
            for (i, &(s, e)) in offsets.iter().enumerate() {
                if e <= s || s >= t_bytes.len() {
                    continue;
                }
                let raw = &t_bytes[s..e.min(t_bytes.len())];
                let base = i * max_c;
                if raw.len() > max_c {
                    for j in 0..half {
                        char_buf[base + j] = raw[j] as i64;
                    }
                    let tail_n = max_c - half;
                    let tail_start = raw.len() - tail_n;
                    for j in 0..tail_n {
                        char_buf[base + half + j] = raw[tail_start + j] as i64;
                    }
                } else {
                    for (j, &b) in raw.iter().enumerate() {
                        char_buf[base + j] = b as i64;
                    }
                }
            }
            Some(
                Tensor::from_array(([1usize, seq_len, max_c], char_buf))
                    .map_err(|e| format!("Tensor char_ids error: {e}"))?,
            )
        } else {
            None
        };

        let want_cl = use_char_cnn && use_char_boundary;
        let outputs = run_cpu_session_shared(session, &t_ids, &t_mask, t_chars.as_ref(), want_cl)?;
        let em_slice = outputs.extract_f32_slice(0, seq_len * num_tags, "emissions")?;
        let rl_slice = outputs.extract_f32_slice(1, 4, "rubric_logits")?;
        let cl_opt: Option<&[f32]> = if want_cl {
            Some(outputs.extract_f32_slice(2, seq_len * max_token_chars, "char_logits")?)
        } else {
            None
        };

        let mut rubric = [0.0f32; 4];
        for i in 0..4 {
            let z = rl_slice[i].clamp(-30.0, 30.0);
            rubric[i] = 1.0 / (1.0 + (-z).exp());
        }

        let best_tags = Self::viterbi_decode_with(
            transitions_t,
            start_transitions,
            end_transitions,
            num_tags,
            em_slice,
            seq_len,
        );
        let mut spans = Self::tags_to_spans_with(
            num_tags,
            max_token_chars,
            text,
            &best_tags,
            em_slice,
            offsets,
            cl_opt,
        );

        let p_real = rubric[0];
        let p_decoy = rubric[1];
        if p_decoy > p_real && p_decoy >= 0.50 {
            spans.clear();
            rubric[0] = p_real.min(0.20);
        } else if p_real < MIN_REAL_SECRET_PROB {
            spans.clear();
        }
        Ok((spans, rubric))
    }

    fn scan_single_window(
        &self,
        text: &str,
        ids_slice: &[u32],
        mask_slice: &[u32],
        offsets_slice: &[(usize, usize)],
    ) -> Result<(Vec<DetectedSpan>, [f32; 4]), String> {
        Self::scan_window_with_session(
            &self.session,
            &self.transitions_t,
            &self.start_transitions,
            &self.end_transitions,
            self.num_tags,
            self.max_length,
            self.use_char_cnn,
            self.use_char_boundary,
            self.max_token_chars,
            text,
            ids_slice,
            mask_slice,
            offsets_slice,
        )
    }

    fn iter_sliding_windows(text: &str) -> Vec<(usize, &str)> {
        let char_indices: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
        let n_chars = char_indices.len();
        let step = (CHUNK_CHARS - CHUNK_OVERLAP_CHARS).max(256);
        let mut windows = Vec::new();
        let mut pos_c = 0usize;

        while pos_c < n_chars {
            let mut end_c = (pos_c + CHUNK_CHARS).min(n_chars);
            let pos_b = char_indices[pos_c];
            let mut end_b = if end_c < n_chars {
                char_indices[end_c]
            } else {
                text.len()
            };
            if end_c < n_chars {
                let search_from_c = (pos_c + step / 2).min(end_c);
                let search_from_b = char_indices[search_from_c];
                if let Some(rel_nl) = text[search_from_b..end_b].rfind('\n') {
                    end_b = search_from_b + rel_nl + 1;
                    end_c = char_indices.partition_point(|&b| b < end_b);
                }
            }
            windows.push((pos_b, &text[pos_b..end_b]));
            if end_c >= n_chars {
                break;
            }
            let mut next_c = end_c.saturating_sub(CHUNK_OVERLAP_CHARS).max(pos_c + 1);
            let next_b = char_indices[next_c];
            if let Some(rel_nl) = text[next_b..end_b].find('\n') {
                let cand_b = next_b + rel_nl + 1;
                if cand_b < end_b {
                    next_c = char_indices.partition_point(|&b| b < cand_b);
                }
            }
            pos_c = next_c;
        }
        windows
    }

    fn normalize_context_prefix(context: Option<&str>) -> Option<String> {
        let raw = context?;
        let first = raw
            .split('\n')
            .next()
            .unwrap_or("")
            .trim_end_matches('\r')
            .trim();
        if first.is_empty() {
            return None;
        }
        let truncated: &str = match first.char_indices().nth(MAX_CONTEXT_CHARS) {
            Some((byte_idx, _)) => first[..byte_idx].trim_end(),
            None => first,
        };
        if truncated.is_empty() {
            return None;
        }
        Some(format!("{truncated}\n"))
    }

    fn strip_context_prefix(
        text: &str,
        prefix_bytes: usize,
        raw_spans: Vec<DetectedSpan>,
        rubric: [f32; 4],
    ) -> Option<(Vec<DetectedSpan>, [f32; 4])> {
        if raw_spans.iter().any(|sp| sp.start < prefix_bytes) {
            return None;
        }
        let mut body_spans: Vec<DetectedSpan> = Vec::with_capacity(raw_spans.len());
        for sp in raw_spans {
            if sp.end <= prefix_bytes {
                continue;
            }
            let rs = sp.start.saturating_sub(prefix_bytes);
            let re = (sp.end - prefix_bytes).min(text.len());
            if rs < re && text.is_char_boundary(rs) && text.is_char_boundary(re) {
                let slice = &text[rs..re];
                let trim_front = slice.len() - slice.trim_start().len();
                let trim_back = slice.len() - slice.trim_end().len();
                let s = rs + trim_front;
                let e = re.saturating_sub(trim_back);
                if e > s && text.is_char_boundary(s) && text.is_char_boundary(e) {
                    body_spans.push(DetectedSpan {
                        start: s,
                        end: e,
                        label: sp.label,
                        text: text[s..e].to_string(),
                        confidence: sp.confidence,
                    });
                }
            }
        }
        let has_confident_body = body_spans
            .iter()
            .any(|sp| sp.confidence >= MIN_SPAN_CONFIDENCE);
        if !has_confident_body && rubric[0] >= MIN_REAL_SECRET_PROB {
            return None;
        }
        Some((body_spans, rubric))
    }

    fn is_chunk_hit(spans: &[DetectedSpan], rubric: &[f32; 4]) -> bool {
        rubric[0] >= MIN_REAL_SECRET_PROB
            || spans.iter().any(|s| s.confidence >= MIN_SPAN_CONFIDENCE)
    }

    fn scan(
        &self,
        text: &str,
        fail_fast: bool,
        context: Option<&str>,
    ) -> Result<(Vec<DetectedSpan>, [f32; 4], f64), String> {
        let t0 = Instant::now();
        let trigger = CHUNK_TRIGGER_TOKENS.min(self.max_length);
        let max_single_bytes = self.tokenizer.max_token_bytes().saturating_mul(trigger);

        if let Some(prefix) = Self::normalize_context_prefix(context) {
            let mut combined = String::with_capacity(prefix.len() + text.len());
            combined.push_str(&prefix);
            combined.push_str(text);
            if max_single_bytes == 0 || combined.len() <= max_single_bytes {
                let comb_enc = self.tokenizer.encode(&combined)?;
                if comb_enc.ids.len() <= trigger {
                    let (c_spans, c_rub) = self.scan_single_window(
                        &combined,
                        &comb_enc.ids,
                        &comb_enc.attention_mask,
                        &comb_enc.offsets,
                    )?;
                    if let Some((body_spans, body_rub)) =
                        Self::strip_context_prefix(text, prefix.len(), c_spans, c_rub)
                    {
                        let merged = merge_overlapping_spans(
                            body_spans
                                .into_iter()
                                .filter(|s| s.confidence >= MIN_SPAN_CONFIDENCE)
                                .collect(),
                        );
                        let elapsed_ms =
                            (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
                        return Ok((merged, body_rub, elapsed_ms));
                    }
                }
            }
        }

        let single_enc = if max_single_bytes > 0 && text.len() > max_single_bytes {
            None
        } else {
            let enc = self.tokenizer.encode(text)?;
            if enc.ids.len() <= trigger {
                Some(enc)
            } else {
                None
            }
        };

        let (raw_spans, rubric) = if let Some(enc) = single_enc {
            self.scan_single_window(text, &enc.ids, &enc.attention_mask, &enc.offsets)?
        } else {
            let windows = Self::iter_sliding_windows(text);
            let n_chunks = windows.len();
            let workers = default_chunk_workers(n_chunks, self.threads);
            let earliest_hit = AtomicUsize::new(n_chunks);

            let chunk_results: Vec<Option<(Vec<DetectedSpan>, [f32; 4])>> = if n_chunks >= 2
                && workers >= 2
                && self.threads >= 2
            {
                let next_idx = AtomicUsize::new(0);
                let session = &self.session;
                let tokenizer = &self.tokenizer;
                let transitions_t = &self.transitions_t;
                let start_transitions = &self.start_transitions;
                let end_transitions = &self.end_transitions;
                let num_tags = self.num_tags;
                let max_length = self.max_length;
                let use_char_cnn = self.use_char_cnn;
                let use_char_boundary = self.use_char_boundary;
                let max_token_chars = self.max_token_chars;

                let worker_results: Result<Vec<Vec<(usize, Vec<DetectedSpan>, [f32; 4])>>, String> =
                    std::thread::scope(|s| {
                        let run_loop = || -> Result<Vec<(usize, Vec<DetectedSpan>, [f32; 4])>, String> {
                            let mut local = Vec::new();
                            loop {
                                let idx = next_idx.fetch_add(1, Ordering::AcqRel);
                                if idx >= n_chunks {
                                    break;
                                }
                                if fail_fast && idx > earliest_hit.load(Ordering::Acquire).saturating_add(1) {
                                    break;
                                }
                                let (_, chunk) = windows[idx];
                                let c_enc = tokenizer.encode(chunk)?;
                                let (c_spans, c_rub) = Self::scan_window_with_session(
                                    session,
                                    transitions_t,
                                    start_transitions,
                                    end_transitions,
                                    num_tags,
                                    max_length,
                                    use_char_cnn,
                                    use_char_boundary,
                                    max_token_chars,
                                    chunk,
                                    &c_enc.ids,
                                    &c_enc.attention_mask,
                                    &c_enc.offsets,
                                )?;
                                if fail_fast && Self::is_chunk_hit(&c_spans, &c_rub) {
                                    earliest_hit.fetch_min(idx, Ordering::AcqRel);
                                }
                                local.push((idx, c_spans, c_rub));
                            }
                            Ok(local)
                        };

                        let mut handles = Vec::with_capacity(workers - 1);
                        for _ in 0..(workers - 1) {
                            handles.push(s.spawn(run_loop));
                        }
                        let main_res = run_loop();

                        let mut all_parts = Vec::with_capacity(workers);
                        let mut first_err: Option<String> = None;
                        match main_res {
                            Ok(part) => all_parts.push(part),
                            Err(e) => first_err = Some(e),
                        }
                        for h in handles {
                            match h.join() {
                                Ok(Ok(part)) => all_parts.push(part),
                                Ok(Err(e)) => {
                                    if first_err.is_none() {
                                        first_err = Some(e);
                                    }
                                }
                                Err(_) => {
                                    if first_err.is_none() {
                                        first_err = Some("Chunk worker thread panicked".to_string());
                                    }
                                }
                            }
                        }
                        match first_err {
                            Some(e) => Err(e),
                            None => Ok(all_parts),
                        }
                    });

                let mut ordered: Vec<Option<(Vec<DetectedSpan>, [f32; 4])>> =
                    (0..n_chunks).map(|_| None).collect();
                for part in worker_results? {
                    for (idx, sp, rub) in part {
                        ordered[idx] = Some((sp, rub));
                    }
                }
                ordered
            } else {
                let mut res: Vec<Option<(Vec<DetectedSpan>, [f32; 4])>> =
                    (0..n_chunks).map(|_| None).collect();
                for (idx, &(_, chunk)) in windows.iter().enumerate() {
                    if fail_fast && idx > earliest_hit.load(Ordering::Acquire).saturating_add(1) {
                        break;
                    }
                    let c_enc = self.tokenizer.encode(chunk)?;
                    let (c_spans, c_rub) = self.scan_single_window(
                        chunk,
                        &c_enc.ids,
                        &c_enc.attention_mask,
                        &c_enc.offsets,
                    )?;
                    if fail_fast && Self::is_chunk_hit(&c_spans, &c_rub) {
                        earliest_hit.fetch_min(idx, Ordering::AcqRel);
                    }
                    res[idx] = Some((c_spans, c_rub));
                }
                res
            };

            let final_hit = earliest_hit.load(Ordering::Acquire);
            let keep_limit = if fail_fast && final_hit < n_chunks {
                (final_hit + 2).min(n_chunks)
            } else {
                n_chunks
            };

            let mut all_spans = Vec::new();
            let mut agg = [0.0f32, 1.0f32, 0.0f32, 0.0f32];
            for idx in 0..keep_limit {
                let offset = windows[idx].0;
                let (c_spans, c_rub) = chunk_results[idx]
                    .as_ref()
                    .ok_or_else(|| format!("Missing chunk result at index {idx}"))?;
                for sp in c_spans {
                    let s = sp.start + offset;
                    let e = sp.end + offset;
                    all_spans.push(DetectedSpan {
                        start: s,
                        end: e,
                        label: sp.label.clone(),
                        text: text[s..e].to_string(),
                        confidence: sp.confidence,
                    });
                }
                agg[0] = agg[0].max(c_rub[0]);
                agg[1] = agg[1].min(c_rub[1]);
                agg[2] = agg[2].max(c_rub[2]);
                agg[3] = agg[3].max(c_rub[3]);
            }
            (all_spans, agg)
        };

        let merged = merge_overlapping_spans(
            raw_spans
                .into_iter()
                .filter(|s| s.confidence >= MIN_SPAN_CONFIDENCE)
                .collect(),
        );
        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        Ok((merged, rubric, elapsed_ms))
    }
}

fn merge_overlapping_spans(mut spans: Vec<DetectedSpan>) -> Vec<DetectedSpan> {
    if spans.is_empty() {
        return spans;
    }
    spans.sort_by(|a, b| {
        severity_rank(&b.label)
            .cmp(&severity_rank(&a.label))
            .then_with(|| {
                b.confidence
                    .partial_cmp(&a.confidence)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| (b.end - b.start).cmp(&(a.end - a.start)))
            .then_with(|| a.start.cmp(&b.start))
    });
    let mut kept: Vec<DetectedSpan> = Vec::new();
    for cand in spans {
        if cand.start >= cand.end {
            continue;
        }
        let overlaps = kept
            .iter()
            .any(|k| !(cand.end <= k.start || cand.start >= k.end));
        if !overlaps {
            kept.push(cand);
        }
    }
    kept.sort_by_key(|s| s.start);
    kept
}

fn apply_redaction(text: &str, spans: &[DetectedSpan]) -> String {
    let mut secret_to_token: HashMap<&str, String> = HashMap::new();
    let mut counters: HashMap<&str, usize> = HashMap::new();
    let mut placeholders: Vec<String> = Vec::with_capacity(spans.len());

    for sp in spans {
        let val = &text[sp.start..sp.end];
        if let Some(existing) = secret_to_token.get(val) {
            placeholders.push(existing.clone());
        } else {
            let cnt = counters.entry(sp.label.as_str()).or_insert(0);
            *cnt += 1;
            let tok = format!("<REDACTED_{}_{}>", sp.label, *cnt);
            secret_to_token.insert(val, tok.clone());
            placeholders.push(tok);
        }
    }

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for (sp, ph) in spans.iter().zip(placeholders.iter()) {
        out.push_str(&text[cursor..sp.start]);
        out.push_str(ph);
        cursor = sp.end;
    }
    out.push_str(&text[cursor..]);
    out
}

fn build_findings(text: &str, spans: &[DetectedSpan]) -> Vec<AuditFinding> {
    // Spans are sorted by `start` and non-overlapping, so track char offsets incrementally in O(N).
    let mut findings = Vec::with_capacity(spans.len());
    let mut prev_byte = 0usize;
    let mut prev_char = 0usize;
    for s in spans {
        let start_char = if s.start >= prev_byte {
            prev_char + text[prev_byte..s.start].chars().count()
        } else {
            text[..s.start].chars().count()
        };
        let end_char = start_char + text[s.start..s.end].chars().count();
        prev_byte = s.end;
        prev_char = end_char;

        findings.push(AuditFinding {
            label: s.label.clone(),
            severity: severity_str(&s.label).to_string(),
            start: start_char,
            end: end_char,
            confidence: ((s.confidence as f64) * 10000.0).round() / 10000.0,
            source: "onnx_crf".to_string(),
            encoding: "raw".to_string(),
            secret_sha256_prefix: sha256_prefix16(&s.text),
        });
    }
    findings
}

fn collect_inputs(cli: &Cli) -> Result<Vec<(String, String)>, i32> {
    if let Some(ref t) = cli.text {
        return Ok(vec![("<arg>".to_string(), t.clone())]);
    }
    if !cli.files.is_empty() {
        let mut items = Vec::with_capacity(cli.files.len());
        for f in &cli.files {
            if !f.is_file() {
                eprintln!("[lacuna] Error: file not found: {}", f.display());
                return Err(2);
            }
            let raw = fs::read(f).map_err(|e| {
                eprintln!("[lacuna] Error reading {}: {e}", f.display());
                2
            })?;
            items.push((
                f.display().to_string(),
                String::from_utf8_lossy(&raw).into_owned(),
            ));
        }
        return Ok(items);
    }
    if !io::stdin().is_terminal() {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf).map_err(|e| {
            eprintln!("[lacuna] Error reading stdin: {e}");
            2
        })?;
        return Ok(vec![(
            "<stdin>".to_string(),
            String::from_utf8_lossy(&buf).into_owned(),
        )]);
    }
    eprintln!("Usage: echo '...' | lacuna [--redact]  (or pass file path(s) / --text)");
    Err(2)
}

fn run_serve_loop(engine: &RustOnnxCrfEngine) -> i32 {
    use std::io::BufRead;

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    let ready = ServeReady {
        ready: true,
        version: env!("CARGO_PKG_VERSION"),
    };
    if writeln!(out, "{}", serde_json::to_string(&ready).unwrap_or_default()).is_err()
        || out.flush().is_err()
    {
        return 0;
    }

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: ServeRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err_resp = ServeError {
                    id: serde_json::Value::Null,
                    error: format!("invalid JSON request: {e}"),
                };
                let _ = writeln!(out, "{}", serde_json::to_string(&err_resp).unwrap_or_default());
                let _ = out.flush();
                continue;
            }
        };

        let is_block = matches!(req.mode.as_deref(), Some("block"));
        let resp_json = match engine.scan(&req.text, is_block, req.context.as_deref()) {
            Ok((spans, rubric, latency_ms)) => {
                let has_secret = !spans.is_empty() || rubric[0] >= MIN_REAL_SECRET_PROB;
                let findings = build_findings(&req.text, &spans);
                let redaction_count = spans.len();
                let resp = if is_block && has_secret {
                    let mut labels: BTreeSet<String> =
                        findings.iter().map(|f| f.label.clone()).collect();
                    if labels.is_empty() {
                        labels.insert("CONTEXTUAL_SECRET".to_string());
                    }
                    let labels_vec: Vec<String> = labels.into_iter().collect();
                    ServeResponse {
                        id: req.id,
                        action: "block".to_string(),
                        blocked_reason: Some(format!(
                            "Blocked sensitive content: {}",
                            labels_vec.join(", ")
                        )),
                        sanitized_text: String::new(),
                        latency_ms,
                        findings,
                        redaction_count,
                    }
                } else if has_secret {
                    ServeResponse {
                        id: req.id,
                        action: "redact".to_string(),
                        blocked_reason: None,
                        sanitized_text: apply_redaction(&req.text, &spans),
                        latency_ms,
                        findings,
                        redaction_count,
                    }
                } else {
                    ServeResponse {
                        id: req.id,
                        action: "allow".to_string(),
                        blocked_reason: None,
                        sanitized_text: req.text,
                        latency_ms,
                        findings,
                        redaction_count,
                    }
                };
                serde_json::to_string(&resp).unwrap_or_default()
            }
            Err(msg) => {
                let err_resp = ServeError {
                    id: req.id,
                    error: msg,
                };
                serde_json::to_string(&err_resp).unwrap_or_default()
            }
        };

        if writeln!(out, "{resp_json}").is_err() || out.flush().is_err() {
            break;
        }
    }
    0
}

fn main() {
    let cli = Cli::parse();

    if cli.serve {
        let model_dir = match resolve_model_dir(cli.checkpoint.as_deref()) {
            Ok(d) => d,
            Err(msg) => {
                eprintln!("[lacuna] {msg}");
                process::exit(2);
            }
        };
        let engine = match RustOnnxCrfEngine::load(&model_dir, cli.onnx_file.as_deref()) {
            Ok(e) => e,
            Err(msg) => {
                eprintln!("[lacuna] {msg}");
                process::exit(2);
            }
        };
        let code = run_serve_loop(&engine);
        std::mem::forget(engine);
        process::exit(code);
    }

    let inputs = match collect_inputs(&cli) {
        Ok(v) => v,
        Err(code) => process::exit(code),
    };

    let model_dir = match resolve_model_dir(cli.checkpoint.as_deref()) {
        Ok(d) => d,
        Err(msg) => {
            eprintln!("[lacuna] {msg}");
            process::exit(2);
        }
    };

    let engine = match RustOnnxCrfEngine::load(&model_dir, cli.onnx_file.as_deref()) {
        Ok(e) => e,
        Err(msg) => {
            eprintln!("[lacuna] {msg}");
            process::exit(2);
        }
    };

    let mut json_results: Vec<ResultJson> = Vec::new();
    let mut stdout = io::stdout().lock();

    for (source_name, content) in inputs {
        let (spans, rubric, latency_ms) =
            match engine.scan(&content, !cli.redact, cli.context.as_deref()) {
            Ok(v) => v,
            Err(msg) => {
                eprintln!("[lacuna] {msg}");
                process::exit(2);
            }
        };
        let has_secret = !spans.is_empty() || rubric[0] >= MIN_REAL_SECRET_PROB;
        let findings = build_findings(&content, &spans);

        // Default mode: fail-fast exit 1 on first detected secret!
        if !cli.redact && has_secret {
            let mut labels: BTreeSet<String> = findings.iter().map(|f| f.label.clone()).collect();
            if labels.is_empty() {
                labels.insert("CONTEXTUAL_SECRET".to_string());
            }
            let labels_vec: Vec<String> = labels.into_iter().collect();
            let hashes: Vec<String> = findings
                .iter()
                .map(|f| f.secret_sha256_prefix.clone())
                .collect();

            if cli.as_json {
                let payload = BlockJson {
                    source: &source_name,
                    action: "block",
                    blocked_reason: format!("Blocked sensitive content: {}", labels_vec.join(", ")),
                    latency_ms,
                    redaction_count: spans.len(),
                    findings,
                };
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).unwrap_or_default()
                );
            } else {
                let hash_info = if hashes.is_empty() {
                    String::new()
                } else {
                    format!(" sha256={}", hashes.join(","))
                };
                eprintln!(
                    "[lacuna] BLOCKED ({}): detected {}{} ({:.1}ms)",
                    source_name,
                    labels_vec.join(", "),
                    hash_info,
                    latency_ms
                );
            }
            let _ = RUBRIC_FLAGS; // keep reference explicit
            process::exit(1);
        }

        if cli.as_json {
            let (action, sanitized) = if !has_secret {
                ("allow".to_string(), content)
            } else {
                ("redact".to_string(), apply_redaction(&content, &spans))
            };
            json_results.push(ResultJson {
                source: source_name,
                action,
                sanitized_text: sanitized,
                latency_ms,
                redaction_count: spans.len(),
                findings,
            });
        } else if !cli.quiet {
            if cli.redact && has_secret {
                let sanitized = apply_redaction(&content, &spans);
                let _ = stdout.write_all(sanitized.as_bytes());
                if content.ends_with('\n') && !sanitized.ends_with('\n') {
                    let _ = stdout.write_all(b"\n");
                }
            } else {
                let _ = stdout.write_all(content.as_bytes());
            }
        }
    }

    if cli.as_json {
        if json_results.len() == 1 {
            println!(
                "{}",
                serde_json::to_string_pretty(&json_results[0]).unwrap_or_default()
            );
        } else {
            println!(
                "{}",
                serde_json::to_string_pretty(&json_results).unwrap_or_default()
            );
        }
    }
    let _ = stdout.flush();
    // Skip tearing down the 140 MB ORT session & arena right before OS process exit (~30-75 ms saved).
    std::mem::forget(engine);
}
