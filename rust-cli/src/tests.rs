use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = env::temp_dir().join(format!("lacuna_rust_unit_{tag}_{}_{nanos}", process::id()));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn test_sha256_prefix16_and_severity_ranks() {
    assert_eq!(sha256_prefix16("hunter2"), "f52fbd32b2b3b86f");
    assert_eq!(sha256_prefix16("hunter2").len(), 16);
    assert_eq!(severity_str("PRIVATE_KEY_MATERIAL"), "critical");
    assert_eq!(severity_str("DB_CONNECTION_URI"), "critical");
    assert_eq!(severity_str("GENERIC_PASSWORD_SECRET"), "high");
    assert_eq!(severity_str("WEB_PII_SENSITIVE"), "medium");
    assert!(severity_rank("PRIVATE_KEY_MATERIAL") > severity_rank("GENERIC_PASSWORD_SECRET"));
    assert!(severity_rank("GENERIC_PASSWORD_SECRET") > severity_rank("WEB_PII_SENSITIVE"));
}

#[test]
fn test_normalize_and_strip_context_prefix_header_bleed() {
    assert_eq!(RustOnnxCrfEngine::normalize_context_prefix(None), None);
    assert_eq!(RustOnnxCrfEngine::normalize_context_prefix(Some("   \n  ")), None);
    assert_eq!(
        RustOnnxCrfEngine::normalize_context_prefix(Some("$ git rev-parse HEAD\nextra line")),
        Some("$ git rev-parse HEAD\n".to_string())
    );

    let long_ctx = format!("$ echo {}", "a".repeat(200));
    let norm = RustOnnxCrfEngine::normalize_context_prefix(Some(&long_ctx)).unwrap();
    assert!(norm.ends_with('\n'));
    assert!(norm.chars().count() <= MAX_CONTEXT_CHARS + 1);

    // Clean body shift when span sits strictly in body
    let prefix = "$ printenv API_KEY\n";
    let body = "VAL=SuperSecret99!\n";
    let raw = vec![DetectedSpan {
        start: prefix.len() + 4,
        end: prefix.len() + 18,
        label: "GENERIC_PASSWORD_SECRET".to_string(),
        text: "SuperSecret99!".to_string(),
        confidence: 0.95,
    }];
    let (shifted, rub) =
        RustOnnxCrfEngine::strip_context_prefix(body, prefix.len(), raw, [0.95, 0.01, 0.0, 0.0])
            .expect("body span should survive");
    assert_eq!(shifted.len(), 1);
    assert_eq!(shifted[0].start, 4);
    assert_eq!(shifted[0].end, 18);
    assert_eq!(shifted[0].text, "SuperSecret99!");
    assert!(rub[0] >= 0.95);

    // Header bleed: span overlapping prefix must return None (triggers bare-body fallback)
    let bleed = vec![DetectedSpan {
        start: 6,
        end: 15,
        label: "GENERIC_PASSWORD_SECRET".to_string(),
        text: "secret_hdr".to_string(),
        confidence: 0.95,
    }];
    assert!(
        RustOnnxCrfEngine::strip_context_prefix(body, prefix.len(), bleed, [0.95, 0.01, 0.0, 0.0])
            .is_none()
    );

    // 0-span high rubric without confident body spans -> None (prevents header rubric bleed)
    assert!(
        RustOnnxCrfEngine::strip_context_prefix(body, prefix.len(), vec![], [0.85, 0.05, 0.0, 0.0])
            .is_none()
    );
}

#[test]
fn test_is_chunk_hit_respects_zero_span_rubric_threshold() {
    // 0 spans + 0.68 rubric -> false (below MIN_RUBRIC_ONLY_PROB = 0.75)
    assert!(!RustOnnxCrfEngine::is_chunk_hit(&[], &[0.68, 0.2, 0.0, 0.0]));
    // 0 spans + 0.78 rubric -> true
    assert!(RustOnnxCrfEngine::is_chunk_hit(&[], &[0.78, 0.1, 0.0, 0.0]));
    // Localized confident span + 0.50 rubric -> true
    let sp = DetectedSpan {
        start: 0,
        end: 7,
        label: "GENERIC_PASSWORD_SECRET".to_string(),
        text: "hunter2".to_string(),
        confidence: 0.90,
    };
    assert!(RustOnnxCrfEngine::is_chunk_hit(&[sp], &[0.50, 0.1, 0.0, 0.0]));
}

#[test]
fn test_merge_overlapping_spans_prefers_severity_then_confidence() {
    let spans = vec![
        DetectedSpan {
            start: 10,
            end: 25,
            label: "GENERIC_PASSWORD_SECRET".to_string(),
            text: "a".repeat(15),
            confidence: 0.99,
        },
        DetectedSpan {
            start: 10,
            end: 30,
            label: "DB_CONNECTION_URI".to_string(),
            text: "b".repeat(20),
            confidence: 0.85,
        },
        DetectedSpan {
            start: 40,
            end: 50,
            label: "AI_API_KEY".to_string(),
            text: "c".repeat(10),
            confidence: 0.91,
        },
    ];
    let merged = merge_overlapping_spans(spans);
    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0].label, "DB_CONNECTION_URI");
    assert_eq!(merged[1].label, "AI_API_KEY");
}

#[test]
fn test_apply_redaction_and_utf8_char_offset_findings() {
    let text = "🔐 パスワード=hunter2 と hunter2 と secret9";
    let s1 = text.find("hunter2").unwrap();
    let s2 = text[s1 + 7..].find("hunter2").unwrap() + s1 + 7;
    let s3 = text.find("secret9").unwrap();
    let spans = vec![
        DetectedSpan {
            start: s1,
            end: s1 + 7,
            label: "GENERIC_PASSWORD_SECRET".to_string(),
            text: "hunter2".to_string(),
            confidence: 0.95,
        },
        DetectedSpan {
            start: s2,
            end: s2 + 7,
            label: "GENERIC_PASSWORD_SECRET".to_string(),
            text: "hunter2".to_string(),
            confidence: 0.94,
        },
        DetectedSpan {
            start: s3,
            end: s3 + 7,
            label: "GENERIC_PASSWORD_SECRET".to_string(),
            text: "secret9".to_string(),
            confidence: 0.92,
        },
    ];
    // Duplicate secret value must reuse placeholder #1; distinct secret gets #2
    let redacted = apply_redaction(text, &spans);
    assert_eq!(
        redacted,
        "🔐 パスワード=<REDACTED_GENERIC_PASSWORD_SECRET_1> と <REDACTED_GENERIC_PASSWORD_SECRET_1> と <REDACTED_GENERIC_PASSWORD_SECRET_2>"
    );
    // Findings must emit Unicode scalar char offsets (not UTF-8 byte offsets)
    let findings = build_findings(text, &spans);
    assert_eq!(findings.len(), 3);
    let chars: Vec<char> = text.chars().collect();
    let slice0: String = chars[findings[0].start..findings[0].end].iter().collect();
    let slice2: String = chars[findings[2].start..findings[2].end].iter().collect();
    assert_eq!(slice0, "hunter2");
    assert_eq!(slice2, "secret9");
    assert_eq!(findings[0].secret_sha256_prefix, sha256_prefix16("hunter2"));
}

#[test]
fn test_iter_sliding_windows_covers_full_multibyte_text_with_overlap() {
    let mut text = String::new();
    for i in 0..40 {
        text.push_str(&format!("line {i:02}: 鍵チェック sha={:040x}\n", i));
    }
    let wins = RustOnnxCrfEngine::iter_sliding_windows(&text);
    assert!(wins.len() >= 3);
    assert_eq!(wins[0].0, 0);
    let last = wins.last().unwrap();
    assert_eq!(last.0 + last.1.len(), text.len());
    for (idx, &(off, slice)) in wins.iter().enumerate() {
        assert!(text.is_char_boundary(off));
        assert!(text.is_char_boundary(off + slice.len()));
        assert_eq!(&text[off..off + slice.len()], slice);
        if idx > 0 {
            let (prev_off, prev_slice) = wins[idx - 1];
            assert!(off < prev_off + prev_slice.len(), "adjacent windows must overlap");
        }
    }
}

#[test]
fn test_viterbi_decode_and_byte_boundary_trim() {
    // Minimal 3-tag CRF: 0=O, 1=B-CLOUD_KEY, 2=I-CLOUD_KEY
    let c = 3usize;
    let transitions_t = vec![0.0f32; c * c];
    let start_t = vec![0.0f32; c];
    let end_t = vec![0.0f32; c];
    // 3 tokens: "key=" (O), "\"SECRET\"," (B-CLOUD_KEY), "ok" (O)
    let text = "key=\"SECRET\", ok";
    let offsets = vec![(0, 4), (4, 13), (14, 16)];
    let emissions = vec![
        5.0, -5.0, -5.0, // tok 0 -> O
        -5.0, 6.0, -5.0, // tok 1 -> B-CLOUD_KEY
        5.0, -5.0, -5.0, // tok 2 -> O
    ];
    let tags = RustOnnxCrfEngine::viterbi_decode_with(
        &transitions_t,
        &start_t,
        &end_t,
        c,
        &emissions,
        3,
    );
    assert_eq!(tags, vec![0, 1, 0]);

    // Byte-boundary logits for tok 1 ("\"SECRET\"," = 9 bytes): bytes 1..7 positive, quotes & comma negative
    let max_c = 16usize;
    let mut cl = vec![-4.0f32; 3 * max_c];
    for b in 1..7 {
        cl[max_c + b] = 5.0;
    }
    let spans = RustOnnxCrfEngine::tags_to_spans_with(c, max_c, text, &tags, &emissions, &offsets, &cl);
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].label, "CLOUD_KEY");
    assert_eq!(spans[0].text, "SECRET");
    assert_eq!((spans[0].start, spans[0].end), (5, 11));
}

#[test]
fn test_file_fingerprint16_detects_interior_edits_and_prune_cache_dir() {
    let dir = unique_tmp_dir("fp_prune");
    let p = dir.join("blob.bin");
    let mut data = vec![b'A'; 400_000];
    fs::write(&p, &data).unwrap();
    let fp1 = file_fingerprint16(&p).unwrap();
    assert_eq!(fp1.len(), 16);

    // Mutate interior probe window (4/9ths into file, outside first/last 64 KB) -> fingerprint MUST change!
    let interior = (data.len() * 4) / 9 + 100;
    data[interior] = b'Z';
    fs::write(&p, &data).unwrap();
    let fp2 = file_fingerprint16(&p).unwrap();
    assert_ne!(fp1, fp2);

    // Prune cache dir keeping 2 newest .ort files
    for idx in 0..5 {
        let f = dir.join(format!("entry_{idx}.ort"));
        fs::write(&f, format!("payload-{idx}")).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(12));
    }
    prune_cache_dir(&dir, "entry_", ".ort", 2);
    let remaining: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".ort"))
        .collect();
    assert_eq!(remaining.len(), 2);
    let _ = fs::remove_dir_all(&dir);
}
