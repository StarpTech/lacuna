use serde_json::Value;
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::env;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

/// Zero-copy read-only memory mapping of a file (lives for process lifetime).
/// Falls back to heap-allocated `fs::read` on non-64-bit Unix or non-Unix platforms.
pub fn mmap_file_static(path: &Path) -> Result<&'static [u8], String> {
    #[cfg(all(unix, target_pointer_width = "64"))]
    {
        use std::ffi::{c_int, c_void};
        use std::os::unix::io::AsRawFd;

        extern "C" {
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: i64,
            ) -> *mut c_void;
        }
        const PROT_READ: c_int = 1;
        const MAP_PRIVATE: c_int = 2;

        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = f
            .metadata()
            .map_err(|e| format!("metadata {}: {e}", path.display()))?
            .len() as usize;
        if len == 0 {
            return Err(format!("Empty file: {}", path.display()));
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        let map_failed = !0usize as *mut c_void;
        if ptr != map_failed && !ptr.is_null() {
            // `f` can be closed immediately after `mmap` succeeds on POSIX; mapping persists.
            let slice = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
            return Ok(slice);
        }
    }
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.is_empty() {
        return Err(format!("Empty file: {}", path.display()));
    }
    Ok(Box::leak(bytes.into_boxed_slice()))
}

/// Remove oldest derived cache files matching `(prefix, suffix)` beyond `keep` newest.
pub fn prune_cache_dir(dir: &Path, prefix: &str, suffix: &str, keep: usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut matched: Vec<(SystemTime, PathBuf)> = Vec::new();
    for ent in entries.flatten() {
        let p = ent.path();
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.contains(".tmp.") || !name.starts_with(prefix) || !name.ends_with(suffix) {
            continue;
        }
        let mtime = ent
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(UNIX_EPOCH);
        matched.push((mtime, p));
    }
    if matched.len() <= keep {
        return;
    }
    matched.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, old_path) in matched.into_iter().skip(keep) {
        let _ = fs::remove_file(old_path);
    }
}

const LTOK_MAGIC: &[u8; 4] = b"LTOK";
const LTOK_VERSION: u32 = 1;
const HEADER_SIZE: usize = 64;
const FIB32: u32 = 0x9E37_79B1;
const FIB64: u64 = 0x9E37_79B9_7F4A_7C15;

pub fn runtime_cache_dir() -> Option<PathBuf> {
    if let Ok(v) = env::var("LACUNA_NO_CACHE") {
        let lower = v.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "1" | "true" | "yes") {
            return None;
        }
    }
    let dir = if let Ok(v) = env::var("LACUNA_CACHE_DIR") {
        let t = v.trim();
        if !t.is_empty() {
            PathBuf::from(t)
        } else {
            default_runtime_cache_dir()?
        }
    } else {
        default_runtime_cache_dir()?
    };
    fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

fn default_runtime_cache_dir() -> Option<PathBuf> {
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        let t = xdg.trim();
        if !t.is_empty() {
            return Some(PathBuf::from(t).join("lacuna").join("runtime_cache"));
        }
    }
    env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".cache").join("lacuna").join("runtime_cache"))
}

pub fn file_fingerprint16(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let size = f
        .metadata()
        .map_err(|e| format!("metadata {}: {e}", path.display()))?
        .len();
    let mut hasher = Sha256::new();
    hasher.update(size.to_le_bytes());

    let chunk_size: usize = 65536;
    let probe_size: usize = 8192;
    let mut buf = vec![0u8; chunk_size];
    let n1 = read_up_to(&mut f, &mut buf).map_err(|e| format!("read head: {e}"))?;
    hasher.update(&buf[..n1]);

    if size > (chunk_size as u64) * 2 {
        let mut pbuf = vec![0u8; probe_size];
        for k in 1u64..=8u64 {
            let pos = (size * k) / 9;
            if pos + (probe_size as u64) <= size {
                f.seek(SeekFrom::Start(pos))
                    .map_err(|e| format!("seek probe {k}: {e}"))?;
                let np = read_up_to(&mut f, &mut pbuf).map_err(|e| format!("read probe {k}: {e}"))?;
                hasher.update(&pbuf[..np]);
            }
        }
    }

    if size > chunk_size as u64 {
        let seek_pos = (chunk_size as u64).max(size - chunk_size as u64);
        f.seek(SeekFrom::Start(seek_pos))
            .map_err(|e| format!("seek tail: {e}"))?;
        let n2 = read_up_to(&mut f, &mut buf).map_err(|e| format!("read tail: {e}"))?;
        hasher.update(&buf[..n2]);
    }

    let digest = hasher.finalize();
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        out.push_str(&format!("{:02x}", b));
    }
    Ok(out)
}

fn read_up_to(f: &mut File, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0usize;
    while total < buf.len() {
        match f.read(&mut buf[total..])? {
            0 => break,
            n => total += n,
        }
    }
    Ok(total)
}

#[inline]
fn read_u32(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[inline]
fn read_u64(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        data[off],
        data[off + 1],
        data[off + 2],
        data[off + 3],
        data[off + 4],
        data[off + 5],
        data[off + 6],
        data[off + 7],
    ])
}

#[inline]
fn read_u16(data: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([data[off], data[off + 1]])
}

fn pow2_bits(count: usize, min_bits: u32) -> u32 {
    let mut bits = min_bits;
    while (1usize << bits) * 3 < count * 5 {
        bits += 1;
    }
    bits
}

struct AddedEntry {
    bytes: Vec<u8>,
    id: u32,
    lstrip: bool,
}

pub struct FastEncoding {
    pub ids: Vec<u32>,
    pub attention_mask: Vec<u32>,
    pub offsets: Vec<(usize, usize)>,
}

pub struct FastBpeTokenizer {
    data: &'static [u8],
    bos_id: u32,
    eos_id: u32,
    unk_id: u32,
    meta_ch: char,
    byte_fallback: bool,
    fuse_unk: bool,
    pub max_token_bytes: usize,
    byte_tokens: [u32; 256],
    c_off: usize,
    c_mask: usize,
    c_shift: u32,
    m_off: usize,
    m_mask: usize,
    m_shift: u32,
    added_present: [bool; 256],
    added_by_first: Vec<(u8, Vec<AddedEntry>)>,
}

#[derive(Copy, Clone, Eq, PartialEq)]
struct MergeCand {
    rank: u32,
    pos: usize,
    a: u32,
    b: u32,
    mid: u32,
}

impl Ord for MergeCand {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap: smallest rank first, then leftmost pos
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.pos.cmp(&self.pos))
    }
}

impl PartialOrd for MergeCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl FastBpeTokenizer {
    fn from_bytes(data: &'static [u8], expected_src_size: Option<u64>) -> Result<Self, String> {
        if data.len() < HEADER_SIZE + 1024 {
            return Err("Truncated LTOK cache".to_string());
        }
        if &data[0..4] != LTOK_MAGIC {
            return Err("Invalid LTOK magic".to_string());
        }
        let ver = read_u32(&data, 4);
        if ver != LTOK_VERSION {
            return Err(format!("Unsupported LTOK version {ver}"));
        }
        let src_size = read_u64(&data, 8);
        if let Some(exp) = expected_src_size {
            if src_size != exp {
                return Err("Stale LTOK cache size".to_string());
            }
        }
        let bos_id = read_u32(&data, 24);
        let eos_id = read_u32(&data, 28);
        let unk_id = read_u32(&data, 32);
        let meta_cp = read_u32(&data, 36);
        let meta_ch = char::from_u32(meta_cp).ok_or_else(|| "Invalid metaspace codepoint".to_string())?;
        let c_bits = read_u32(&data, 40);
        let m_bits = read_u32(&data, 44);
        let num_added = read_u32(&data, 48) as usize;
        let flags = read_u32(&data, 52);
        let _max_tok_chars = read_u32(&data, 56);
        let max_tok_bytes = read_u32(&data, 60) as usize;

        if c_bits == 0 || c_bits > 24 || m_bits == 0 || m_bits > 26 {
            return Err("Invalid LTOK table bit widths".to_string());
        }

        let mut off = HEADER_SIZE;
        let mut byte_tokens = [u32::MAX; 256];
        for (i, slot) in byte_tokens.iter_mut().enumerate() {
            *slot = read_u32(&data, off + i * 4);
        }
        off += 1024;

        let c_cap = 1usize << c_bits;
        let c_off = off;
        off = off
            .checked_add(c_cap * 8)
            .ok_or_else(|| "LTOK char table overflow".to_string())?;

        let m_cap = 1usize << m_bits;
        let m_off = off;
        off = off
            .checked_add(m_cap * 16)
            .ok_or_else(|| "LTOK merge table overflow".to_string())?;

        if data.len() < off {
            return Err("Truncated LTOK tables".to_string());
        }

        let mut grouped: HashMap<u8, Vec<AddedEntry>> = HashMap::new();
        let mut added_present = [false; 256];
        for _ in 0..num_added {
            if off + 8 > data.len() {
                return Err("Truncated LTOK added_tokens".to_string());
            }
            let id = read_u32(&data, off);
            let aflags = data[off + 4];
            let blen = read_u16(&data, off + 5) as usize;
            off += 8;
            if blen == 0 || off + blen > data.len() {
                return Err("Truncated LTOK added_token bytes".to_string());
            }
            let bytes = data[off..off + blen].to_vec();
            off += blen;
            let first = bytes[0];
            added_present[first as usize] = true;
            grouped.entry(first).or_default().push(AddedEntry {
                bytes,
                id,
                lstrip: (aflags & 1) != 0,
            });
        }
        let mut added_by_first: Vec<(u8, Vec<AddedEntry>)> = grouped.into_iter().collect();
        for (_, list) in &mut added_by_first {
            list.sort_by(|a, b| b.bytes.len().cmp(&a.bytes.len()));
        }

        Ok(Self {
            data,
            bos_id,
            eos_id,
            unk_id,
            meta_ch,
            byte_fallback: (flags & 1) != 0,
            fuse_unk: (flags & 2) != 0,
            max_token_bytes: max_tok_bytes.max(1),
            byte_tokens,
            c_off,
            c_mask: c_cap - 1,
            c_shift: 32 - c_bits,
            m_off,
            m_mask: m_cap - 1,
            m_shift: 64 - m_bits,
            added_present,
            added_by_first,
        })
    }

    #[inline]
    fn lookup_char(&self, ch: char) -> Option<u32> {
        let key = (ch as u32).wrapping_add(1);
        let mut slot = (key.wrapping_mul(FIB32) >> self.c_shift) as usize;
        loop {
            let off = self.c_off + slot * 8;
            let k2 = read_u32(&self.data, off);
            if k2 == 0 {
                return None;
            }
            if k2 == key {
                return Some(read_u32(&self.data, off + 4));
            }
            slot = (slot + 1) & self.c_mask;
        }
    }

    #[inline]
    fn lookup_merge(&self, ia: u32, ib: u32) -> Option<(u32, u32)> {
        let key = (((ia as u64) << 32) | (ib as u64)).wrapping_add(1);
        let mixed = (key ^ (key >> 32)).wrapping_mul(FIB64);
        let mut slot = (mixed >> self.m_shift) as usize;
        loop {
            let off = self.m_off + slot * 16;
            let k2 = read_u64(&self.data, off);
            if k2 == 0 {
                return None;
            }
            if k2 == key {
                return Some((read_u32(&self.data, off + 8), read_u32(&self.data, off + 12)));
            }
            slot = (slot + 1) & self.m_mask;
        }
    }

    fn bpe_piece(
        &self,
        ids: &mut Vec<u32>,
        starts: &mut Vec<usize>,
        ends: &mut Vec<usize>,
        out_ids: &mut Vec<u32>,
        out_offsets: &mut Vec<(usize, usize)>,
    ) {
        let n = ids.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            out_ids.push(ids[0]);
            out_offsets.push((starts[0], ends[0]));
            return;
        }
        if n <= 24 {
            let mut len = n;
            while len >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_pos = usize::MAX;
                let mut best_mid = 0u32;
                for i in 0..len - 1 {
                    if let Some((r, m)) = self.lookup_merge(ids[i], ids[i + 1]) {
                        if r < best_rank {
                            best_rank = r;
                            best_pos = i;
                            best_mid = m;
                        }
                    }
                }
                if best_pos == usize::MAX {
                    break;
                }
                ids[best_pos] = best_mid;
                ends[best_pos] = ends[best_pos + 1];
                ids.remove(best_pos + 1);
                starts.remove(best_pos + 1);
                ends.remove(best_pos + 1);
                len -= 1;
            }
            for i in 0..len {
                out_ids.push(ids[i]);
                out_offsets.push((starts[i], ends[i]));
            }
            return;
        }

        // O(L log L) min-heap + doubly-linked list for arbitrarily long unspaced words
        let mut prev_i: Vec<usize> = (0..n).map(|i| if i == 0 { usize::MAX } else { i - 1 }).collect();
        let mut next_i: Vec<usize> = (0..n).map(|i| if i + 1 == n { usize::MAX } else { i + 1 }).collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<MergeCand> = BinaryHeap::with_capacity(n);

        for i in 0..n - 1 {
            if let Some((rank, mid)) = self.lookup_merge(ids[i], ids[i + 1]) {
                heap.push(MergeCand {
                    rank,
                    pos: i,
                    a: ids[i],
                    b: ids[i + 1],
                    mid,
                });
            }
        }

        while let Some(c) = heap.pop() {
            let i = c.pos;
            if !alive[i] {
                continue;
            }
            let j = next_i[i];
            if j == usize::MAX || !alive[j] || ids[i] != c.a || ids[j] != c.b {
                continue;
            }
            ids[i] = c.mid;
            ends[i] = ends[j];
            alive[j] = false;
            let nj = next_i[j];
            next_i[i] = nj;
            if nj != usize::MAX {
                prev_i[nj] = i;
                if let Some((rank, mid)) = self.lookup_merge(c.mid, ids[nj]) {
                    heap.push(MergeCand {
                        rank,
                        pos: i,
                        a: c.mid,
                        b: ids[nj],
                        mid,
                    });
                }
            }
            let pi = prev_i[i];
            if pi != usize::MAX {
                if let Some((rank, mid)) = self.lookup_merge(ids[pi], c.mid) {
                    heap.push(MergeCand {
                        rank,
                        pos: pi,
                        a: ids[pi],
                        b: c.mid,
                        mid,
                    });
                }
            }
        }

        let mut cur = 0usize;
        while cur != usize::MAX {
            out_ids.push(ids[cur]);
            out_offsets.push((starts[cur], ends[cur]));
            cur = next_i[cur];
        }
    }

    fn encode_segment(
        &self,
        text: &str,
        seg_start: usize,
        seg_end: usize,
        out_ids: &mut Vec<u32>,
        out_offsets: &mut Vec<(usize, usize)>,
        p_ids: &mut Vec<u32>,
        p_starts: &mut Vec<usize>,
        p_ends: &mut Vec<usize>,
    ) {
        let seg = &text[seg_start..seg_end];
        if seg.is_empty() {
            return;
        }
        let meta_id = match self.lookup_char(self.meta_ch) {
            Some(id) => id,
            None => self.unk_id,
        };

        let mut chars = seg.char_indices().peekable();
        let first_ch = match chars.peek() {
            Some(&(_, c)) => c,
            None => return,
        };

        p_ids.clear();
        p_starts.clear();
        p_ends.clear();

        // Metaspace(prepend_scheme="always"): prepend ▁ unless normalized slice already starts with ▁
        if first_ch != ' ' && first_ch != self.meta_ch {
            let first_end = seg_start + first_ch.len_utf8();
            p_ids.push(meta_id);
            p_starts.push(seg_start);
            p_ends.push(first_end);
        }

        for (rel_off, ch) in chars {
            let abs_start = seg_start + rel_off;
            let abs_end = abs_start + ch.len_utf8();
            if ch == ' ' || ch == self.meta_ch {
                // Split BEFORE every ▁ (keeping ▁ attached to the start of the new piece)
                if !p_ids.is_empty() {
                    self.bpe_piece(p_ids, p_starts, p_ends, out_ids, out_offsets);
                    p_ids.clear();
                    p_starts.clear();
                    p_ends.clear();
                }
                p_ids.push(meta_id);
                p_starts.push(abs_start);
                p_ends.push(abs_end);
            } else if let Some(tid) = self.lookup_char(ch) {
                p_ids.push(tid);
                p_starts.push(abs_start);
                p_ends.push(abs_end);
            } else if self.byte_fallback {
                let mut utf8 = [0u8; 4];
                let slice = ch.encode_utf8(&mut utf8);
                for &b in slice.as_bytes() {
                    let bt = self.byte_tokens[b as usize];
                    if bt != u32::MAX {
                        p_ids.push(bt);
                        p_starts.push(abs_start);
                        p_ends.push(abs_end);
                    } else if self.fuse_unk && p_ids.last() == Some(&self.unk_id) {
                        if let Some(last_e) = p_ends.last_mut() {
                            *last_e = abs_end;
                        }
                    } else {
                        p_ids.push(self.unk_id);
                        p_starts.push(abs_start);
                        p_ends.push(abs_end);
                    }
                }
            } else if self.fuse_unk && p_ids.last() == Some(&self.unk_id) {
                if let Some(last_e) = p_ends.last_mut() {
                    *last_e = abs_end;
                }
            } else {
                p_ids.push(self.unk_id);
                p_starts.push(abs_start);
                p_ends.push(abs_end);
            }
        }
        if !p_ids.is_empty() {
            self.bpe_piece(p_ids, p_starts, p_ends, out_ids, out_offsets);
        }
    }

    pub fn encode(&self, text: &str) -> FastEncoding {
        let est = (text.len() / 3).max(8) + 4;
        let mut ids = Vec::with_capacity(est);
        let mut offsets = Vec::with_capacity(est);
        let mut p_ids = Vec::with_capacity(32);
        let mut p_starts = Vec::with_capacity(32);
        let mut p_ends = Vec::with_capacity(32);

        ids.push(self.bos_id);
        offsets.push((0, 0));

        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut seg_start = 0usize;
        let mut i = 0usize;

        while i < n {
            let b = bytes[i];
            if self.added_present[b as usize] {
                if let Some((_, list)) = self.added_by_first.iter().find(|(k, _)| *k == b) {
                    let mut matched: Option<(u32, bool, usize)> = None;
                    for entry in list {
                        let plen = entry.bytes.len();
                        if i + plen <= n && &bytes[i..i + plen] == entry.bytes.as_slice() {
                            matched = Some((entry.id, entry.lstrip, plen));
                            break;
                        }
                    }
                    if let Some((tid, lstrip, plen)) = matched {
                        let mut m_start = i;
                        let m_end = i + plen;
                        if lstrip {
                            while m_start > seg_start {
                                if let Some(ch) = text[seg_start..m_start].chars().next_back() {
                                    if ch.is_whitespace() {
                                        m_start -= ch.len_utf8();
                                        continue;
                                    }
                                }
                                break;
                            }
                        }
                        if m_start > seg_start {
                            self.encode_segment(
                                text,
                                seg_start,
                                m_start,
                                &mut ids,
                                &mut offsets,
                                &mut p_ids,
                                &mut p_starts,
                                &mut p_ends,
                            );
                        }
                        ids.push(tid);
                        offsets.push((m_start, m_end));
                        i = m_end;
                        seg_start = m_end;
                        continue;
                    }
                }
            }
            i += 1;
        }

        if seg_start < n {
            self.encode_segment(
                text,
                seg_start,
                n,
                &mut ids,
                &mut offsets,
                &mut p_ids,
                &mut p_starts,
                &mut p_ends,
            );
        }

        ids.push(self.eos_id);
        offsets.push((0, 0));
        let attention_mask = vec![1u32; ids.len()];
        FastEncoding {
            ids,
            attention_mask,
            offsets,
        }
    }
}

fn build_ltok_cache(tok_path: &Path, out_path: &Path) -> Result<(), String> {
    let raw = fs::read_to_string(tok_path).map_err(|e| format!("read tokenizer.json: {e}"))?;
    let obj: Value = serde_json::from_str(&raw).map_err(|e| format!("parse tokenizer.json: {e}"))?;

    // Validate exact supported mmBERT BPE schema before compiling binary cache
    let norm = obj.get("normalizer").ok_or("missing normalizer")?;
    if norm.get("type").and_then(|v| v.as_str()) != Some("Replace") {
        return Err("unsupported normalizer".to_string());
    }
    if norm.get("pattern").and_then(|p| p.get("String")).and_then(|v| v.as_str()) != Some(" ") {
        return Err("unsupported normalizer pattern".to_string());
    }
    let meta_str = norm.get("content").and_then(|v| v.as_str()).ok_or("missing content")?;
    let mut meta_chars = meta_str.chars();
    let meta_ch = meta_chars.next().ok_or("empty metaspace")?;
    if meta_chars.next().is_some() {
        return Err("multi-char metaspace".to_string());
    }

    let pre = obj.get("pre_tokenizer").ok_or("missing pre_tokenizer")?;
    if pre.get("type").and_then(|v| v.as_str()) != Some("Metaspace")
        || pre.get("replacement").and_then(|v| v.as_str()) != Some(meta_str)
        || pre.get("prepend_scheme").and_then(|v| v.as_str()) != Some("always")
        || pre.get("split").and_then(|v| v.as_bool()) != Some(true)
    {
        return Err("unsupported pre_tokenizer".to_string());
    }

    let model = obj.get("model").ok_or("missing model")?;
    if model.get("type").and_then(|v| v.as_str()) != Some("BPE")
        || !model.get("dropout").map(|v| v.is_null()).unwrap_or(true)
        || !model.get("continuing_subword_prefix").map(|v| v.is_null()).unwrap_or(true)
        || !model.get("end_of_word_suffix").map(|v| v.is_null()).unwrap_or(true)
        || model.get("ignore_merges").and_then(|v| v.as_bool()).unwrap_or(false)
    {
        return Err("unsupported BPE model config".to_string());
    }
    let byte_fallback = model.get("byte_fallback").and_then(|v| v.as_bool()).unwrap_or(false);
    let fuse_unk = model.get("fuse_unk").and_then(|v| v.as_bool()).unwrap_or(false);

    let vocab_obj = model
        .get("vocab")
        .and_then(|v| v.as_object())
        .ok_or("missing vocab")?;
    let mut vocab: HashMap<&str, u32> = HashMap::with_capacity(vocab_obj.len());
    let mut max_tok_chars = 1u32;
    let mut max_tok_bytes = 1u32;
    let mut single_chars: Vec<(u32, u32)> = Vec::new();
    for (k, v) in vocab_obj {
        let tid = v.as_u64().ok_or("invalid vocab id")? as u32;
        vocab.insert(k.as_str(), tid);
        let blen = k.len() as u32;
        if blen > max_tok_bytes {
            max_tok_bytes = blen;
        }
        let mut chs = k.chars();
        if let Some(c0) = chs.next() {
            if chs.next().is_none() {
                single_chars.push((c0 as u32, tid));
            } else {
                let clen = (2 + chs.count()) as u32;
                if clen > max_tok_chars {
                    max_tok_chars = clen;
                }
            }
        }
    }

    let unk_tok = model
        .get("unk_token")
        .and_then(|v| v.as_str())
        .ok_or("missing unk_token")?;
    let unk_id = *vocab.get(unk_tok).ok_or("unk_token not in vocab")?;

    let post = obj.get("post_processor").ok_or("missing post_processor")?;
    if post.get("type").and_then(|v| v.as_str()) != Some("TemplateProcessing") {
        return Err("unsupported post_processor".to_string());
    }
    let single = post.get("single").and_then(|v| v.as_array()).ok_or("missing single")?;
    if single.len() != 3 {
        return Err("unsupported template length".to_string());
    }
    let bos_key = single[0]
        .get("SpecialToken")
        .and_then(|v| v.get("id"))
        .and_then(|v| v.as_str())
        .ok_or("missing bos")?;
    if single[1].get("Sequence").is_none() {
        return Err("missing sequence".to_string());
    }
    let eos_key = single[2]
        .get("SpecialToken")
        .and_then(|v| v.get("id"))
        .and_then(|v| v.as_str())
        .ok_or("missing eos")?;
    let specials = post
        .get("special_tokens")
        .and_then(|v| v.as_object())
        .ok_or("missing special_tokens")?;
    let bos_id = specials
        .get(bos_key)
        .and_then(|v| v.get("ids"))
        .and_then(|v| v.as_array())
        .and_then(|a| if a.len() == 1 { a[0].as_u64() } else { None })
        .ok_or("invalid bos id")? as u32;
    let eos_id = specials
        .get(eos_key)
        .and_then(|v| v.get("ids"))
        .and_then(|v| v.as_array())
        .and_then(|a| if a.len() == 1 { a[0].as_u64() } else { None })
        .ok_or("invalid eos id")? as u32;

    let added_arr = obj
        .get("added_tokens")
        .and_then(|v| v.as_array())
        .ok_or("missing added_tokens")?;
    let mut added_buf: Vec<u8> = Vec::with_capacity(added_arr.len() * 24);
    for a in added_arr {
        let content = a.get("content").and_then(|v| v.as_str()).ok_or("missing added content")?;
        if content.is_empty()
            || a.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false)
            || a.get("single_word").and_then(|v| v.as_bool()).unwrap_or(false)
            || a.get("rstrip").and_then(|v| v.as_bool()).unwrap_or(false)
            || content.len() > u16::MAX as usize
        {
            return Err("unsupported added_token flags".to_string());
        }
        let tid = a.get("id").and_then(|v| v.as_u64()).ok_or("invalid added id")? as u32;
        let aflags = (if a.get("lstrip").and_then(|v| v.as_bool()).unwrap_or(false) { 1u8 } else { 0 })
            | (if a.get("special").and_then(|v| v.as_bool()).unwrap_or(false) { 8u8 } else { 0 });
        added_buf.extend_from_slice(&tid.to_le_bytes());
        added_buf.push(aflags);
        added_buf.extend_from_slice(&(content.len() as u16).to_le_bytes());
        added_buf.push(0u8);
        added_buf.extend_from_slice(content.as_bytes());
    }

    let mut byte_tokens = [u32::MAX; 256];
    for b in 0..256usize {
        let key = format!("<0x{b:02X}>");
        if let Some(&tid) = vocab.get(key.as_str()) {
            byte_tokens[b] = tid;
        }
    }

    let c_bits = pow2_bits(single_chars.len(), 12);
    let c_cap = 1usize << c_bits;
    let c_mask = c_cap - 1;
    let c_shift = 32 - c_bits;
    let mut c_buf = vec![0u8; c_cap * 8];
    for (cp, tid) in single_chars {
        let key = cp.wrapping_add(1);
        let mut slot = (key.wrapping_mul(FIB32) >> c_shift) as usize;
        while read_u32(&c_buf, slot * 8) != 0 {
            slot = (slot + 1) & c_mask;
        }
        let off = slot * 8;
        c_buf[off..off + 4].copy_from_slice(&key.to_le_bytes());
        c_buf[off + 4..off + 8].copy_from_slice(&tid.to_le_bytes());
    }

    let merges_arr = model
        .get("merges")
        .and_then(|v| v.as_array())
        .ok_or("missing merges")?;
    let m_bits = pow2_bits(merges_arr.len(), 12);
    let m_cap = 1usize << m_bits;
    let m_mask = m_cap - 1;
    let m_shift = 64 - m_bits;
    let mut m_buf = vec![0u8; m_cap * 16];
    let mut concat_buf = String::with_capacity(64);
    for (rank, pair) in merges_arr.iter().enumerate() {
        let (a, b) = if let Some(arr) = pair.as_array() {
            if arr.len() != 2 {
                return Err("bad merge pair".to_string());
            }
            (
                arr[0].as_str().ok_or("bad merge a")?,
                arr[1].as_str().ok_or("bad merge b")?,
            )
        } else if let Some(s) = pair.as_str() {
            s.split_once(' ').ok_or("bad merge str")?
        } else {
            return Err("bad merge entry".to_string());
        };
        let (&ia, &ib) = match (vocab.get(a), vocab.get(b)) {
            (Some(x), Some(y)) => (x, y),
            _ => continue,
        };
        concat_buf.clear();
        concat_buf.push_str(a);
        concat_buf.push_str(b);
        let im = match vocab.get(concat_buf.as_str()) {
            Some(&x) => x,
            None => continue,
        };
        let key = (((ia as u64) << 32) | (ib as u64)).wrapping_add(1);
        let mut slot = ((key ^ (key >> 32)).wrapping_mul(FIB64) >> m_shift) as usize;
        while read_u64(&m_buf, slot * 16) != 0 {
            slot = (slot + 1) & m_mask;
        }
        let off = slot * 16;
        m_buf[off..off + 8].copy_from_slice(&key.to_le_bytes());
        m_buf[off + 8..off + 12].copy_from_slice(&(rank as u32).to_le_bytes());
        m_buf[off + 12..off + 16].copy_from_slice(&im.to_le_bytes());
    }

    let meta = fs::metadata(tok_path).map_err(|e| format!("metadata: {e}"))?;
    let src_size = meta.len();
    let src_mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let flags = (if byte_fallback { 1u32 } else { 0 }) | (if fuse_unk { 2u32 } else { 0 });

    let mut header = Vec::with_capacity(HEADER_SIZE);
    header.extend_from_slice(LTOK_MAGIC);
    header.extend_from_slice(&LTOK_VERSION.to_le_bytes());
    header.extend_from_slice(&src_size.to_le_bytes());
    header.extend_from_slice(&src_mtime.to_le_bytes());
    header.extend_from_slice(&bos_id.to_le_bytes());
    header.extend_from_slice(&eos_id.to_le_bytes());
    header.extend_from_slice(&unk_id.to_le_bytes());
    header.extend_from_slice(&(meta_ch as u32).to_le_bytes());
    header.extend_from_slice(&c_bits.to_le_bytes());
    header.extend_from_slice(&m_bits.to_le_bytes());
    header.extend_from_slice(&(added_arr.len() as u32).to_le_bytes());
    header.extend_from_slice(&flags.to_le_bytes());
    header.extend_from_slice(&max_tok_chars.to_le_bytes());
    header.extend_from_slice(&max_tok_bytes.to_le_bytes());
    debug_assert_eq!(header.len(), HEADER_SIZE);

    let tmp_path = out_path.with_file_name(format!(
        "{}.tmp.{}",
        out_path.file_name().and_then(|n| n.to_str()).unwrap_or("tok"),
        std::process::id()
    ));
    let mut f = File::create(&tmp_path).map_err(|e| format!("create tmp: {e}"))?;
    f.write_all(&header).map_err(|e| format!("write header: {e}"))?;
    for &bt in &byte_tokens {
        f.write_all(&bt.to_le_bytes()).map_err(|e| format!("write bytes: {e}"))?;
    }
    f.write_all(&c_buf).map_err(|e| format!("write c_buf: {e}"))?;
    f.write_all(&m_buf).map_err(|e| format!("write m_buf: {e}"))?;
    f.write_all(&added_buf).map_err(|e| format!("write added: {e}"))?;
    drop(f);
    fs::rename(&tmp_path, out_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("rename cache: {e}")
    })?;
    Ok(())
}

pub enum LacunaTokenizer {
    Fast(FastBpeTokenizer),
    Hf(Box<Tokenizer>),
}

impl LacunaTokenizer {
    pub fn load(tok_path: &Path) -> Result<Self, String> {
        if let Some(cache_dir) = runtime_cache_dir() {
            if let (Ok(fp), Ok(meta)) = (file_fingerprint16(tok_path), fs::metadata(tok_path)) {
                let src_size = meta.len();
                let bin_path = cache_dir.join(format!("tok_{fp}.v{LTOK_VERSION}.bin"));
                if bin_path.exists() {
                    if let Ok(bytes) = mmap_file_static(&bin_path) {
                        if let Ok(tok) = FastBpeTokenizer::from_bytes(bytes, Some(src_size)) {
                            return Ok(Self::Fast(tok));
                        }
                    }
                    let _ = fs::remove_file(&bin_path);
                }
                if build_ltok_cache(tok_path, &bin_path).is_ok() {
                    prune_cache_dir(&cache_dir, "tok_", ".bin", 4);
                    if let Ok(bytes) = mmap_file_static(&bin_path) {
                        if let Ok(tok) = FastBpeTokenizer::from_bytes(bytes, Some(src_size)) {
                            return Ok(Self::Fast(tok));
                        }
                    }
                    let _ = fs::remove_file(&bin_path);
                }
            }
        }
        let mut t = Tokenizer::from_file(tok_path)
            .map_err(|e| format!("Failed loading tokenizer.json: {e}"))?;
        let _ = t.with_truncation(None);
        Ok(Self::Hf(Box::new(t)))
    }

    pub fn max_token_bytes(&self) -> usize {
        match self {
            Self::Fast(f) => f.max_token_bytes,
            Self::Hf(_) => 0,
        }
    }

    pub fn encode(&self, text: &str) -> Result<FastEncoding, String> {
        match self {
            Self::Fast(f) => Ok(f.encode(text)),
            Self::Hf(t) => {
                let enc = t
                    .encode(text, true)
                    .map_err(|e| format!("Tokenization error: {e}"))?;
                Ok(FastEncoding {
                    ids: enc.get_ids().to_vec(),
                    attention_mask: enc.get_attention_mask().to_vec(),
                    offsets: enc.get_offsets().to_vec(),
                })
            }
        }
    }
}
