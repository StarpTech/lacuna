"""Zero-regex, mmap-backed binary BPE cache (`LTOK` v1) for instant tokenizer cold start.

Hugging Face `tokenizers.Tokenizer.from_file()` parses the 12 MB `tokenizer.json` (256K vocab +
580K BPE merges) and builds multiple HashMaps on every process startup (~450-650 ms).

For BPE encoding (`ignore_merges=False`), only single-character vocab entries (~20.7K codepoints),
integer pair merges (`(u32, u32) -> (rank, merged_id)`), byte-fallback IDs, and `added_tokens` are
needed. Packing those into two flat open-addressed tables (`LTOK` v1, ~17 MB, shared bit-for-bit
with the native Rust CLI) cuts tokenizer cold load from ~500 ms to ~1-5 ms with 100% exact token ID
and character-offset parity. Non-matching custom tokenizers fall back seamlessly to `tokenizers`.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import mmap
import os
import struct
from pathlib import Path
from typing import Any

LTOK_MAGIC = b"LTOK"
LTOK_VERSION = 1
HEADER_FMT = "<4sIQQIIIIIIIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 64 bytes

_FIB32 = 0x9E3779B1
_MASK32 = 0xFFFFFFFF
_FIB64 = 0x9E3779B97F4A7C15
_MASK64 = 0xFFFFFFFFFFFFFFFF


def runtime_cache_dir() -> Path | None:
    """Return writable directory for derived runtime caches (`.ort` & `LTOK`), or None if disabled."""
    if os.environ.get("LACUNA_NO_CACHE", "").strip().lower() in ("1", "true", "yes"):
        return None
    override = os.environ.get("LACUNA_CACHE_DIR", "").strip()
    if override:
        base = Path(override)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = (Path(xdg) if xdg else (Path.home() / ".cache")) / "lacuna" / "runtime_cache"
    try:
        base.mkdir(parents=True, exist_ok=True)
        return base
    except OSError:
        return None


def prune_cache_dir(cache_dir: Path, prefix: str, suffix: str, keep: int = 4) -> None:
    """Keep only the `keep` most recently modified derived cache files matching `(prefix, suffix)`."""
    try:
        entries: list[tuple[float, Path]] = []
        for p in cache_dir.iterdir():
            name = p.name
            if ".tmp." in name or not name.startswith(prefix) or not name.endswith(suffix):
                continue
            try:
                entries.append((p.stat().st_mtime, p))
            except OSError:
                continue
        if len(entries) <= keep:
            return
        entries.sort(key=lambda item: item[0], reverse=True)
        for _, old_path in entries[keep:]:
            try:
                old_path.unlink(missing_ok=True)
            except OSError:
                pass
    except OSError:
        pass


def file_fingerprint16(path: Path) -> str:
    """Fast (~0.1 ms) content fingerprint from file size + head, 8 interior weight probes, and tail."""
    st = path.stat()
    size = st.st_size
    h = hashlib.sha256()
    h.update(struct.pack("<Q", size))
    chunk = 65536
    probe = 8192
    with path.open("rb") as f:
        h.update(f.read(chunk))
        if size > chunk * 2:
            for k in range(1, 9):
                pos = (size * k) // 9
                if pos + probe <= size:
                    f.seek(pos)
                    h.update(f.read(probe))
        if size > chunk:
            f.seek(max(chunk, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


class FastEncoding:
    """Lightweight duck-typed replacement for `tokenizers.Encoding`."""

    __slots__ = ("ids", "attention_mask", "offsets")

    def __init__(self, ids: list[int], offsets: list[tuple[int, int]]) -> None:
        self.ids = ids
        self.attention_mask = [1] * len(ids)
        self.offsets = offsets


def _validate_supported_schema(obj: dict[str, Any]) -> tuple[str, int, int, int, bool, bool] | None:
    """Return (metaspace_ch, bos_id, eos_id, unk_id, byte_fallback, fuse_unk) if schema matches mmBERT BPE."""
    norm = obj.get("normalizer")
    if not isinstance(norm, dict) or norm.get("type") != "Replace":
        return None
    pat = norm.get("pattern")
    meta_ch = norm.get("content")
    if pat != {"String": " "} or not isinstance(meta_ch, str) or len(meta_ch) != 1:
        return None

    pre = obj.get("pre_tokenizer")
    if (
        not isinstance(pre, dict)
        or pre.get("type") != "Metaspace"
        or pre.get("replacement") != meta_ch
        or pre.get("prepend_scheme") != "always"
        or pre.get("split") is not True
    ):
        return None

    model = obj.get("model")
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("continuing_subword_prefix") is not None
        or model.get("end_of_word_suffix") is not None
        or bool(model.get("ignore_merges", False))
    ):
        return None

    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        return None

    unk_tok = model.get("unk_token")
    if not isinstance(unk_tok, str) or unk_tok not in vocab:
        return None
    unk_id = int(vocab[unk_tok])

    post = obj.get("post_processor")
    if not isinstance(post, dict) or post.get("type") != "TemplateProcessing":
        return None
    single = post.get("single")
    specials = post.get("special_tokens")
    if not isinstance(single, list) or len(single) != 3 or not isinstance(specials, dict):
        return None
    s0, s1, s2 = single
    if (
        not (isinstance(s0, dict) and "SpecialToken" in s0)
        or not (isinstance(s1, dict) and "Sequence" in s1)
        or not (isinstance(s2, dict) and "SpecialToken" in s2)
    ):
        return None
    bos_key = s0["SpecialToken"].get("id")
    eos_key = s2["SpecialToken"].get("id")
    bos_ids = specials.get(bos_key, {}).get("ids")
    eos_ids = specials.get(eos_key, {}).get("ids")
    if not (isinstance(bos_ids, list) and len(bos_ids) == 1 and isinstance(eos_ids, list) and len(eos_ids) == 1):
        return None

    added = obj.get("added_tokens", [])
    if not isinstance(added, list):
        return None
    for a in added:
        if (
            not isinstance(a, dict)
            or not a.get("content")
            or a.get("normalized")
            or a.get("single_word")
            or a.get("rstrip")
        ):
            return None

    return (
        meta_ch,
        int(bos_ids[0]),
        int(eos_ids[0]),
        unk_id,
        bool(model.get("byte_fallback", False)),
        bool(model.get("fuse_unk", False)),
    )


def _pow2_bits(count: int, min_bits: int) -> int:
    # Keep load factor <= ~0.60
    bits = min_bits
    while (1 << bits) * 3 < count * 5:
        bits += 1
    return bits


def build_ltok_cache(tok_path: Path, out_path: Path) -> bool:
    """Compile `tokenizer.json` into flat binary `LTOK` v1 file atomically. Returns True on success."""
    try:
        obj = json.loads(tok_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    parsed = _validate_supported_schema(obj)
    if parsed is None:
        return False
    meta_ch, bos_id, eos_id, unk_id, byte_fallback, fuse_unk = parsed

    vocab: dict[str, int] = obj["model"]["vocab"]
    merges_raw = obj["model"].get("merges", [])
    added_raw = obj.get("added_tokens", [])

    max_tok_chars = 1
    max_tok_bytes = 1
    single_chars: list[tuple[int, int]] = []
    for tok_str, tid in vocab.items():
        clen = len(tok_str)
        if clen > max_tok_chars:
            max_tok_chars = clen
        blen = len(tok_str.encode("utf-8"))
        if blen > max_tok_bytes:
            max_tok_bytes = blen
        if clen == 1:
            single_chars.append((ord(tok_str), int(tid)))

    byte_tokens = [int(vocab[f"<0x{b:02X}>"]) if f"<0x{b:02X}>" in vocab else 0xFFFFFFFF for b in range(256)]

    c_bits = _pow2_bits(len(single_chars), 12)
    c_cap = 1 << c_bits
    c_mask = c_cap - 1
    c_shift = 32 - c_bits
    c_buf = bytearray(c_cap * 8)
    pack_into = struct.pack_into
    unpack_from = struct.unpack_from

    for cp, tid in single_chars:
        key = cp + 1
        slot = ((key * _FIB32) & _MASK32) >> c_shift
        while unpack_from("<I", c_buf, slot * 8)[0] != 0:
            slot = (slot + 1) & c_mask
        pack_into("<II", c_buf, slot * 8, key, tid)

    m_bits = _pow2_bits(len(merges_raw), 12)
    m_cap = 1 << m_bits
    m_mask = m_cap - 1
    m_shift = 64 - m_bits
    m_buf = bytearray(m_cap * 16)

    for rank, pair in enumerate(merges_raw):
        if isinstance(pair, list) and len(pair) == 2:
            a, b = pair[0], pair[1]
        elif isinstance(pair, str):
            a, b = pair.split(" ", 1)
        else:
            return False
        ia = vocab.get(a)
        ib = vocab.get(b)
        im = vocab.get(a + b)
        if ia is None or ib is None or im is None:
            continue
        key = ((int(ia) << 32) | int(ib)) + 1
        slot = (((key ^ (key >> 32)) * _FIB64) & _MASK64) >> m_shift
        while unpack_from("<Q", m_buf, slot * 16)[0] != 0:
            slot = (slot + 1) & m_mask
        pack_into("<QII", m_buf, slot * 16, key, rank, int(im))

    added_buf = bytearray()
    for a in added_raw:
        raw_b = a["content"].encode("utf-8")
        if len(raw_b) > 0xFFFF:
            return False
        aflags = (
            (1 if a.get("lstrip") else 0)
            | (2 if a.get("rstrip") else 0)
            | (4 if a.get("single_word") else 0)
            | (8 if a.get("special") else 0)
        )
        added_buf.extend(struct.pack("<IBHB", int(a["id"]), aflags, len(raw_b), 0))
        added_buf.extend(raw_b)

    st = tok_path.stat()
    flags = (1 if byte_fallback else 0) | (2 if fuse_unk else 0)
    header = struct.pack(
        HEADER_FMT,
        LTOK_MAGIC,
        LTOK_VERSION,
        st.st_size,
        int(st.st_mtime),
        bos_id,
        eos_id,
        unk_id,
        ord(meta_ch),
        c_bits,
        m_bits,
        len(added_raw),
        flags,
        max_tok_chars,
        max_tok_bytes,
    )
    byte_buf = struct.pack("<256I", *byte_tokens)

    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as f:
            f.write(header)
            f.write(byte_buf)
            f.write(c_buf)
            f.write(m_buf)
            f.write(added_buf)
        os.replace(tmp_path, out_path)
        return True
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


class FastBPETokenizer:
    """Zero-copy mmap BPE tokenizer matching mmBERT `tokenizer.json` bit-for-bit."""

    def __init__(self, bin_path: Path, expected_src_size: int | None = None) -> None:
        self._f = bin_path.open("rb")
        try:
            self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
            mm = self._mm
            if len(mm) < HEADER_SIZE + 1024:
                raise ValueError("Truncated LTOK cache")
            (
                magic,
                ver,
                src_size,
                _src_mtime,
                self.bos_id,
                self.eos_id,
                self.unk_id,
                self.meta_cp,
                c_bits,
                m_bits,
                num_added,
                self.flags,
                self.max_token_chars,
                self.max_token_bytes,
            ) = struct.unpack_from(HEADER_FMT, mm, 0)
            if magic != LTOK_MAGIC or ver != LTOK_VERSION:
                raise ValueError("Invalid LTOK magic/version")
            if expected_src_size is not None and src_size != expected_src_size:
                raise ValueError("Stale LTOK cache size")

            self.meta_ch = chr(self.meta_cp)
            self.byte_fallback = bool(self.flags & 1)
            self.fuse_unk = bool(self.flags & 2)

            off = HEADER_SIZE
            self.byte_tokens = struct.unpack_from("<256I", mm, off)
            off += 1024

            self.c_cap = 1 << c_bits
            self.c_mask = self.c_cap - 1
            self.c_shift = 32 - c_bits
            self.c_off = off
            off += self.c_cap * 8

            self.m_cap = 1 << m_bits
            self.m_mask = self.m_cap - 1
            self.m_shift = 64 - m_bits
            self.m_off = off
            off += self.m_cap * 16

            if len(mm) < off:
                raise ValueError("Truncated LTOK tables")

            by_first: dict[str, list[tuple[str, int, int]]] = {}
            for _ in range(num_added):
                if off + 8 > len(mm):
                    raise ValueError("Truncated LTOK added_tokens")
                tid, aflags, blen, _ = struct.unpack_from("<IBHB", mm, off)
                off += 8
                if off + blen > len(mm):
                    raise ValueError("Truncated LTOK added_token bytes")
                s = mm[off : off + blen].decode("utf-8")
                off += blen
                by_first.setdefault(s[0], []).append((s, tid, aflags))
            for k in by_first:
                by_first[k].sort(key=lambda x: -len(x[0]))
            self.added_by_first = by_first
            self.added_triggers = tuple(by_first.keys())

            self._char_cache: dict[str, int | None] = {}
            self._merge_cache: dict[int, tuple[int, int] | None] = {}
            self._word_cache: dict[str, list[tuple[int, int, int]]] = {}
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
            self._mm = None
        f = getattr(self, "_f", None)
        if f is not None:
            try:
                f.close()
            except Exception:
                pass
            self._f = None

    def __del__(self) -> None:
        self.close()

    def _lookup_char(self, ch: str) -> int | None:
        hit = self._char_cache.get(ch, -2)
        if hit != -2:
            return hit
        key = ord(ch) + 1
        slot = ((key * _FIB32) & _MASK32) >> self.c_shift
        mm = self._mm
        c_off = self.c_off
        c_mask = self.c_mask
        unpack_from = struct.unpack_from
        while True:
            k2, tid = unpack_from("<II", mm, c_off + slot * 8)
            if k2 == 0:
                if len(self._char_cache) < 32768:
                    self._char_cache[ch] = None
                return None
            if k2 == key:
                if len(self._char_cache) < 32768:
                    self._char_cache[ch] = tid
                return tid
            slot = (slot + 1) & c_mask

    def _lookup_merge(self, ia: int, ib: int) -> tuple[int, int] | None:
        key = ((ia << 32) | ib) + 1
        hit = self._merge_cache.get(key, -2)
        if hit != -2:
            return hit
        slot = (((key ^ (key >> 32)) * _FIB64) & _MASK64) >> self.m_shift
        mm = self._mm
        m_off = self.m_off
        m_mask = self.m_mask
        unpack_from = struct.unpack_from
        while True:
            k2, r2, m2 = unpack_from("<QII", mm, m_off + slot * 16)
            if k2 == 0:
                if len(self._merge_cache) < 65536:
                    self._merge_cache[key] = None
                return None
            if k2 == key:
                res = (r2, m2)
                if len(self._merge_cache) < 65536:
                    self._merge_cache[key] = res
                return res
            slot = (slot + 1) & m_mask

    def _bpe_word(self, word: str) -> list[tuple[int, int, int]]:
        cached = self._word_cache.get(word)
        if cached is not None:
            return cached

        ids: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        byte_tokens = self.byte_tokens
        unk_id = self.unk_id
        byte_fb = self.byte_fallback
        fuse_unk = self.fuse_unk

        for idx, ch in enumerate(word):
            tid = self._lookup_char(ch)
            if tid is not None:
                ids.append(tid)
                starts.append(idx)
                ends.append(idx + 1)
            elif byte_fb:
                for b in ch.encode("utf-8"):
                    bt = byte_tokens[b]
                    if bt != 0xFFFFFFFF:
                        ids.append(bt)
                        starts.append(idx)
                        ends.append(idx + 1)
                    elif fuse_unk and ids and ids[-1] == unk_id:
                        ends[-1] = idx + 1
                    else:
                        ids.append(unk_id)
                        starts.append(idx)
                        ends.append(idx + 1)
            elif fuse_unk and ids and ids[-1] == unk_id:
                ends[-1] = idx + 1
            else:
                ids.append(unk_id)
                starts.append(idx)
                ends.append(idx + 1)

        n = len(ids)
        if n <= 1:
            out = list(zip(ids, starts, ends))
            if len(word) <= 128 and len(self._word_cache) < 16384:
                self._word_cache[word] = out
            return out

        lookup_merge = self._lookup_merge
        if n <= 16:
            while n >= 2:
                best_rank = 0xFFFFFFFF
                best_pos = -1
                best_mid = 0
                for i in range(n - 1):
                    res = lookup_merge(ids[i], ids[i + 1])
                    if res is not None and res[0] < best_rank:
                        best_rank = res[0]
                        best_pos = i
                        best_mid = res[1]
                if best_pos == -1:
                    break
                ids[best_pos] = best_mid
                ends[best_pos] = ends[best_pos + 1]
                del ids[best_pos + 1]
                del starts[best_pos + 1]
                del ends[best_pos + 1]
                n -= 1
            out = list(zip(ids, starts, ends))
        else:
            prev_i = list(range(-1, n - 1))
            next_i = list(range(1, n)) + [-1]
            alive = [True] * n
            heap: list[tuple[int, int, int, int, int]] = []
            heappush = heapq.heappush
            heappop = heapq.heappop
            for i in range(n - 1):
                res = lookup_merge(ids[i], ids[i + 1])
                if res is not None:
                    heap.append((res[0], i, ids[i], ids[i + 1], res[1]))
            heapq.heapify(heap)
            while heap:
                _rank, i, expected_a, expected_b, mid = heappop(heap)
                if not alive[i]:
                    continue
                j = next_i[i]
                if j == -1 or not alive[j] or ids[i] != expected_a or ids[j] != expected_b:
                    continue
                ids[i] = mid
                ends[i] = ends[j]
                alive[j] = False
                nj = next_i[j]
                next_i[i] = nj
                if nj != -1:
                    prev_i[nj] = i
                    res = lookup_merge(mid, ids[nj])
                    if res is not None:
                        heappush(heap, (res[0], i, mid, ids[nj], res[1]))
                pi = prev_i[i]
                if pi != -1:
                    res = lookup_merge(ids[pi], mid)
                    if res is not None:
                        heappush(heap, (res[0], pi, ids[pi], mid, res[1]))
            out = []
            cur = 0
            while cur != -1:
                out.append((ids[cur], starts[cur], ends[cur]))
                cur = next_i[cur]

        if len(word) <= 128 and len(self._word_cache) < 16384:
            self._word_cache[word] = out
        return out

    def _split_added(self, text: str) -> list[tuple[bool, int, int, int]]:
        n = len(text)
        if n == 0:
            return []
        by_first = self.added_by_first
        triggers = self.added_triggers
        find = text.find
        next_pos: dict[str, int] = {}
        for tr in triggers:
            p = find(tr, 0)
            if p != -1:
                next_pos[tr] = p
        if not next_pos:
            return [(False, 0, n, 0)]

        out: list[tuple[bool, int, int, int]] = []
        seg_start = 0
        while next_pos:
            tr = min(next_pos, key=next_pos.__getitem__)
            i = next_pos[tr]
            matched = None
            for pat, tid, aflags in by_first[tr]:
                if text.startswith(pat, i):
                    matched = (tid, aflags, len(pat))
                    break
            if matched is not None:
                tid, aflags, plen = matched
                m_start = i
                m_end = i + plen
                if aflags & 1:
                    while m_start > seg_start and text[m_start - 1].isspace():
                        m_start -= 1
                if m_start > seg_start:
                    out.append((False, seg_start, m_start, 0))
                out.append((True, m_start, m_end, tid))
                seg_start = m_end
                for k in list(next_pos.keys()):
                    if next_pos[k] < m_end:
                        np_ = find(k, m_end)
                        if np_ == -1:
                            del next_pos[k]
                        else:
                            next_pos[k] = np_
            else:
                np_ = find(tr, i + 1)
                if np_ == -1:
                    del next_pos[tr]
                else:
                    next_pos[tr] = np_
        if seg_start < n:
            out.append((False, seg_start, n, 0))
        return out

    def encode(self, text: str) -> FastEncoding:
        ids = [self.bos_id]
        offsets: list[tuple[int, int]] = [(0, 0)]
        meta_ch = self.meta_ch

        for is_added, s_start, s_end, tid in self._split_added(text):
            if is_added:
                ids.append(tid)
                offsets.append((s_start, s_end))
                continue
            seg = text[s_start:s_end]
            if not seg:
                continue
            norm = seg.replace(" ", meta_ch)
            prepended = not norm.startswith(meta_ch)
            if prepended:
                norm = meta_ch + norm

            n_norm = len(norm)
            p_start = 0
            while p_start < n_norm:
                p_end = norm.find(meta_ch, p_start + 1)
                if p_end == -1:
                    p_end = n_norm
                piece = norm[p_start:p_end]
                for ptid, cs, ce in self._bpe_word(piece):
                    ns = p_start + cs
                    ne = p_start + ce
                    if prepended:
                        if ne == 1:
                            os_ = s_start
                            oe_ = s_start + 1
                        else:
                            os_ = s_start + (0 if ns == 0 else ns - 1)
                            oe_ = s_start + (ne - 1)
                    else:
                        os_ = s_start + ns
                        oe_ = s_start + ne
                    ids.append(ptid)
                    offsets.append((os_, oe_))
                p_start = p_end

        ids.append(self.eos_id)
        offsets.append((0, 0))
        return FastEncoding(ids, offsets)

    def encode_batch(self, texts: list[str]) -> list[FastEncoding]:
        return [self.encode(t) for t in texts]


def load_fast_tokenizer(tok_path: Path) -> FastBPETokenizer | None:
    """Load (or compile and cache) a FastBPETokenizer for `tok_path`, or return None to fall back to HF."""
    cache_dir = runtime_cache_dir()
    if cache_dir is None:
        return None
    try:
        fp = file_fingerprint16(tok_path)
        src_size = tok_path.stat().st_size
    except OSError:
        return None

    bin_path = cache_dir / f"tok_{fp}.v{LTOK_VERSION}.bin"
    if bin_path.exists():
        try:
            return FastBPETokenizer(bin_path, expected_src_size=src_size)
        except Exception:
            try:
                bin_path.unlink(missing_ok=True)
            except OSError:
                pass

    if build_ltok_cache(tok_path, bin_path):
        prune_cache_dir(cache_dir, "tok_", ".bin", keep=4)
        try:
            return FastBPETokenizer(bin_path, expected_src_size=src_size)
        except Exception:
            try:
                bin_path.unlink(missing_ok=True)
            except OSError:
                pass
    return None
