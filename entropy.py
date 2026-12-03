"""
Aritmetisk entropikoding for Kvadtre + Intra JPEG:
  1. Baseline: 32-bits heltalls adaptiv aritmetisk koder (Witten-Neal-Cleary m/ ESC
     og Fenwick-tre) over JPEG DC/AC-tokens og MPM-moduser.
  2. Forbedring C (Enhetlig CABAC): O(1) ren-binære kontekst-adaptive tilstander
     uten Fenwick-tre, adaptiv trunkert Golomb-Rice/Exp-Golomb bypass og 2D-nabo
     signifikanskart-tabeller for samlet én-strøms koding.
"""

from __future__ import annotations

from functools import lru_cache
import math
import numpy as np

from constants import get_zigzag_indices

# =============================================================================
# Forhåndsberegnede oppslagstabeller for vektorisert RDO bit-estimering
# =============================================================================

_DC_COST_LUT = np.zeros(32769, dtype=np.float64)
_AC_COST_LUT = np.zeros(32769, dtype=np.float64)
_DC_COST_LUT[0] = 4.6  # 2.6 (DC) + 2.0 (EOB)
for _v in range(1, 32769):
    _bl = _v.bit_length()
    _DC_COST_LUT[_v] = 4.6 + _bl
    _AC_COST_LUT[_v] = 2.05 + 1.65 * _bl

_POS_WEIGHTS = {
    L: np.arange(1, L, dtype=np.float64) * 0.45 for L in (16, 64, 256, 1024)
}


def estimate_block_bits_batch(q_zz_all: np.ndarray) -> np.ndarray:
    """
    Vektorisert bit-estimator for (K, L) kvantiserte zigzag-blokker.
    Utnytter run-length-identiteten: sum(runs) = last_nz + 1 - nnz.
    """
    L = q_zz_all.shape[1]
    pos_w = _POS_WEIGHTS[L]
    abs_q = np.abs(q_zz_all)
    ac = abs_q[:, 1:]
    return (
        _DC_COST_LUT[abs_q[:, 0]]
        + _AC_COST_LUT[ac].sum(axis=1)
        + np.where(ac, pos_w, 0.0).max(axis=1)
    )


# =============================================================================
# Bitpakking for rå kvadtre-splittflagg (brukes av baseline uten CABAC)
# =============================================================================

class BitReader:
    """Leser enkeltbiter fra en bytestrøm (MSB-først)."""

    def __init__(self, data: bytes, offset: int = 0):
        self._data = data
        self._pos = offset
        self._len = len(data)
        self._acc = 0
        self._nbits = 0

    def read_bit(self) -> int:
        if self._nbits == 0:
            if self._pos < self._len:
                self._acc = self._data[self._pos]
                self._pos += 1
            else:
                self._acc = 0
            self._nbits = 8
        self._nbits -= 1
        return (self._acc >> self._nbits) & 1


def encode_split_flags(flags: list[int]) -> bytes:
    """Pakker kvadtre-splittflagg (0=behold, 1=splitt) som 1 bit per node."""
    if not flags:
        return b""
    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    for f in flags:
        acc = (acc << 1) | (1 if f else 0)
        nbits += 1
        if nbits == 8:
            buf_append(acc)
            acc = 0
            nbits = 0
    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)
    return bytes(buf)


# =============================================================================
# Universell fast JPEG AC (run, cat) prior-rangering for 226 gyldige AC-symboler
# =============================================================================

def _build_ac_prior_tables() -> tuple[list[int], list[int]]:
    scored: list[tuple[float, int, int, int]] = [(-1.0, 0, 0, 0x00)]  # EOB = rang 0
    for run in range(16):
        for cat in range(1, 15):
            sym = (run << 4) | cat
            scored.append((2.0 * cat + float(run), run, cat, sym))
    scored.append((11.5, 15, 0, 0xF0))  # ZRL
    used = {item[3] for item in scored}
    for sym in range(256):
        if sym not in used:
            scored.append((1000.0 + sym, 0, 0, sym))
    scored.sort()
    rank_to_sym = [item[3] for item in scored]
    sym_to_rank = [0] * 256
    for rank, sym in enumerate(rank_to_sym):
        sym_to_rank[sym] = rank
    return sym_to_rank, rank_to_sym


AC_SYM_TO_RANK, AC_RANK_TO_SYM = _build_ac_prior_tables()


def tokenize_blocks(
    zigzag_blocks: np.ndarray,
) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    """
    Konverterer (N, L) kvantiserte zigzag-blokker (intra-predikerte residualer)
    til JPEG DC/AC-tokens: (dc_cats, dc_extras, ac_syms, ac_cats, ac_extras).
    """
    n_blocks = len(zigzag_blocks)
    if n_blocks == 0:
        return [], [], [], [], []
    block_len = int(zigzag_blocks.shape[1])
    last_ac_idx = block_len - 2
    rows = zigzag_blocks.tolist()

    dc_cats: list[int] = []
    dc_extras: list[int] = []
    ac_syms: list[int] = []
    ac_cats: list[int] = []
    ac_extras: list[int] = []

    dc_app = dc_cats.append
    de_app = dc_extras.append
    as_app = ac_syms.append
    ac_app = ac_cats.append
    ae_app = ac_extras.append

    for row in rows:
        dc_val = row[0]
        if dc_val > 32767:
            dc_val = 32767
        elif dc_val < -32767:
            dc_val = -32767

        if dc_val == 0:
            dc_app(0)
            de_app(0)
        else:
            cat = (dc_val if dc_val > 0 else -dc_val).bit_length()
            extra = dc_val if dc_val > 0 else dc_val + (1 << cat) - 1
            dc_app(cat)
            de_app(extra)

        run = 0
        last_nz = -1
        for p in range(1, block_len):
            val = row[p]
            if val == 0:
                run += 1
                continue
            if val > 16383:
                val = 16383
            elif val < -16383:
                val = -16383
            while run >= 16:
                as_app(0xF0)
                ac_app(0)
                ae_app(0)
                run -= 16
            c_ac = (val if val > 0 else -val).bit_length()
            e_ac = val if val > 0 else val + (1 << c_ac) - 1
            as_app((run << 4) | c_ac)
            ac_app(c_ac)
            ae_app(e_ac)
            run = 0
            last_nz = p - 1

        if last_nz < last_ac_idx:
            as_app(0x00)
            ac_app(0)
            ae_app(0)

    return dc_cats, dc_extras, ac_syms, ac_cats, ac_extras


# =============================================================================
# 32-bits heltalls aritmetisk kjerne (Witten-Neal-Cleary)
# =============================================================================

_AC_FULL = 1 << 32
_AC_HALF = 1 << 31
_AC_Q1 = 1 << 30
_AC_Q3 = 3 << 30
_AC_MAX_TOTAL = 1 << 14


class ArithmeticEncoder:
    """32-bits heltalls aritmetisk enkoder med presis underflow-håndtering."""

    def __init__(self):
        self.low = 0
        self.high = _AC_FULL - 1
        self.underflow = 0
        self._buf = bytearray()
        self._acc = 0
        self._nbits = 0

    def _put_bit(self, bit: int) -> None:
        self._acc = (self._acc << 1) | bit
        self._nbits += 1
        if self._nbits == 8:
            self._buf.append(self._acc)
            self._acc = 0
            self._nbits = 0

    def _emit_follow(self, bit: int) -> None:
        self._put_bit(bit)
        inv = 1 - bit
        uf = self.underflow
        if uf:
            while uf >= 8:
                self._acc = (self._acc << 8) | (0xFF if inv else 0x00)
                self._buf.append((self._acc >> self._nbits) & 0xFF)
                self._acc &= (1 << self._nbits) - 1
                uf -= 8
            for _ in range(uf):
                self._put_bit(inv)
            self.underflow = 0

    def encode_interval(self, cum_lo: int, cum_hi: int, total: int) -> None:
        low = self.low
        rng = self.high - low + 1
        high = low + (rng * cum_hi) // total - 1
        low = low + (rng * cum_lo) // total
        half = _AC_HALF
        q1 = _AC_Q1
        q3 = _AC_Q3
        while True:
            if high < half:
                self._emit_follow(0)
            elif low >= half:
                self._emit_follow(1)
                low -= half
                high -= half
            elif low >= q1 and high < q3:
                self.underflow += 1
                low -= q1
                high -= q1
            else:
                break
            low <<= 1
            high = (high << 1) | 1
        self.low = low
        self.high = high

    def current_bits_estimate(self) -> float:
        return len(self._buf) * 8.0 + self._nbits + self.underflow

    def finish(self) -> bytes:
        self.underflow += 1
        if self.low < _AC_Q1:
            self._emit_follow(0)
        else:
            self._emit_follow(1)
        if self._nbits > 0:
            self._buf.append((self._acc << (8 - self._nbits)) & 0xFF)
            self._nbits = 0
            self._acc = 0
        return bytes(self._buf)


class ArithmeticDecoder:
    """32-bits heltalls aritmetisk dekoder (eksakt invers av ArithmeticEncoder)."""

    def __init__(self, data: bytes, offset: int = 0):
        self._data = data
        self._pos = offset
        self._len = len(data)
        self._acc = 0
        self._nbits = 0
        self.low = 0
        self.high = _AC_FULL - 1
        val = 0
        for _ in range(4):
            b = data[self._pos] if self._pos < self._len else 0
            if self._pos < self._len:
                self._pos += 1
            val = (val << 8) | b
        self.value = val

    def _read_bit(self) -> int:
        if self._nbits == 0:
            if self._pos < self._len:
                self._acc = self._data[self._pos]
                self._pos += 1
            else:
                self._acc = 0
            self._nbits = 8
        self._nbits -= 1
        return (self._acc >> self._nbits) & 1

    def get_target(self, total: int) -> int:
        rng = self.high - self.low + 1
        return ((self.value - self.low + 1) * total - 1) // rng

    def advance(self, cum_lo: int, cum_hi: int, total: int) -> None:
        low = self.low
        rng = self.high - low + 1
        high = low + (rng * cum_hi) // total - 1
        low = low + (rng * cum_lo) // total
        val = self.value
        half = _AC_HALF
        q1 = _AC_Q1
        q3 = _AC_Q3
        while True:
            if high < half:
                pass
            elif low >= half:
                low -= half
                high -= half
                val -= half
            elif low >= q1 and high < q3:
                low -= q1
                high -= q1
                val -= q1
            else:
                break
            low <<= 1
            high = (high << 1) | 1
            val = (val << 1) | self._read_bit()
        self.low = low
        self.high = high
        self.value = val


# =============================================================================
# Baseline-modell: Adaptiv 0.-ordens ESC-modell med Fenwick-tre
# =============================================================================

class AdaptiveEscapeModel:
    """Adaptiv 0.-ordens sannsynlighetsmodell med Fenwick-tre (O(log A)) og ESC."""

    def __init__(self, alphabet_size: int, step: int = 2):
        self.alpha = alphabet_size
        self.esc = alphabet_size
        self.n = alphabet_size + 1
        self.step = step
        p2 = 1
        while p2 < self.n:
            p2 <<= 1
        self._p2 = p2
        self.freq = [0] * self.n
        self.freq[self.esc] = 1
        self.bit = [0] * (p2 + 1)
        self._bit_add(self.esc, 1)
        self.total = 1
        self.unseen = alphabet_size
        self.seen = [False] * alphabet_size

    def _bit_add(self, idx: int, delta: int) -> None:
        i = idx + 1
        lim = self._p2
        bit = self.bit
        while i <= lim:
            bit[i] += delta
            i += i & -i

    def _prefix_sum(self, idx: int) -> int:
        s = 0
        i = idx
        bit = self.bit
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    def _find_by_cum(self, target: int) -> tuple[int, int]:
        pos = 0
        cum = 0
        step = self._p2 >> 1
        bit = self.bit
        while step > 0:
            nxt = pos + step
            if cum + bit[nxt] <= target:
                cum += bit[nxt]
                pos = nxt
            step >>= 1
        return pos, cum

    def _rescale(self) -> None:
        freq = self.freq
        total = 0
        for s in range(self.alpha):
            f = freq[s]
            if f > 0:
                nf = (f + 1) >> 1
                freq[s] = nf
                total += nf
        if self.unseen > 0:
            freq[self.esc] = max(1, (freq[self.esc] + 1) >> 1)
            total += freq[self.esc]
        else:
            freq[self.esc] = 0
        self.total = total
        p2 = self._p2
        bit = [0] * (p2 + 1)
        for i in range(self.n):
            bit[i + 1] = freq[i]
        for i in range(1, p2 + 1):
            j = i + (i & -i)
            if j <= p2:
                bit[j] += bit[i]
        self.bit = bit

    def _increment(self, sym: int, delta: int) -> None:
        self.freq[sym] += delta
        self._bit_add(sym, delta)
        self.total += delta
        if self.total >= _AC_MAX_TOTAL:
            self._rescale()

    def encode_symbol(self, enc: ArithmeticEncoder, sym: int) -> float:
        f = self.freq[sym]
        tot = self.total
        if f > 0:
            lo = self._prefix_sum(sym)
            enc.encode_interval(lo, lo + f, tot)
            info = math.log2(tot / f)
            self._increment(sym, self.step)
            return info

        f_esc = self.freq[self.esc]
        lo_esc = tot - f_esc
        enc.encode_interval(lo_esc, tot, tot)
        info = math.log2(tot / f_esc)

        u_rank = 0
        seen = self.seen
        for i in range(sym):
            if not seen[i]:
                u_rank += 1
        unseen = self.unseen
        if unseen > 1:
            enc.encode_interval(u_rank, u_rank + 1, unseen)
            info += math.log2(unseen)

        seen[sym] = True
        self.unseen = unseen - 1
        self.freq[sym] = self.step
        self._bit_add(sym, self.step)
        self.total += self.step
        if self.unseen == 0:
            old_esc = self.freq[self.esc]
            self.freq[self.esc] = 0
            self._bit_add(self.esc, -old_esc)
            self.total -= old_esc
        if self.total >= _AC_MAX_TOTAL:
            self._rescale()
        return info

    def decode_symbol(self, dec: ArithmeticDecoder) -> int:
        tot = self.total
        target = dec.get_target(tot)
        sym, lo = self._find_by_cum(target)
        f = self.freq[sym]
        dec.advance(lo, lo + f, tot)
        if sym != self.esc:
            self._increment(sym, self.step)
            return sym

        unseen = self.unseen
        if unseen > 1:
            u_rank = dec.get_target(unseen)
            dec.advance(u_rank, u_rank + 1, unseen)
        else:
            u_rank = 0

        seen = self.seen
        cnt = 0
        actual = 0
        for i in range(self.alpha):
            if not seen[i]:
                if cnt == u_rank:
                    actual = i
                    break
                cnt += 1

        seen[actual] = True
        self.unseen = unseen - 1
        self.freq[actual] = self.step
        self._bit_add(actual, self.step)
        self.total += self.step
        if self.unseen == 0:
            old_esc = self.freq[self.esc]
            self.freq[self.esc] = 0
            self._bit_add(self.esc, -old_esc)
            self.total -= old_esc
        if self.total >= _AC_MAX_TOTAL:
            self._rescale()
        return actual


def encode_blocks_baseline_arithmetic(zigzag_blocks: np.ndarray) -> bytes:
    """Baseline per-skala 0.-ordens adaptiv aritmetisk blokk-koding (ESC)."""
    n_blocks = len(zigzag_blocks)
    if n_blocks == 0:
        return b""
    block_len = int(zigzag_blocks.shape[1])
    dc_cats, dc_extras, ac_syms, ac_cats, ac_extras = tokenize_blocks(zigzag_blocks)

    enc = ArithmeticEncoder()
    dc_model = AdaptiveEscapeModel(16, step=2)
    ac_model = AdaptiveEscapeModel(226, step=2)
    sym_to_rank = AC_SYM_TO_RANK

    ac_idx = 0
    for b in range(n_blocks):
        dc_cat = dc_cats[b]
        dc_model.encode_symbol(enc, dc_cat)
        if dc_cat:
            ex = dc_extras[b]
            enc.encode_interval(ex, ex + 1, 1 << dc_cat)

        coeff_pos = 1
        while coeff_pos < block_len:
            sym = ac_syms[ac_idx]
            c_ac = ac_cats[ac_idx]
            e_ac = ac_extras[ac_idx]
            ac_idx += 1
            ac_model.encode_symbol(enc, sym_to_rank[sym])
            if sym == 0x00:
                break
            if sym == 0xF0:
                coeff_pos += 16
            else:
                enc.encode_interval(e_ac, e_ac + 1, 1 << c_ac)
                coeff_pos += (sym >> 4) + 1

    return enc.finish()


def decode_blocks_baseline_arithmetic(
    data: bytes,
    num_blocks: int,
    block_len: int,
) -> np.ndarray:
    """Bit-eksakt dekoding av baseline 0.-ordens adaptiv aritmetisk blokkstrøm."""
    if num_blocks == 0:
        return np.zeros((0, block_len), dtype=np.int32)
    dec = ArithmeticDecoder(data, 0)
    dc_model = AdaptiveEscapeModel(16, step=2)
    ac_model = AdaptiveEscapeModel(226, step=2)
    rank_to_sym = AC_RANK_TO_SYM

    blocks = np.zeros((num_blocks, block_len), dtype=np.int32)
    for b in range(num_blocks):
        dc_cat = dc_model.decode_symbol(dec)
        if dc_cat:
            span = 1 << dc_cat
            bits = dec.get_target(span)
            dec.advance(bits, bits + 1, span)
            dc_val = bits if bits >= (span >> 1) else bits - (span - 1)
        else:
            dc_val = 0
        blocks[b, 0] = dc_val

        pos = 1
        row = blocks[b]
        while pos < block_len:
            sym = rank_to_sym[ac_model.decode_symbol(dec)]
            if sym == 0x00:
                break
            if sym == 0xF0:
                pos += 16
                continue
            run = sym >> 4
            cat = sym & 0x0F
            span = 1 << cat
            bits = dec.get_target(span)
            dec.advance(bits, bits + 1, span)
            pos += run
            row[pos] = bits if bits >= (span >> 1) else bits - (span - 1)
            pos += 1

    return blocks


# =============================================================================
# Forbedring C: Ren-binære CABAC-kontekster, bypass og 2D-nabo skannetabeller
# =============================================================================

_BIN_MAX_TOT = 512
_BIN_STEP = 3


class BinCtx:
    """O(1) adaptiv binær kontekst for CABAC (ingen Fenwick-tre)."""

    __slots__ = ("c0", "c1")

    def __init__(self, c0: int = 1, c1: int = 1):
        self.c0 = c0
        self.c1 = c1

    def encode(self, enc: ArithmeticEncoder, bit: int) -> None:
        c0 = self.c0
        c1 = self.c1
        tot = c0 + c1
        if bit == 0:
            enc.encode_interval(0, c0, tot)
            c0 += _BIN_STEP
        else:
            enc.encode_interval(c0, tot, tot)
            c1 += _BIN_STEP
        if tot >= _BIN_MAX_TOT:
            c0 = (c0 + 1) >> 1
            c1 = (c1 + 1) >> 1
        self.c0 = c0
        self.c1 = c1

    def decode(self, dec: ArithmeticDecoder) -> int:
        c0 = self.c0
        c1 = self.c1
        tot = c0 + c1
        target = dec.get_target(tot)
        if target < c0:
            dec.advance(0, c0, tot)
            bit = 0
            c0 += _BIN_STEP
        else:
            dec.advance(c0, tot, tot)
            bit = 1
            c1 += _BIN_STEP
        if tot >= _BIN_MAX_TOT:
            c0 = (c0 + 1) >> 1
            c1 = (c1 + 1) >> 1
        self.c0 = c0
        self.c1 = c1
        return bit


def enc_bypass_bit(enc: ArithmeticEncoder, bit: int) -> None:
    enc.encode_interval(bit, bit + 1, 2)


def dec_bypass_bit(dec: ArithmeticDecoder) -> int:
    bit = dec.get_target(2)
    dec.advance(bit, bit + 1, 2)
    return bit


def enc_bypass_bits(enc: ArithmeticEncoder, val: int, nbits: int) -> None:
    enc.encode_interval(val, val + 1, 1 << nbits)


def dec_bypass_bits(dec: ArithmeticDecoder, nbits: int) -> int:
    span = 1 << nbits
    val = dec.get_target(span)
    dec.advance(val, val + 1, span)
    return val


def enc_rice_eg_bypass(enc: ArithmeticEncoder, val: int, k: int) -> None:
    """HEVC-stil trunkert Golomb-Rice (q < 4) + Exp-Golomb bypass-suffiks."""
    q = val >> k
    if q < 4:
        for _ in range(q):
            enc_bypass_bit(enc, 1)
        enc_bypass_bit(enc, 0)
        if k > 0:
            enc_bypass_bits(enc, val & ((1 << k) - 1), k)
    else:
        for _ in range(4):
            enc_bypass_bit(enc, 1)
        rem = val - (4 << k)
        ek = k + 1
        m = rem + (1 << ek)
        bl = m.bit_length()
        z = bl - ek - 1
        for _ in range(z):
            enc_bypass_bit(enc, 1)
        enc_bypass_bit(enc, 0)
        suf_len = z + ek
        if suf_len > 0:
            enc_bypass_bits(enc, m & ((1 << suf_len) - 1), suf_len)


def dec_rice_eg_bypass(dec: ArithmeticDecoder, k: int) -> int:
    q = 0
    while q < 4 and dec_bypass_bit(dec) == 1:
        q += 1
    if q < 4:
        rem = dec_bypass_bits(dec, k) if k > 0 else 0
        return (q << k) | rem
    ek = k + 1
    z = 0
    while dec_bypass_bit(dec) == 1:
        z += 1
    suf_len = z + ek
    suf = dec_bypass_bits(dec, suf_len) if suf_len > 0 else 0
    rem = ((1 << suf_len) | suf) - (1 << ek)
    return (4 << k) + rem


def enc_mpm_rem6(ac: ArithmeticEncoder, ctxs: list[BinCtx], rval: int) -> None:
    """Koder gjenværende MPM-indeks 0..5 med kompakt adaptivt binærtre."""
    b2 = (rval >> 2) & 1
    ctxs[0].encode(ac, b2)
    if b2 == 0:
        b1 = (rval >> 1) & 1
        ctxs[1].encode(ac, b1)
        ctxs[3 + b1].encode(ac, rval & 1)
    else:
        ctxs[2].encode(ac, rval & 1)


def dec_mpm_rem6(dec: ArithmeticDecoder, ctxs: list[BinCtx]) -> int:
    b2 = ctxs[0].decode(dec)
    if b2 == 0:
        b1 = ctxs[1].decode(dec)
        b0 = ctxs[3 + b1].decode(dec)
        return (b1 << 1) | b0
    b0 = ctxs[2].decode(dec)
    return 4 | b0


def enc_tree4(ac: ArithmeticEncoder, ctxs: list[BinCtx], val: int) -> None:
    """Koder 4-bits verdi 0..15 med komplett adaptivt binærtre (15 noder)."""
    node = 0
    for shift in (3, 2, 1, 0):
        bit = (val >> shift) & 1
        ctxs[node].encode(ac, bit)
        node = (node << 1) + 1 + bit


def dec_tree4(dec: ArithmeticDecoder, ctxs: list[BinCtx]) -> int:
    node = 0
    val = 0
    for _ in range(4):
        bit = ctxs[node].decode(dec)
        val = (val << 1) | bit
        node = (node << 1) + 1 + bit
    return val


@lru_cache(maxsize=8)
def get_cabac_scan_tables(n: int) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """
    Forhåndsberegner 2D høyfrekvens-nabolister (høyre, ned, diagonal ned-høyre i
    (u, v)-frekvensplanet som allerede er dekodet under revers zigzag-skann) og
    frekvensbånd (0..5) for blokkstørrelse n x n.
    """
    zz, _ = get_zigzag_indices(n)
    u = zz // n
    v = zz % n
    inv = np.empty((n, n), dtype=np.int32)
    for p in range(n * n):
        inv[u[p], v[p]] = p

    nbrs: list[tuple[int, ...]] = []
    bands: list[int] = []
    for p in range(n * n):
        u0, v0 = int(u[p]), int(v[p])
        nb = []
        if v0 + 1 < n:
            qi = int(inv[u0, v0 + 1])
            if qi > p:
                nb.append(qi)
        if u0 + 1 < n:
            qi = int(inv[u0 + 1, v0])
            if qi > p:
                nb.append(qi)
        if u0 + 1 < n and v0 + 1 < n:
            qi = int(inv[u0 + 1, v0 + 1])
            if qi > p:
                nb.append(qi)
        nbrs.append(tuple(nb))

        if p == 0:
            bands.append(0)
        else:
            d = u0 + v0
            if d <= 1:
                bands.append(1)
            elif d <= 3:
                bands.append(2)
            elif d <= 6:
                bands.append(3)
            elif d <= 12:
                bands.append(4)
            else:
                bands.append(5)
    return tuple(nbrs), tuple(bands)


def new_cabac_contexts() -> dict[int, dict]:
    """Oppretter identiske binære CABAC-kontekstbanker for enkoder og dekoder."""
    out = {}
    for ch_type in (0, 1):  # 0 = krominans (delt Cb+Cr), 1 = luminans
        out[ch_type] = {
            "split": [BinCtx(1, 1) for _ in range(12)],
            "cfl_flag": [BinCtx(2, 1) for _ in range(12)],
            "cfl_sign": [BinCtx(1, 1) for _ in range(3)],
            "cfl_mag": [BinCtx(1, 1) for _ in range(15)],
            "mpm0": [BinCtx(2, 1) for _ in range(8)],
            "mpm1": [BinCtx(1, 1) for _ in range(4)],
            "mpm_rem": [BinCtx(1, 1) for _ in range(7)],
            "cbf": [BinCtx(1, 1) for _ in range(16)],
            "last_grp": [[BinCtx(1, 1) for _ in range(11)] for _ in range(4)],
            "sig": [BinCtx(1, 1) for _ in range(4 * 6 * 3)],
            "gt1": [BinCtx(2, 1) for _ in range(4 * 4)],
            "gt2": [BinCtx(2, 1) for _ in range(4 * 4)],
        }
    return out
