"""
Grundig bit-eksakt roundtrip- og konsistensverifisering for alle 2^3 = 8
kombinasjoner av (A: RDOQ, B: CfL, C: Enhetlig CABAC) i JQ3!.
"""

import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from codec import (
    CFL_ALPHA_TABLE,
    COMBO_SPECS,
    compress_all_8_combinations,
    decode_payload,
    quantize_cfl_alpha,
)
from entropy import (
    ArithmeticDecoder,
    ArithmeticEncoder,
    BinCtx,
    dec_rice_eg_bypass,
    dec_tree4,
    decode_blocks_baseline_arithmetic,
    enc_rice_eg_bypass,
    enc_tree4,
    encode_blocks_baseline_arithmetic,
)
from test_images import generate_multiscene_suite, generate_synthetic_test_image


def test_primitives() -> None:
    assert len(CFL_ALPHA_TABLE) == 32
    assert np.all(CFL_ALPHA_TABLE != 0.0)
    assert quantize_cfl_alpha(0.0) == -1
    assert quantize_cfl_alpha(0.05) == -1
    assert CFL_ALPHA_TABLE[quantize_cfl_alpha(-2.5)] == -2.0
    assert CFL_ALPHA_TABLE[quantize_cfl_alpha(+2.5)] == +2.0
    assert CFL_ALPHA_TABLE[quantize_cfl_alpha(-0.125)] == -0.125
    assert CFL_ALPHA_TABLE[quantize_cfl_alpha(+0.125)] == +0.125

    test_vals = list(range(0, 65)) + [100, 255, 512, 1023, 4095, 16383, 32764]
    for k in range(4):
        enc = ArithmeticEncoder()
        for v in test_vals:
            enc_rice_eg_bypass(enc, v, k)
        raw = enc.finish()
        dec = ArithmeticDecoder(raw, 0)
        got = [dec_rice_eg_bypass(dec, k) for _ in test_vals]
        assert got == test_vals, f"Rice+EG mismatch for k={k}"

    rng = np.random.default_rng(42)
    seq = rng.integers(0, 16, size=400).tolist()
    enc = ArithmeticEncoder()
    ctxs_e = [BinCtx(1, 1) for _ in range(15)]
    for v in seq:
        enc_tree4(enc, ctxs_e, v)
    raw = enc.finish()
    dec = ArithmeticDecoder(raw, 0)
    ctxs_d = [BinCtx(1, 1) for _ in range(15)]
    assert [dec_tree4(dec, ctxs_d) for _ in seq] == seq

    # Blokk-kanttilfeller for baseline aritmetisk (ZRL, ±32767/±16383, reskalering)
    edge_arrays = [
        np.zeros((0, 64), dtype=np.int32),
        np.zeros((4, 16), dtype=np.int32),
        np.array([[32767, 16383, -16383] + [0] * 60 + [1], [-32767, -16383, 16383] + [0] * 59 + [-1, 16383]], dtype=np.int32),
        np.array([[0] * 1023 + [-1], [12] + [0] * 500 + [42] + [0] * 522], dtype=np.int32),
        (rng.laplace(0.0, 4.0, size=(200, 256)) * (rng.random((200, 256)) < 0.35)).astype(np.int32),
    ]
    for idx, arr in enumerate(edge_arrays):
        raw = encode_blocks_baseline_arithmetic(arr)
        dec = decode_blocks_baseline_arithmetic(raw, len(arr), arr.shape[1])
        assert np.array_equal(arr, dec), f"Baseline aritmetisk blokk-feil case {idx}"
    print("[OK] Primitiver: CfL alpha-tabell, Rice/EG bypass, 4-bitstre og blokk-kanttilfeller")


def test_all_8_combinations() -> None:
    synth = generate_synthetic_test_image(256)

    for q in (1, 15, 50, 85, 98):
        res8 = compress_all_8_combinations(synth, quality=q, verify_roundtrip=True)
        for code, _, _, _ in COMBO_SPECS:
            r = res8[code]
            assert r.roundtrip_verified, f"Roundtrip feilet for {code} ved Q={q}"
            assert np.array_equal(decode_payload(r.payload), r.reconstructed)
        # CABAC (xx1) skal gi 100 % piksel-identisk rekonstruksjon som ikke-CABAC (xx0)
        for prefix in ("00", "10", "01", "11"):
            assert np.array_equal(res8[prefix + "0"].reconstructed, res8[prefix + "1"].reconstructed)
    print("[OK] Alle 8 kombinasjoner roundtrip-verifisert over Q=1..98 (+ CABAC piksel-identitet)")

    rng = np.random.default_rng(1234)
    edge_imgs = [
        ("odd_137x193", rng.integers(0, 256, size=(137, 193, 3), dtype=np.uint8)),
        ("flat_64x64", np.full((64, 64, 3), [120, 180, 90], dtype=np.uint8)),
        ("checker_96x64", ((np.indices((96, 64)).sum(axis=0) % 2) * 255).astype(np.uint8)[..., None].repeat(3, axis=2)),
    ]
    for name, img in edge_imgs:
        res8 = compress_all_8_combinations(img, quality=50, verify_roundtrip=True)
        for code, _, _, _ in COMBO_SPECS:
            assert res8[code].roundtrip_verified, f"Roundtrip feilet på {name} for {code}"
    print("[OK] Kanttilfeller (odd 137x193, flatt bilde, sjakkbrett) passert for alle 8 kombinasjoner")

    print("\n--- Hurtigoversikt ved Q=50 (256x256, alle 8 kombinasjoner) ---")
    for sname, img in generate_multiscene_suite(256):
        res8 = compress_all_8_combinations(img, quality=50, verify_roundtrip=True)
        b0 = res8["000"].total_bytes
        p0 = res8["000"].psnr_db
        parts = [
            f"{c}:{res8[c].total_bytes:>5}({(res8[c].total_bytes/b0-1)*100:+5.1f}%,{res8[c].psnr_db-p0:+.2f}dB)"
            for c, _, _, _ in COMBO_SPECS
        ]
        print(f"{sname.replace(chr(10), ' '):<22} | " + " ".join(parts[:4]))
        print(f"{'':<22} | " + " ".join(parts[4:]))

    print("\n[OK] ALLE tester passert 100 %!")


if __name__ == "__main__":
    test_primitives()
    test_all_8_combinations()
    sys.exit(0)
