"""Quantizer numerical contract and fused-expert package layout."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'models'))
from nvfp4_quantize import E2M1, E4M3, nearest, quantize, stream_fused_experts
from safetensors_stream import SafeTensorIndex


def dequant(packed, scales, global_scale):
    q = np.empty((len(packed), packed.shape[1] * 2), dtype=np.uint8)
    q[:, ::2], q[:, 1::2] = packed & 15, packed >> 4
    return (E2M1[q & 7] * np.where(q & 8, -1, 1) *
            np.repeat(E4M3[scales], 16, axis=1) * global_scale)


class QuantizeTest(unittest.TestCase):
    def test_codebook_ties_and_zero(self):
        np.testing.assert_array_equal(nearest(np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5]), E2M1),
                                      [0, 2, 2, 4, 4, 6, 6])
        x = np.tile(np.r_[E2M1, -E2M1], (4, 1))
        p, s, g = quantize(x)
        np.testing.assert_allclose(dequant(p, s, g), x, atol=1e-6)
        p, s, g = quantize(np.zeros((4, 16)))
        np.testing.assert_array_equal(dequant(p, s, g), 0)
        self.assertTrue(np.all(E4M3[s] > 0))

    def test_mse_and_scalar_reference(self):
        x = np.random.default_rng(21).normal(size=(8, 64)).astype(np.float32)
        p, s, g = quantize(x)
        error = np.square(dequant(p, s, g) - x).sum()
        pm, sm, gm = quantize(x, 'mse')
        self.assertLessEqual(np.square(dequant(pm, sm, gm) - x).sum(), error)
        # Exhaustive independent scalar nearest-code reference for each value.
        for i, block in enumerate(x.reshape(-1, 16)):
            scale = float(E4M3[s.flat[i]]) * float(g)
            expected = []
            for value in block:
                code = min(range(8), key=lambda c: (abs(abs(float(value))/scale - float(E2M1[c])), c % 2))
                expected.append(np.copysign(float(E2M1[code]) * scale, value))
            np.testing.assert_allclose(dequant(p, s, g).reshape(-1,16)[i], expected, rtol=1e-6)

    def test_invalid(self):
        for x in (np.zeros((4, 15)), np.zeros((0,16)), np.full((4,16), np.nan), np.full((4,16), np.inf)):
            with self.assertRaises(ValueError): quantize(x)

    def test_streamed_experts_keep_gate_up_globals(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            x = np.random.default_rng(7).normal(size=(2, 8, 16)).astype(np.float32)
            x[:, 4:] *= 100
            bf = (x.view(np.uint32) >> 16).astype('<u2')
            h = json.dumps({'w': {'dtype':'BF16', 'shape':list(x.shape), 'data_offsets':[0,bf.nbytes]}}).encode()
            (p/'model.safetensors').write_bytes(struct.pack('<Q',len(h))+h+bf.tobytes())
            w = stream_fused_experts(SafeTensorIndex(p), 'w', p, split_gate_up=True)
            codes = Path(w.data_ranges[0].path).read_bytes()
            side = Path(w.scale_ranges[0].path).read_bytes()
            for e in range(2):
                c = np.frombuffer(codes[e*64:(e+1)*64], dtype=np.uint8).reshape(2,1,4,8).transpose(0,2,1,3).reshape(8,8)
                s = np.frombuffer(side[e*40:e*40+8], dtype=np.uint8).reshape(8,1)
                g = np.frombuffer(side[e*40+8:(e+1)*40], dtype='<f4')
                self.assertGreater(g[4], g[0]*10)
                original = (bf[e].astype(np.uint32)<<16).view(np.float32)
                for half in range(2):
                    expected = quantize(original[half*4:half*4+4])
                    np.testing.assert_array_equal(c[half*4:half*4+4], expected[0])
                    np.testing.assert_array_equal(s[half*4:half*4+4], expected[1])


if __name__ == '__main__': unittest.main()
