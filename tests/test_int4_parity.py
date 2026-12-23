import numpy as np
from synapse_quant.int4 import dequantize_int4


def test_int4_parity():
    weights = np.array([-7.0, -3.0, 0.0, 1.0, 4.0, 7.0, -1.0, 2.0], dtype=np.float32)
    scale = float(np.max(np.abs(weights)) / 7.0)
    q = np.clip(np.round(weights / scale), -8, 7).astype(np.int32)

    packed = np.uint32(0)
    for i, val in enumerate(q):
        nibble = np.uint32(int(val) & 0x0F)
        packed |= nibble << np.uint32(i * 4)

    reconstructed = dequantize_int4(np.array([packed], dtype=np.uint32), len(weights), scale)
    assert np.allclose(weights, reconstructed, atol=1e-6)
