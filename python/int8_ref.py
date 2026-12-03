"""
Bit-accurate INT8 MatMul + Requantization reference matching rtl/kokoro_accel_top.v.
"""
import numpy as np


def int8_matmul_requant(act_int8: np.ndarray, wgt_int8: np.ndarray,
                        mult: int = 1, shift: int = 7, act_mode: int = 0) -> np.ndarray:
    """
    act_int8: (8, K) int8
    wgt_int8: (K, 8) int8
    Returns:  (8, 8) int8 matching quant_rescale.v
    """
    acc = act_int8.astype(np.int32) @ wgt_int8.astype(np.int32)
    if act_mode == 1:
        acc = np.where(acc < 0, 0, acc)
    elif act_mode == 2:
        acc = np.where(acc < 0, acc >> 3, acc)
    scaled = (acc.astype(np.int64) * int(mult)) >> int(shift)
    return np.clip(scaled, -128, 127).astype(np.int8)
