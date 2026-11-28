"""
MROP dimensions (P, M_B, M_K) for a target compressed data size
"""

import numpy as np
from scipy.optimize import fsolve


def solve_epsilon_same_aa(N, Q, B, K, N_ratio=1.0, n=1.0, verbose=False):
    """
    Choose the MROP dimensions with the same compression factor epsilon for the antennas,
    the batches and the channels: P = eps*Q, M_B = eps/n*B, M_K = eps/n*K, such that the
    compressed data size P*(P-1)/2 * M_B * M_K is close to N * N_ratio.

    :param N: Number of image pixels.
    :type N: int
    :param Q: Number of antennas.
    :type Q: int
    :param B: Number of batches (snapshots) per channel.
    :type B: int
    :param K: Number of channels.
    :type K: int
    :param N_ratio: Target compressed data size relative to N, defaults to 1.0
    :type N_ratio: float, optional
    :param n: Ratio between the antenna and the batch/channel compression, defaults to 1.0
    :type n: float, optional
    :param verbose: If True, print the dimensions, defaults to False
    :type verbose: bool, optional

    :return: epsilon, P, M_B, M_K
    :rtype: Tuple[float, int, int, int]
    """
    # Polynomial from P_Q = eps*Q, M_B = eps/n*B, M_K = eps/n*K and D = N*N_ratio:
    # 0 = eps^4 - eps^3/Q - 2n^2*N*N_ratio/(Q^2*B*K)
    c = 2 * n**2 * N * N_ratio / (Q**2 * B * K)
    fun = lambda eps: eps**4 - eps**3 / Q - c
    epsilon = float(np.clip(fsolve(fun, c ** (1 / 4))[0], 0.0, 1.0))

    P_Q = min(max(2, int(np.round(epsilon * Q))), Q)
    M_K = min(max(1, int(np.round(epsilon / n * K))), K)

    # Back-solve M_B from P_Q*(P_Q-1)/2 * M_B * M_K = N * N_ratio
    mb_target = N * N_ratio / (P_Q * (P_Q - 1) / 2 * M_K)
    M_B_lo = min(max(1, int(np.floor(mb_target))), B)
    M_B_hi = min(max(1, int(np.ceil(mb_target))), B)
    D_lo = P_Q * (P_Q - 1) / 2 * M_B_lo * M_K
    D_hi = P_Q * (P_Q - 1) / 2 * M_B_hi * M_K
    M_B = M_B_lo if abs(D_lo - N * N_ratio) <= abs(D_hi - N * N_ratio) else M_B_hi

    D = P_Q * (P_Q - 1) / 2 * M_B * M_K
    if verbose:
        print(f"Q -> P_Q: {Q} -> {P_Q}; B -> M_B: {B} -> {M_B}; K -> M_K: {K} -> {M_K}")
        print(f"D = {D}; D/N = {D/N:.6f}; N_ratio = {N_ratio}")
    return epsilon, P_Q, M_B, M_K

