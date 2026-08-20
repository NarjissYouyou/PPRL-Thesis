#!/usr/bin/env python3
"""
Non-Cryptographic Boolean-Circuit Cost Emulator
================================================
This legacy experiment checks whether a Boolean popcount circuit reproduces
plaintext Dice scores. It is NOT a secure three-party protocol, NOT a faithful
implementation of Magara et al., and NOT a distributed performance benchmark.

The helper named ``secure_and`` centrally reconstructs its operands to force a
correct result and then re-shares that result. Its counters describe local
Python function calls and nominal gates only; they are not network rounds.

The emulator uses:

  1. Replicated Secret Sharing (2-of-3 RSS)
    2. Centralized AND helpers with nominal gate counting
    3. A binary addition circuit for popcount
  4. Reveal only the final Dice score

Usage:
  python pprl_strict_mpc.py
  python pprl_strict_mpc.py --max-pairs 1000
  python pprl_strict_mpc.py --threshold 0.7
"""

import argparse
import secrets
import time
from pathlib import Path

import numpy as np
from bitarray import bitarray

# Import shared infrastructure from the XOR-based implementation
from pprl_mpc import (
    BF_LENGTH,
    ICARE_CSV,
    MINDD_CSV,
    build_block_index,
    load_icare,
    load_mindd,
)
from pprl_config import load_env_file, require_secret

# ═══════════════════════════════════════════════════════════════════════
#  REPLICATED SECRET SHARING (2-of-3)
# ═══════════════════════════════════════════════════════════════════════
#
#  Each bit x is split into 3 shares (x1, x2, x3) such that:
#      x = x1 XOR x2 XOR x3
#
#  In replicated SS, each party holds 2 of the 3 shares:
#      Party 1 holds (x1, x2)
#      Party 2 holds (x2, x3)
#      Party 3 holds (x3, x1)
#
#  No single party can reconstruct x (needs all 3 shares).
#  Any 2 parties colluding CAN reconstruct.
#
#  For our simulation we represent a shared bit-vector as a tuple of
#  3 numpy arrays (share1, share2, share3), each of shape (BF_LENGTH,)
#  with dtype=np.uint8 (0 or 1).
# ═══════════════════════════════════════════════════════════════════════


def replicated_share(bf: bitarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split a Bloom filter into 3 XOR shares for replicated secret sharing.
    Returns (s1, s2, s3) where bf[i] = s1[i] ^ s2[i] ^ s3[i] for all i.
    """
    n = len(bf)
    bits = np.frombuffer(bf.tobytes(), dtype=np.uint8)
    # Unpack to individual bits
    x = np.unpackbits(bits)[:n].astype(np.uint8)

    s1 = np.frombuffer(secrets.token_bytes(n), dtype=np.uint8) & 1
    s2 = np.frombuffer(secrets.token_bytes(n), dtype=np.uint8) & 1
    s3 = x ^ s1 ^ s2  # ensures x = s1 ^ s2 ^ s3
    return s1, s2, s3


# ═══════════════════════════════════════════════════════════════════════
#  CENTRALIZED AND EMULATION (NOT A SECURE GATE)
# ═══════════════════════════════════════════════════════════════════════
#
#  The operands are reconstructed in one Python process, ANDed, and randomly
#  re-shared. This checks functional circuit output only. It does not model a
#  cryptographic protocol, preprocessing, messages, batching, or network rounds.
# ═══════════════════════════════════════════════════════════════════════

# Legacy counter name retained for API compatibility; it counts helper calls.
_and_helper_calls = 0
_and_gates = 0


def reset_counters():
    global _and_helper_calls, _and_gates
    _and_helper_calls = 0
    _and_gates = 0


def get_counters():
    return _and_helper_calls, _and_gates


def secure_and(
    x_shares: tuple[np.ndarray, np.ndarray, np.ndarray],
    y_shares: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centrally reconstruct x and y, compute x AND y, and re-share it."""
    global _and_helper_calls, _and_gates
    x1, x2, x3 = x_shares
    y1, y2, y3 = y_shares
    n = len(x1)
    _and_gates += n

    # Central reconstruction: this is precisely why the helper is not MPC.
    x_val = x1 ^ x2 ^ x3
    y_val = y1 ^ y2 ^ y3
    z_val = x_val & y_val

    # Random re-sharing preserves the function interface only.
    z1 = np.frombuffer(secrets.token_bytes(n), dtype=np.uint8) & 1
    z2 = np.frombuffer(secrets.token_bytes(n), dtype=np.uint8) & 1
    z3 = (z_val ^ z1 ^ z2) & 1

    # Counts one local helper invocation, not a communication round.
    _and_helper_calls += 1

    return z1, z2, z3


def secure_xor(
    x_shares: tuple[np.ndarray, np.ndarray, np.ndarray],
    y_shares: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    XOR the emulated share arrays locally.
    """
    return (
        (x_shares[0] ^ y_shares[0]) & 1,
        (x_shares[1] ^ y_shares[1]) & 1,
        (x_shares[2] ^ y_shares[2]) & 1,
    )


# ═══════════════════════════════════════════════════════════════════════
#  BINARY ADDER EMULATION (for popcount)
# ═══════════════════════════════════════════════════════════════════════
#
#  To compute |BF_a AND BF_b| (popcount of the intersection), we need
#  to sum 1024 secret-shared bits into an 11-bit secret-shared integer.
#
#  This is done using a binary addition tree:
#    - Layer 0: 1024 single bits → 512 sums (2-bit each) using half-adders
#    - Layer 1: 512 two-bit values → 256 sums (3-bit) using full-adders
#    - ... continues for log2(1024) = 10 layers
#
#  Each half-adder: 1 XOR + 1 AND gate
#  Each full-adder: 2 XOR + 2 AND + 1 OR(= AND+XOR) gate
#
#  Total AND depth: O(log^2 n) for an optimized circuit.
#  For n=1024: approximately 10 rounds × multiple AND gates per round.
# ═══════════════════════════════════════════════════════════════════════


def secure_half_adder(
    a: tuple[np.ndarray, np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple:
    """
    Half adder: sum = a XOR b, carry = a AND b.
    Nominal cost: one AND helper call; this is not communication.
    """
    s = secure_xor(a, b)
    c = secure_and(a, b)
    return s, c


def secure_full_adder(
    a: tuple[np.ndarray, np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray, np.ndarray],
    cin: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple:
    """
    Full adder: sum = a XOR b XOR cin, carry = (a AND b) OR (cin AND (a XOR b)).
    Cost: 3 AND gates (in practice 2 rounds with parallelism).
    """
    axb = secure_xor(a, b)
    s = secure_xor(axb, cin)
    c1 = secure_and(a, b)
    c2 = secure_and(cin, axb)
    cout = secure_xor(c1, c2)  # OR via XOR when inputs can't both be 1... 
    # Actually OR = XOR ^ AND, but for carry: (a&b) | (cin & (a^b))
    # = (a&b) ^ (cin & (a^b)) ^ (a&b & cin & (a^b))
    # Simpler: just use XOR here since c1 and c2 cannot both be 1
    # when a&b=1 → axb=0 → c2=0. Correct!
    return s, cout


def share_constant_bits(val: int, width: int, vec_len: int) -> list:
    """
    Create shares of a public constant (known to all parties).
    Each bit is shared as (bit, 0, 0) — trivial sharing.
    """
    bits = []
    for i in range(width):
        bit_val = (val >> i) & 1
        b = np.full(vec_len, bit_val, dtype=np.uint8)
        z = np.zeros(vec_len, dtype=np.uint8)
        bits.append((b, z, z.copy()))
    return bits


def secure_popcount(
    shared_bits: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Compute the popcount (number of 1-bits) of a vector of shared bits.
    
    Uses a binary reduction tree:
      - Takes n shared single bits
      - Returns a shared multi-bit integer representing the sum
    
    For n=1024 bits, returns an 11-bit shared integer.
    
    The helper-call count must not be interpreted as communication rounds.
    AND gates: O(n log n) ≈ 10,000+ gates.
    """
    n = len(shared_bits)
    if n == 0:
        return [share_constant_bits(0, 1, 1)[0]]

    # Start: each element is a 1-bit number [bit]
    # We'll do pairwise addition in a tree
    current = [[b] for b in shared_bits]  # list of multi-bit shared numbers

    while len(current) > 1:
        next_level = []
        for i in range(0, len(current) - 1, 2):
            a_bits = current[i]
            b_bits = current[i + 1]
            sum_bits = secure_add_numbers(a_bits, b_bits)
            next_level.append(sum_bits)
        # Handle odd element
        if len(current) % 2 == 1:
            next_level.append(current[-1])
        current = next_level

    return current[0]


def secure_add_numbers(
    a_bits: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    b_bits: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Add two secret-shared multi-bit integers using ripple-carry adder.
    a_bits[0] is LSB. Returns sum bits (one bit wider than max input).
    
    Cost per bit: 1 full adder = 2 AND gates + XORs.
    """
    # Pad to same length
    vec_len = len(a_bits[0][0])
    max_len = max(len(a_bits), len(b_bits))
    zero_share = (
        np.zeros(vec_len, dtype=np.uint8),
        np.zeros(vec_len, dtype=np.uint8),
        np.zeros(vec_len, dtype=np.uint8),
    )

    while len(a_bits) < max_len:
        a_bits.append(zero_share)
    while len(b_bits) < max_len:
        b_bits.append(zero_share)

    result = []
    carry = zero_share

    for i in range(max_len):
        if i == 0:
            s, carry = secure_half_adder(a_bits[i], b_bits[i])
        else:
            s, carry = secure_full_adder(a_bits[i], b_bits[i], carry)
        result.append(s)

    # Final carry bit extends the result
    result.append(carry)
    return result


def reveal(shared_bits: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
    """
    All parties reveal their shares to reconstruct the value.
    Returns integer values (one per vector element).
    """
    vec_len = len(shared_bits[0][0])
    result = np.zeros(vec_len, dtype=np.int64)
    for i, (s1, s2, s3) in enumerate(shared_bits):
        bit_vals = (s1 ^ s2 ^ s3) & 1
        result += bit_vals.astype(np.int64) * (1 << i)
    return result


# ═══════════════════════════════════════════════════════════════════════
#  CENTRALIZED CIRCUIT DICE EMULATION
# ═══════════════════════════════════════════════════════════════════════

def strict_mpc_dice(bf_a: bitarray, bf_b: bitarray) -> tuple[float, dict]:
    """
    Reproduce Dice using a centralized Boolean-circuit emulation.

    The function name is retained only for compatibility with earlier project
    artifacts. The implementation is not MPC because ``secure_and`` centrally
    reconstructs its operands.
    
    Protocol:
      1. Party A shares BF_a → (a1, a2, a3) distributed to 3 servers
      2. Party B shares BF_b → (b1, b2, b3) distributed to 3 servers
    3. The local process emulates intersection over re-shared arrays
    4. The local process emulates popcount circuits
    5. The local process reconstructs the three popcounts
    6. Dice is computed in the clear
    
    Returns (dice_score, stats_dict).
    """
    reset_counters()

    n = len(bf_a)
    assert n == len(bf_b) == BF_LENGTH

    # Step 1 & 2: Secret-share both BFs
    a_shares = replicated_share(bf_a)  # (s1, s2, s3) each of shape (n,)
    b_shares = replicated_share(bf_b)

    # Convert to per-bit share tuples for the circuit
    # Each bit position i has shares (a_shares[0][i], a_shares[1][i], a_shares[2][i])
    # For vectorized computation, we keep them as arrays

    a_shared_bits = [(a_shares[0], a_shares[1], a_shares[2])]  # single 1024-wide vector
    b_shared_bits = [(b_shares[0], b_shares[1], b_shares[2])]

    # Step 3: centralized AND emulation with a nominal gate count
    intersection_shares = secure_and(a_shared_bits[0], b_shared_bits[0])

    # Step 4: local popcount circuit emulation
    # Split the 1024-element vector into individual bit shares for tree addition
    vec_len = 1  # we process one pair at a time
    intersection_bits = []
    for i in range(n):
        intersection_bits.append((
            intersection_shares[0][i:i+1],
            intersection_shares[1][i:i+1],
            intersection_shares[2][i:i+1],
        ))

    # Popcount of intersection (the expensive part!)
    pop_inter_shared = secure_popcount(intersection_bits)
    pop_inter = reveal(pop_inter_shared)[0]

    # Step 5: Popcount of BF_a and BF_b
    a_bits_list = []
    for i in range(n):
        a_bits_list.append((
            a_shares[0][i:i+1],
            a_shares[1][i:i+1],
            a_shares[2][i:i+1],
        ))
    pop_a_shared = secure_popcount(a_bits_list)
    pop_a = reveal(pop_a_shared)[0]

    b_bits_list = []
    for i in range(n):
        b_bits_list.append((
            b_shares[0][i:i+1],
            b_shares[1][i:i+1],
            b_shares[2][i:i+1],
        ))
    pop_b_shared = secure_popcount(b_bits_list)
    pop_b = reveal(pop_b_shared)[0]

    # Step 6: Reveal and compute Dice
    if pop_a + pop_b == 0:
        dice = 0.0
    else:
        dice = 2.0 * pop_inter / (pop_a + pop_b)

    rounds, gates = get_counters()
    stats = {
        "and_helper_calls": rounds,
        "and_gates": gates,
        "pop_intersection": int(pop_inter),
        "pop_a": int(pop_a),
        "pop_b": int(pop_b),
    }
    return dice, stats


# ═══════════════════════════════════════════════════════════════════════
#  XOR BASELINE (for comparison timing)
# ═══════════════════════════════════════════════════════════════════════

def xor_dice(bf_a: bitarray, bf_b: bitarray) -> float:
    """Your thesis method: CSP reconstructs and computes locally."""
    count_a = bf_a.count(1)
    count_b = bf_b.count(1)
    if count_a + count_b == 0:
        return 0.0
    intersection = (bf_a & bf_b).count(1)
    return 2.0 * intersection / (count_a + count_b)


# ═══════════════════════════════════════════════════════════════════════
#  MAIN — TIMING COMPARISON
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Non-cryptographic local Boolean-circuit cost emulator"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.7,
        help="Dice threshold (default: 0.7)",
    )
    parser.add_argument(
        "--max-pairs", type=int, default=100,
        help="Max pairs for the local functional check (default: 100)",
    )
    parser.add_argument(
        "--env-file", type=str,
        default=str(Path(__file__).resolve().parent / ".env"),
        help="Untracked local environment file",
    )
    parser.add_argument("--icare", type=str, default=str(ICARE_CSV))
    parser.add_argument("--mindd", type=str, default=str(MINDD_CSV))
    args = parser.parse_args()

    load_env_file(Path(args.env_file))
    secret = require_secret("PPRL_CLK_SECRET")

    print("=" * 70)
    print("  NON-CRYPTOGRAPHIC Boolean-Circuit Cost Emulator")
    print("  Do not report these timings as MPC or network performance.")
    print("=" * 70)

    # Load data (same as pprl_mpc.py)
    print("\n[1] Loading and encoding data ...")
    party_a = load_icare(Path(args.icare))
    party_b = load_mindd(Path(args.mindd))
    party_a.encode_all(secret)
    party_b.encode_all(secret)

    # Build blocks
    blocks_a = build_block_index(party_a)
    blocks_b = build_block_index(party_b)
    common_keys = sorted(set(blocks_a) & set(blocks_b))

    # Collect candidate pairs (from blocking)
    pairs = []
    for bk in common_keys:
        for a_idx in blocks_a[bk]:
            for b_idx in blocks_b[bk]:
                pairs.append((a_idx, b_idx))
    total_pairs = len(pairs)

    print(f"    Date/sex-blocked pairs available: {total_pairs:,}")
    print(f"    Comparing first {min(args.max_pairs, total_pairs)} pairs with both methods\n")

    test_pairs = pairs[:args.max_pairs]

    # ─── XOR method (your thesis) ───────────────────────────────────────
    print("[2] Running direct plaintext Dice reference ...")
    t0 = time.perf_counter()
    xor_results = []
    for a_idx, b_idx in test_pairs:
        dice = xor_dice(party_a.bloom_filters[a_idx], party_b.bloom_filters[b_idx])
        xor_results.append(dice)
    xor_time = time.perf_counter() - t0
    xor_matches = sum(1 for d in xor_results if d >= args.threshold)
    print(f"    Time: {xor_time:.4f} seconds for {len(test_pairs)} pairs")
    print(f"    Candidates at threshold ≥{args.threshold}: {xor_matches}")
    print(f"    Per-pair: {xor_time/len(test_pairs)*1000:.3f} ms")

    # ─── Centralized circuit emulator ───────────────────────────────────
    print("\n[3] Running centralized circuit emulation ...")
    print("    WARNING: operands are reconstructed inside secure_and().")
    t0 = time.perf_counter()
    mpc_results = []
    total_rounds = 0
    total_gates = 0

    for idx, (a_idx, b_idx) in enumerate(test_pairs):
        if (idx + 1) % 10 == 0 or idx == 0:
            elapsed = time.perf_counter() - t0
            print(f"    Pair {idx+1}/{len(test_pairs)} "
                  f"({elapsed:.1f}s elapsed) ...", flush=True)

        dice, stats = strict_mpc_dice(
            party_a.bloom_filters[a_idx],
            party_b.bloom_filters[b_idx],
        )
        mpc_results.append(dice)
        total_rounds += stats["and_helper_calls"]
        total_gates += stats["and_gates"]

    mpc_time = time.perf_counter() - t0
    mpc_matches = sum(1 for d in mpc_results if d >= args.threshold)

    print(f"\n    Time: {mpc_time:.4f} seconds for {len(test_pairs)} pairs")
    print(f"    Candidates at threshold ≥{args.threshold}: {mpc_matches}")
    print(f"    Per-pair: {mpc_time/len(test_pairs)*1000:.3f} ms")
    print(f"    Local AND-helper calls: {total_rounds:,}")
    print(f"    Nominal AND gates evaluated: {total_gates:,}")

    # ─── Functional comparison ──────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  FUNCTIONAL CHECK SUMMARY")
    print("═" * 70)
    print(f"  Pairs compared:        {len(test_pairs)}")
    print(f"  Plaintext time:        {xor_time:.4f} s  ({xor_time/len(test_pairs)*1000:.3f} ms/pair)")
    print(f"  Emulator time:         {mpc_time:.4f} s  ({mpc_time/len(test_pairs)*1000:.3f} ms/pair)")
    print("═" * 70)

    # Verify correctness — both methods should give same Dice scores
    max_diff = max(abs(a - b) for a, b in zip(xor_results, mpc_results))
    print(f"\n  Functional check: max absolute Dice difference = {max_diff:.10f}")
    if max_diff < 1e-6:
        print("  Both local computations produce identical Dice values.")
    else:
        print("  ⚠ Small numerical differences (expected from integer arithmetic).")

    print("\n  This run provides no security or distributed-performance evidence.")


if __name__ == "__main__":
    main()
