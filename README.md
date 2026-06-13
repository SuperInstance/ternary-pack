# ternary-pack

Experimental 2-bit bit-packing of ternary {-1, 0, +1} values for GPU memory efficiency. Packs 16 trits per u32 register — a 16× density improvement over FP32 — with XNOR+popcount matrix multiply and Z₃ algebraic verification.

## Why It Matters

Memory bandwidth, not arithmetic, is the bottleneck for large neural network inference. Each ternary weight needs only log₂(3) ≈ 1.585 bits of information, but naive storage wastes an entire byte (8 bits) per trit. This crate implements 2-bit packing: 16 trits fit in a single 32-bit register, enabling:

- **16× memory compression** vs FP32 (32 bits → 2 bits per value)
- **GPU warp efficiency**: one u32 register holds 16 weight values for SIMD-parallel accumulation
- **XNOR+popcount matmul**: hardware-friendly bitwise operations replace floating-point multiply
- **Z₃ algebraic correctness**: verify that ternary addition and multiplication form a valid ring

## How It Works

### Encoding

Each trit maps to a 2-bit code:

| Trit | Value | Encoding |
|------|-------|----------|
| -1   | `NegOne` | `0b00` |
|  0   | `Zero`   | `0b01` |
| +1   | `PosOne` | `0b10` |
| —    | (unused)  | `0b11` |

### Packing

For $n$ trits, pack into $\lceil n/16 \rceil$ u32 words:

$$\text{word}_k = \sum_{j=0}^{15} \text{code}(t_{16k+j}) \cdot 4^j$$

**Storage:** $\lceil 2n/32 \rceil$ bytes = $n/16$ u32 words. For $n = 1024$: 256 bytes (vs 4096 bytes for FP32).

**Complexity:** O(n) pack, O(n) unpack.

### GPU Register (GpuTritReg)

A single u32 holding exactly 16 trits. Element access is bit-slicing:

$$\text{trit}_i = \left\lfloor \frac{\text{packed}}{4^i} \right\rfloor \bmod 4 \quad \text{(mapped to trit)}$$

### XNOR+Popcount Matmul

Ternary matrix multiply $C = A \times B$ where all entries ∈ {-1, 0, +1}:

$$C_{ij} = \sum_k A_{ik} \cdot B_{kj}$$

Each multiply is one of: add (+1·+1), subtract (-1·+1), or zero (any × 0). The sum collapses to counting agreements minus disagreements — expressible as XNOR followed by population count when using sign-magnitude encoding.

**Complexity:** O(rows_A × cols_B × cols_A) — same as dense matmul, but each inner step is an integer add/subtract instead of a floating-point multiply-accumulate.

### Z₃ Verification

The ternary values {-1, 0, +1} form a ring isomorphic to ℤ/3ℤ (integers mod 3):

| ⊕ | -1 | 0 | +1 |
|---|-----|---|-----|
| **-1** | +1 | -1 | 0 |
| **0** | -1 | 0 | +1 |
| **+1** | 0 | +1 | -1 |

`Z3Verifier` checks:
- **Closure**: all 9 sums ∈ {-1, 0, +1}
- **Associativity**: $(a \oplus b) \oplus c = a \oplus (b \oplus c)$ for all 27 triples
- **Distributivity**: $a \otimes (b \oplus c) = (a \otimes b) \oplus (a \otimes c)$ for all 27 triples

## Quick Start

```rust
use ternary_pack::*;

// Pack 64 trits into 4 u32 words
let values: Vec<Trit> = (0..64).map(|i| match i % 3 {
    0 => Trit::NegOne, 1 => Trit::Zero, _ => Trit::PosOne,
}).collect();
let packed = PackedTrits::pack(&values);
assert_eq!(packed.storage_bytes(), 256 / 16 * 4); // 4 words = 16 bytes
assert!((packed.density_vs_f32() - 16.0).abs() < 0.01);

// Lossless round-trip
let unpacked = packed.unpack();
assert_eq!(values, unpacked);

// GPU register: 16 trits in one u32
let reg = GpuTritReg::new([Trit::NegOne, Trit::Zero, Trit::PosOne, /* ...13 more */]);
let dot_product = reg.xnor_popcount(&reg);

// 2×2 ternary matrix multiply
let a = vec![Trit::PosOne, Trit::Zero, Trit::NegOne, Trit::PosOne];
let b = vec![Trit::PosOne, Trit::NegOne, Trit::Zero, Trit::PosOne];
let c = PackedTrits::ternary_matmul(&a, &b, 2, 2, 2);

// Z₃ ring verification
assert!(Z3Verifier::verify_tadd_closure());
assert!(Z3Verifier::verify_tmul_closure());
assert!(Z3Verifier::verify_tadd_associative());
assert!(Z3Verifier::verify_distributivity());
```

## API

| Type / Function | Description |
|---|---|
| `Trit` | Enum: `NegOne`, `Zero`, `PosOne` with 2-bit encoding |
| `PackedTrits::pack(&[Trit])` | Pack slice into u32 words |
| `PackedTrits::unpack()` | Recover trits from packed storage |
| `.density_vs_f32()` | Compression ratio (always 16.0×) |
| `PackedTrits::ternary_matmul(a, b, ...)` | Ternary matrix multiplication |
| `GpuTritReg::new([Trit; 16])` | 16 trits in one u32 register |
| `.xnor_popcount(&other)` | Inner product via bitwise ops |
| `Z3Verifier::tadd/tmul` | Ternary arithmetic in ℤ/3ℤ |
| `Z3Verifier::verify_*` | Ring axioms (closure, associativity, distributivity) |

## Architecture Notes

The packing scheme preserves the **γ + η = C** conservation structure at the bit level. The NegOne encoding (`00`) and PosOne encoding (`10`) differ in only the high bit, making polarity inversion (swapping γ ↔ η) a simple XOR with `0b10` across all lanes. The Zero encoding (`01`) acts as the neutral carrier — its XOR mask is identity, preserving the bit-level conserved quantity.

The unused `0b11` codeword serves as an error sentinel: any unpack producing `11` indicates memory corruption, enabling runtime integrity checks at zero overhead (a single mask-test per word).

## References

- Rastegari, S. et al. (2016). *XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks.* ECCV.
- Courbariaux, M. et al. (2016). *Binarized Neural Networks.* NeurIPS.
- Ma, S. et al. (2024). *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits.* arXiv:2402.17764.
- Lidl, R. & Pilz, G. (1998). *Applied Abstract Algebra.* 2nd ed. Springer. (Z₃ ring theory)

## License

Apache-2.0
