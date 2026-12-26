# Changelog

## 0.2.0

The matrix multiply and register product now use the packed words, and bad shapes are refused.

- Breaking: `ternary_matmul` returns `Option`.
- `xnor_popcount` uses bit operations instead of a per-lane loop.
- `GpuTritReg::get` past lane 15 reads zero instead of overflowing.
- `density_vs_f32` of an empty buffer is 0, not NaN.
- README says the 2-bit code differs from `ternary-types`.
- Licence is MIT, matching the LICENSE file.
