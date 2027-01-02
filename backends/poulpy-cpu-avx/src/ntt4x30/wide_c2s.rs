//! Specialized AVX2 rank-1 standard-ring BSGS linear-transformation evaluator for prepared one-limb diagonals.
//!
//! Reads stock [`VmpPMat`](poulpy_hal::layouts::VmpPMat) automorphism keys and one-limb
//! [`CnvPVecR`](poulpy_hal::layouts::CnvPVecR) prepared diagonals directly (no key or diagonal repacking) and
//! reproduces [`ckks_linear_transformation_eval_self_into_derived`](poulpy_ckks::oep::ckks_linear_transformation_eval_self_into_derived)
//! / [`ckks_linear_transformation_eval_self_assign_derived`](poulpy_ckks::oep::ckks_linear_transformation_eval_self_assign_derived)
//! bit for bit across arbitrary ring degrees `n` (`64 <= n <= MAX_DEGREE`), `32 <= base2k <= 58`, baby/giant counts,
//! subring diagonal degrees `m <= n`, and whole-limb key geometries `(rows, dsize, width)`.
//!
//! Key techniques:
//! - Skewed limb stride `4 * n + 16` `u32` words to eliminate L1 cache set-associativity conflicts across limbs.
//! - Partial NTT (`forward_partial` / `extend_partial` / `inverse_partial`) on mask columns whenever every diagonal
//!   lives in a proper subring (`max_m < n`).
//! - Fused automorphism-on-forward (`forward_automorphism` / `forward_partial`) during baby-step preparation.
//! - Sequential-key-streaming block-major gadget switch directly over `VmpPMat` with bias-centered Montgomery
//!   accumulation, fused unrotated body addition, and 4-frequency AVX2 permutation (`p == 1 mod 4`) into the
//!   destination block with `_MM_HINT_T1` prefetching.
//! - Fused L1-tiled CRT + carry + ties-to-even normalization (`carry_normalize_tiled`), writing `dst` in place on
//!   `_assign` without an intermediate ciphertext copy.

use core::arch::x86_64::*;
use std::collections::HashMap;
use std::mem::size_of;

use bytemuck::cast_slice;
use poulpy_ckks::{
    CKKSCtBounds, CKKSLayout, SetCKKSInfos, SlotLayout,
    api::{LtDiagonalMeta, ckks_linear_transformation_output_layout},
};
use poulpy_core::{
    GLWEDiagonalProd, LinearTransformation,
    gadget::{cnv_offset_to_limb_offset, gglwe_product_accumulation_output_size, gglwe_product_output_size},
    layouts::{
        BsgsRotations, DiagonalOperand, GGLWEInfos, GLWEAutomorphismKeyPreparedBackendRef, GLWEInfos, GLWELayout,
        GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, LWEInfos, LinearTransformationPlan, TorusPrecision,
        digits_aligned, galois_at, galois_is_identity, prepared::GGLWEPreparedToBackendRef,
    },
    oep::gglwe_product_digit_output_size,
    reference::keyswitching::gglwe_product_limbs,
};
use poulpy_cpu_portable::kernels::ntt4x30::primes::{PrimeSet, Primes30};
use poulpy_hal::{
    execution::{SerialTaskExecutor, TaskExecutor},
    layouts::{Module, ScratchArena, Standard, ZnxView, ZnxViewMut},
};

use super::{
    packed::{self, PackedTable},
    tensor_fused::Ntt4x30AvxBackend,
};
use crate::hal_impl::take_host_typed;

const Q: [u32; 4] = Primes30::Q;
const MAX_SRC_LIMBS: usize = 31;
const MAX_DSIZE: usize = 32;
const MAX_OUT_LIMBS: usize = 64;
const LIMB_SKEW_WORDS: usize = 16;

type V = __m256i;

const fn inv_q(q: u32) -> u32 {
    // Every Primes30 modulus satisfies q == 1 mod 2^19, so q * (2 - q) == 1 mod 2^32.
    2u32.wrapping_sub(q)
}

const fn r2_q(q: u32) -> u32 {
    ((1u128 << 64) % q as u128) as u32
}

/// Four-lane block permutation for `p == 1 mod 4`: frequency block `4 * dest + lane` reads its 4 lanes from one
/// source block, rotated by `t = rev2(at & 3)` in bit-reversed 2-bit index order.
const PERM: [[i32; 8]; 4] = {
    let mut r = [[0; 8]; 4];
    let mut t = 0;
    while t < 4 {
        let mut i = 0;
        while i < 8 {
            let lane = ((((i >> 1) as u16).reverse_bits() >> 14) + t as u16) & 3;
            r[t][i] = ((lane.reverse_bits() >> 14) as i32) * 2 + (i & 1) as i32;
            i += 1;
        }
        t += 1;
    }
    r
};

#[inline(always)]
fn bitrev(x: u32, shift: u32) -> u32 {
    x.reverse_bits() >> shift
}

#[inline(always)]
fn pull(f: usize, p: u32, shift: u32, n_mask: u32) -> usize {
    let j = 2 * bitrev(f as u32, shift) + 1;
    bitrev((j.wrapping_mul(p) >> 1) & n_mask, shift) as usize
}

#[inline(always)]
fn odd_inv_u32(p: u32) -> u32 {
    let mut back = p;
    for _ in 0..4 {
        back = back.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(back)));
    }
    back
}

#[inline(always)]
unsafe fn prime(x: u32) -> V {
    unsafe { _mm256_set1_epi64x(x as i64) }
}

#[inline(always)]
unsafe fn pair(x: u32, y: u32) -> V {
    unsafe { _mm256_set1_epi64x((x as i64) | ((y as i64) << 32)) }
}

#[inline(always)]
unsafe fn high(x: V) -> V {
    unsafe { _mm256_srli_epi64::<32>(x) }
}

#[inline(always)]
unsafe fn fold(x: V, p: V) -> V {
    unsafe { _mm256_min_epu32(x, _mm256_sub_epi32(x, p)) }
}

#[inline(always)]
unsafe fn center(x: V, q: V) -> V {
    unsafe { _mm256_sub_epi32(x, _mm256_and_si256(q, _mm256_cmpgt_epi32(x, _mm256_srli_epi32::<1>(q)))) }
}

#[inline(always)]
unsafe fn interleave(a: V, b: V) -> V {
    unsafe { _mm256_blend_epi32::<0xaa>(high(a), b) }
}

/// Converts canonical `[0, q)` residues in low 32-bit halves to centered `x * 2^32 mod q` in `(-(q-1)/2, (q-1)/2]`.
#[inline(always)]
unsafe fn input_centered<const I: usize>(x: V) -> V {
    unsafe {
        let q = Q[I];
        let t = r2_q(q);
        let prod = _mm256_mul_epu32(x, prime(t));
        let m = _mm256_mul_epu32(x, prime(t.wrapping_mul(inv_q(q)).wrapping_neg()));
        let z = high(_mm256_add_epi64(prod, _mm256_mul_epu32(m, prime(q))));
        let p = prime(q);
        center(_mm256_min_epu32(z, _mm256_sub_epi32(z, p)), p)
    }
}

/// Signed Montgomery reduction `(a, b) * 2^-32 mod (Q[I], Q[J])` for signed sums `|T| < 2 * q * 2^32`.
#[inline(always)]
unsafe fn reduce_signed<const I: usize, const J: usize>(a: V, b: V) -> V {
    unsafe {
        let q = pair(Q[I], Q[J]);
        let qq = _mm256_add_epi32(q, q);
        let h = fold(_mm256_add_epi32(interleave(a, b), qq), qq);
        let ma = _mm256_mul_epu32(a, prime(inv_q(Q[I])));
        let mb = _mm256_mul_epu32(b, prime(inv_q(Q[J])));
        let u = interleave(_mm256_mul_epu32(ma, prime(Q[I])), _mm256_mul_epu32(mb, prime(Q[J])));
        fold(fold(_mm256_sub_epi32(_mm256_add_epi32(h, q), u), qq), q)
    }
}

/// Unsigned Montgomery reduction `(a, b) * 2^-32 mod Q` for two packed `[p0, p1, p2, p3]` frequencies (`0 <= T < 2*q*2^32`).
#[inline(always)]
unsafe fn reduce_unsigned_4p(a: V, b: V) -> V {
    unsafe {
        let q: V = core::mem::transmute([Q, Q]);
        let qq = _mm256_add_epi32(q, q);
        let inv: V = core::mem::transmute([Q.map(inv_q), Q.map(inv_q)]);
        let h = interleave(a, b);
        let ma = _mm256_mul_epu32(a, inv);
        let mb = _mm256_mul_epu32(b, high(inv));
        let u = interleave(_mm256_mul_epu32(ma, q), _mm256_mul_epu32(mb, high(q)));
        fold(fold(_mm256_sub_epi32(_mm256_add_epi32(h, q), u), qq), q)
    }
}

#[inline(always)]
unsafe fn split_4freqs(at: *const V) -> (V, V) {
    unsafe {
        let a = _mm256_loadu_si256(at);
        let b = _mm256_loadu_si256(at.add(1));
        let lo = _mm256_permute2x128_si256::<0x20>(a, b);
        let hi = _mm256_permute2x128_si256::<0x31>(a, b);
        (_mm256_unpacklo_epi64(lo, hi), _mm256_unpackhi_epi64(lo, hi))
    }
}

#[inline(always)]
unsafe fn combine_4freqs(p: V, q: V) -> [V; 2] {
    unsafe {
        let lo = _mm256_unpacklo_epi64(p, q);
        let hi = _mm256_unpackhi_epi64(p, q);
        [
            _mm256_permute2x128_si256::<0x20>(lo, hi),
            _mm256_permute2x128_si256::<0x31>(lo, hi),
        ]
    }
}

// ---------------------------------------------------------------------------
// One-limb prepared diagonal multiplication (arbitrary baby count & subring)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct DiagRef<'a> {
    baby_idx: usize,
    w: &'a [u32],
    shift: u32,
}

impl DiagRef<'_> {
    /// Montgomery-scaled residue `(w[j >> shift] * 2^32 * h) mod q`, duplicated into both 128-bit lanes.
    #[inline(always)]
    unsafe fn scaled_dup(self, j: usize, h: u64) -> V {
        unsafe {
            let at = self.w.as_ptr().add(4 * (j >> self.shift));
            let x: [u32; 4] = std::array::from_fn(|i| {
                let q = Q[i] as u64;
                let t = ((*at.add(i) as u64) << 32) % q;
                ((t * h) % q) as u32
            });
            core::mem::transmute([x, x])
        }
    }

    /// Montgomery-scaled residues for two consecutive frequencies `2 * i` and `2 * i + 1` (used when `gap == 0`).
    #[inline(always)]
    unsafe fn scaled_pair(self, i: usize, h: u64) -> V {
        unsafe {
            let load1 = |j: usize| -> [u32; 4] {
                let at = self.w.as_ptr().add(4 * (j >> self.shift));
                std::array::from_fn(|r| {
                    let q = Q[r] as u64;
                    let t = ((*at.add(r) as u64) << 32) % q;
                    ((t * h) % q) as u32
                })
            };
            core::mem::transmute([load1(2 * i), load1(2 * i + 1)])
        }
    }
}

#[inline(always)]
unsafe fn mult_k<const K: usize>(ptr: [*const V; K], i: usize, v: [V; K]) -> V {
    unsafe {
        let mut a = _mm256_setzero_si256();
        let mut b = _mm256_setzero_si256();
        for j in 0..K {
            let x = _mm256_loadu_si256(ptr[j].add(i));
            a = _mm256_add_epi64(a, _mm256_mul_epu32(x, v[j]));
            b = _mm256_add_epi64(b, _mm256_mul_epu32(high(x), high(v[j])));
        }
        reduce_unsigned_4p(a, b)
    }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn diagonal_limb_k<const K: usize>(
    n: usize,
    src: *const u32,
    col_off: usize,
    out: *mut u32,
    baby_step: usize,
    diags: &[DiagRef<'_>],
    h: u64,
    gap: u32,
) {
    unsafe {
        let ptr: [*const V; K] = std::array::from_fn(|b| src.add(diags[b].baby_idx * baby_step + col_off).cast::<V>());
        let dst = out.cast::<V>();
        if gap >= 1 {
            let run = 1usize << gap;
            let mut j = 0usize;
            while j < n {
                let v: [V; K] = std::array::from_fn(|b| diags[b].scaled_dup(j, h));
                for i in (j / 2)..((j + run) / 2) {
                    _mm256_storeu_si256(dst.add(i), mult_k::<K>(ptr, i, v));
                }
                j += run;
            }
        } else {
            for i in 0..n / 2 {
                let v: [V; K] = std::array::from_fn(|b| diags[b].scaled_pair(i, h));
                _mm256_storeu_si256(dst.add(i), mult_k::<K>(ptr, i, v));
            }
        }
    }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn diagonal_limb_general(
    n: usize,
    src: *const u32,
    col_off: usize,
    out: *mut u32,
    baby_step: usize,
    diags: &[DiagRef<'_>],
    h: u64,
    gap: u32,
) {
    unsafe {
        let q: V = core::mem::transmute([Q, Q]);
        let dst = out.cast::<V>();
        if gap >= 1 {
            let run = 1usize << gap;
            let mut j = 0usize;
            while j < n {
                for (chunk_idx, chunk) in diags.chunks(8).enumerate() {
                    let mut v = [_mm256_setzero_si256(); 8];
                    let mut ptrs = [core::ptr::null::<V>(); 8];
                    for (k, d) in chunk.iter().enumerate() {
                        v[k] = d.scaled_dup(j, h);
                        ptrs[k] = src.add(d.baby_idx * baby_step + col_off).cast::<V>();
                    }
                    for i in (j / 2)..((j + run) / 2) {
                        let mut a = _mm256_setzero_si256();
                        let mut b = _mm256_setzero_si256();
                        for k in 0..chunk.len() {
                            let x = _mm256_loadu_si256(ptrs[k].add(i));
                            a = _mm256_add_epi64(a, _mm256_mul_epu32(x, v[k]));
                            b = _mm256_add_epi64(b, _mm256_mul_epu32(high(x), high(v[k])));
                        }
                        let mut r = reduce_unsigned_4p(a, b);
                        if chunk_idx > 0 {
                            r = fold(_mm256_add_epi32(_mm256_loadu_si256(dst.add(i)), r), q);
                        }
                        _mm256_storeu_si256(dst.add(i), r);
                    }
                }
                j += run;
            }
        } else {
            for (chunk_idx, chunk) in diags.chunks(8).enumerate() {
                let mut ptrs = [core::ptr::null::<V>(); 8];
                for (k, d) in chunk.iter().enumerate() {
                    ptrs[k] = src.add(d.baby_idx * baby_step + col_off).cast::<V>();
                }
                for i in 0..n / 2 {
                    let mut a = _mm256_setzero_si256();
                    let mut b = _mm256_setzero_si256();
                    for (k, d) in chunk.iter().enumerate() {
                        let v = d.scaled_pair(i, h);
                        let x = _mm256_loadu_si256(ptrs[k].add(i));
                        a = _mm256_add_epi64(a, _mm256_mul_epu32(x, v));
                        b = _mm256_add_epi64(b, _mm256_mul_epu32(high(x), high(v)));
                    }
                    let mut r = reduce_unsigned_4p(a, b);
                    if chunk_idx > 0 {
                        r = fold(_mm256_add_epi32(_mm256_loadu_si256(dst.add(i)), r), q);
                    }
                    _mm256_storeu_si256(dst.add(i), r);
                }
            }
        }
    }
}

#[inline(always)]
fn diagonal_limb(n: usize, src: *const u32, col_off: usize, out: *mut u32, baby_step: usize, diags: &[DiagRef<'_>], h: u64) {
    let gap = diags.iter().map(|d| d.shift).min().unwrap_or(0);
    unsafe {
        match diags.len() {
            1 => diagonal_limb_k::<1>(n, src, col_off, out, baby_step, diags, h, gap),
            2 => diagonal_limb_k::<2>(n, src, col_off, out, baby_step, diags, h, gap),
            3 => diagonal_limb_k::<3>(n, src, col_off, out, baby_step, diags, h, gap),
            4 => diagonal_limb_k::<4>(n, src, col_off, out, baby_step, diags, h, gap),
            _ => diagonal_limb_general(n, src, col_off, out, baby_step, diags, h, gap),
        }
    }
}

// ---------------------------------------------------------------------------
// Block-major gadget switch directly over stock canonical VmpPMat
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SwitchKey<'a> {
    raw: &'a [u32],
    p: u32,
    rows: usize,
    dsize: usize,
    width: usize,
    out_size: usize,
    src_limbs: usize,
    reach: [usize; MAX_DSIZE],
    common_end: usize,
}

impl<'a> SwitchKey<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        raw: &'a [u32],
        p: u32,
        rows: usize,
        dsize: usize,
        width: usize,
        out_size: usize,
        src_limbs: usize,
        product_limbs: usize,
    ) -> Self {
        let mut reach = [0usize; MAX_DSIZE];
        let mut common_end = out_size;
        let skip = dsize.saturating_sub(src_limbs);
        for (di, slot) in reach.iter_mut().enumerate().take(dsize) {
            if di < skip {
                *slot = 0;
                continue;
            }
            let r = if di == 0 || dsize == 1 {
                out_size.min(width)
            } else {
                gglwe_product_digit_output_size(out_size, width, dsize, di, product_limbs).min(width.saturating_sub(di))
            };
            *slot = r;
            common_end = common_end.min(r);
        }
        Self {
            raw,
            p,
            rows,
            dsize,
            width,
            out_size,
            src_limbs,
            reach,
            common_end,
        }
    }
}

/// Evaluates one prime pair `(I, J)` of a block's gadget product directly against stock canonical `VmpPMat`.
///
/// `x` holds `dsize * rows` centered Montgomery-scaled input pairs (`x[di * rows + j]`), with `0` for `h >= src_limbs`.
/// Because `VmpPMat` stores canonical `[0, q)` residues, we add `bias = -((x >> 1) * q)` per active input so each
/// term `x * key - (x >> 1) * q` has magnitude `<= q^2 / 4 + q`, guaranteeing `|sum| < 2 * q * 2^32` for up to 31
/// active input limbs.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn switch_plane_const<const I: usize, const J: usize, const R: usize, const D: usize>(
    x: &[[V; 2]; MAX_SRC_LIMBS + MAX_DSIZE],
    mat: *const V,
    key: &SwitchKey<'_>,
    dst: *mut V,
) {
    unsafe {
        let zero = _mm256_setzero_si256();
        let qi = prime(Q[I]);
        let qj = prime(Q[J]);
        let mut bias = [[zero; 2]; D];
        let mut total_bias = [zero; 2];
        for di in 0..D {
            let mut b0 = zero;
            let mut b1 = zero;
            for j in 0..R {
                let h = j * D + D - 1 - di;
                if h < key.src_limbs {
                    let [a, t] = *x.get_unchecked(di * R + j);
                    b0 = _mm256_sub_epi64(b0, _mm256_mul_epi32(_mm256_srai_epi32::<1>(a), qi));
                    b1 = _mm256_sub_epi64(b1, _mm256_mul_epi32(_mm256_srai_epi32::<1>(t), qj));
                }
            }
            bias[di] = [b0, b1];
            total_bias[0] = _mm256_add_epi64(total_bias[0], b0);
            total_bias[1] = _mm256_add_epi64(total_bias[1], b1);
        }

        // Fast bulk region: every digit `di in 0..D` contributes to output limb `k`.
        for k in 0..key.common_end {
            let mut a0 = total_bias[0];
            let mut b0 = total_bias[1];
            let mut a1 = total_bias[0];
            let mut b1 = total_bias[1];
            for di in 0..D {
                let row_ptr = mat.add((k + di) * 2 * R);
                for j in 0..R {
                    let [xv, tv] = *x.get_unchecked(di * R + j);
                    let k0 = _mm256_loadu_si256(row_ptr.add(j));
                    let k1 = _mm256_loadu_si256(row_ptr.add(R + j));
                    a0 = _mm256_add_epi64(a0, _mm256_mul_epi32(xv, k0));
                    b0 = _mm256_add_epi64(b0, _mm256_mul_epi32(tv, high(k0)));
                    a1 = _mm256_add_epi64(a1, _mm256_mul_epi32(xv, k1));
                    b1 = _mm256_add_epi64(b1, _mm256_mul_epi32(tv, high(k1)));
                }
            }
            *dst.add(2 * k) = reduce_signed::<I, J>(a0, b0);
            *dst.add(2 * k + 1) = reduce_signed::<I, J>(a1, b1);
        }

        // Tail limbs: check exact per-digit reach (`gglwe_product_digit_output_size`).
        for k in key.common_end..key.out_size {
            let mut a0 = zero;
            let mut b0 = zero;
            let mut a1 = zero;
            let mut b1 = zero;
            for di in 0..D {
                if k >= key.reach[di] {
                    continue;
                }
                a0 = _mm256_add_epi64(a0, bias[di][0]);
                b0 = _mm256_add_epi64(b0, bias[di][1]);
                a1 = _mm256_add_epi64(a1, bias[di][0]);
                b1 = _mm256_add_epi64(b1, bias[di][1]);
                let row_ptr = mat.add((k + di) * 2 * R);
                for j in 0..R {
                    let [xv, tv] = *x.get_unchecked(di * R + j);
                    let k0 = _mm256_loadu_si256(row_ptr.add(j));
                    let k1 = _mm256_loadu_si256(row_ptr.add(R + j));
                    a0 = _mm256_add_epi64(a0, _mm256_mul_epi32(xv, k0));
                    b0 = _mm256_add_epi64(b0, _mm256_mul_epi32(tv, high(k0)));
                    a1 = _mm256_add_epi64(a1, _mm256_mul_epi32(xv, k1));
                    b1 = _mm256_add_epi64(b1, _mm256_mul_epi32(tv, high(k1)));
                }
            }
            *dst.add(2 * k) = reduce_signed::<I, J>(a0, b0);
            *dst.add(2 * k + 1) = reduce_signed::<I, J>(a1, b1);
        }
    }
}

#[inline(always)]
unsafe fn product_const<const R: usize, const D: usize>(
    n: usize,
    stride: usize,
    src: *const u32,
    key: &SwitchKey<'_>,
    block: usize,
    out0: *mut V,
    out1: *mut V,
) {
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut x0 = [[zero; 2]; MAX_SRC_LIMBS + MAX_DSIZE];
        let mut x1 = [[zero; 2]; MAX_SRC_LIMBS + MAX_DSIZE];
        for di in 0..D {
            for j in 0..R {
                let h = j * D + D - 1 - di;
                if h < key.src_limbs {
                    let (lo, hi) = split_4freqs(src.add(h * stride + block * 16).cast());
                    let at = di * R + j;
                    *x0.get_unchecked_mut(at) = [input_centered::<0>(lo), input_centered::<1>(high(lo))];
                    *x1.get_unchecked_mut(at) = [input_centered::<2>(hi), input_centered::<3>(high(hi))];
                }
            }
        }
        let m0 = (key.raw.as_ptr() as *const V).add(block * key.width * 2 * R);
        let m1 = m0.add((n / 4) * key.width * 2 * R);
        switch_plane_const::<0, 1, R, D>(&x0, m0, key, out0);
        switch_plane_const::<2, 3, R, D>(&x1, m1, key, out1);
    }
}

/// Generic fallback for arbitrary `(rows, dsize)` (`src_limbs <= 31`, `dsize <= 32`).
#[inline(always)]
unsafe fn switch_plane_generic<const I: usize, const J: usize>(
    x: &[[V; 2]; MAX_SRC_LIMBS],
    di_start: &[usize; MAX_DSIZE + 1],
    di_row_end: &[usize; MAX_DSIZE],
    mat: *const V,
    key: &SwitchKey<'_>,
    dst: *mut V,
) {
    unsafe {
        let zero = _mm256_setzero_si256();
        let qi = prime(Q[I]);
        let qj = prime(Q[J]);
        let dsize = key.dsize;
        let rows = key.rows;
        let skip = dsize.saturating_sub(key.src_limbs);

        let mut bias = [[zero; 2]; MAX_DSIZE];
        let mut total_bias = [zero; 2];
        for di in skip..dsize {
            let mut b0 = zero;
            let mut b1 = zero;
            for idx in di_start[di]..di_start[di + 1] {
                let [a, t] = *x.get_unchecked(idx);
                b0 = _mm256_sub_epi64(b0, _mm256_mul_epi32(_mm256_srai_epi32::<1>(a), qi));
                b1 = _mm256_sub_epi64(b1, _mm256_mul_epi32(_mm256_srai_epi32::<1>(t), qj));
            }
            bias[di] = [b0, b1];
            total_bias[0] = _mm256_add_epi64(total_bias[0], b0);
            total_bias[1] = _mm256_add_epi64(total_bias[1], b1);
        }

        for k in 0..key.common_end {
            let mut a0 = total_bias[0];
            let mut b0 = total_bias[1];
            let mut a1 = total_bias[0];
            let mut b1 = total_bias[1];
            for di in skip..dsize {
                let base = di_start[di];
                let row_end = di_row_end[di];
                let row_ptr = mat.add((k + di) * 2 * rows);
                for j in 0..row_end {
                    let [xv, tv] = *x.get_unchecked(base + j);
                    let k0 = _mm256_loadu_si256(row_ptr.add(j));
                    let k1 = _mm256_loadu_si256(row_ptr.add(rows + j));
                    a0 = _mm256_add_epi64(a0, _mm256_mul_epi32(xv, k0));
                    b0 = _mm256_add_epi64(b0, _mm256_mul_epi32(tv, high(k0)));
                    a1 = _mm256_add_epi64(a1, _mm256_mul_epi32(xv, k1));
                    b1 = _mm256_add_epi64(b1, _mm256_mul_epi32(tv, high(k1)));
                }
            }
            *dst.add(2 * k) = reduce_signed::<I, J>(a0, b0);
            *dst.add(2 * k + 1) = reduce_signed::<I, J>(a1, b1);
        }

        for k in key.common_end..key.out_size {
            let mut a0 = zero;
            let mut b0 = zero;
            let mut a1 = zero;
            let mut b1 = zero;
            for di in skip..dsize {
                if k >= key.reach[di] {
                    continue;
                }
                a0 = _mm256_add_epi64(a0, bias[di][0]);
                b0 = _mm256_add_epi64(b0, bias[di][1]);
                a1 = _mm256_add_epi64(a1, bias[di][0]);
                b1 = _mm256_add_epi64(b1, bias[di][1]);
                let base = di_start[di];
                let row_end = di_row_end[di];
                let row_ptr = mat.add((k + di) * 2 * rows);
                for j in 0..row_end {
                    let [xv, tv] = *x.get_unchecked(base + j);
                    let k0 = _mm256_loadu_si256(row_ptr.add(j));
                    let k1 = _mm256_loadu_si256(row_ptr.add(rows + j));
                    a0 = _mm256_add_epi64(a0, _mm256_mul_epi32(xv, k0));
                    b0 = _mm256_add_epi64(b0, _mm256_mul_epi32(tv, high(k0)));
                    a1 = _mm256_add_epi64(a1, _mm256_mul_epi32(xv, k1));
                    b1 = _mm256_add_epi64(b1, _mm256_mul_epi32(tv, high(k1)));
                }
            }
            *dst.add(2 * k) = reduce_signed::<I, J>(a0, b0);
            *dst.add(2 * k + 1) = reduce_signed::<I, J>(a1, b1);
        }
    }
}

#[inline(always)]
unsafe fn product_generic(
    n: usize,
    stride: usize,
    src: *const u32,
    key: &SwitchKey<'_>,
    block: usize,
    out0: *mut V,
    out1: *mut V,
) {
    unsafe {
        let zero = _mm256_setzero_si256();
        let dsize = key.dsize;
        let rows = key.rows;
        let skip = dsize.saturating_sub(key.src_limbs);
        let mut x0 = [[zero; 2]; MAX_SRC_LIMBS];
        let mut x1 = [[zero; 2]; MAX_SRC_LIMBS];
        let mut di_start = [0usize; MAX_DSIZE + 1];
        let mut di_row_end = [0usize; MAX_DSIZE];
        let mut cursor = 0usize;
        for di in 0..dsize {
            di_start[di] = cursor;
            if di < skip {
                di_row_end[di] = 0;
                continue;
            }
            let row_end = ((key.src_limbs + di) / dsize).min(rows);
            di_row_end[di] = row_end;
            for j in 0..row_end {
                let h = j * dsize + dsize - 1 - di;
                let (lo, hi) = split_4freqs(src.add(h * stride + block * 16).cast());
                *x0.get_unchecked_mut(cursor + j) = [input_centered::<0>(lo), input_centered::<1>(high(lo))];
                *x1.get_unchecked_mut(cursor + j) = [input_centered::<2>(hi), input_centered::<3>(high(hi))];
            }
            cursor += row_end;
        }
        di_start[dsize] = cursor;
        let m0 = (key.raw.as_ptr() as *const V).add(block * key.width * 2 * rows);
        let m1 = m0.add((n / 4) * key.width * 2 * rows);
        switch_plane_generic::<0, 1>(&x0, &di_start, &di_row_end, m0, key, out0);
        switch_plane_generic::<2, 3>(&x1, &di_start, &di_row_end, m1, key, out1);
    }
}

/// Applies one block's switch, fusing body add + automorphism permutation + modular accumulate when `ROT == true`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_block<const ROT: bool>(
    n: usize,
    stride: usize,
    body_limbs: usize,
    body: *const u32,
    key: &SwitchKey<'_>,
    dst: *mut u32,
    b: usize,
    dest: usize,
    ix: V,
    prod0: *const V,
    prod1: *const V,
) {
    let _ = n;
    unsafe {
        let q: V = core::mem::transmute([Q, Q]);
        let q2 = _mm256_add_epi32(q, q);
        for k in 0..key.out_size {
            for c in 0..2 {
                let h = 2 * k + c;
                let t = dst.add(h * stride + 16 * dest).cast::<V>();
                let (mut p, mut r) = (*prod0.add(h), *prod1.add(h));
                if ROT {
                    if c == 0 && k < body_limbs {
                        let (e, f) = split_4freqs(body.add(k * stride + 16 * b).cast());
                        p = _mm256_add_epi32(p, e);
                        r = _mm256_add_epi32(r, f);
                    }
                    p = _mm256_permutevar8x32_epi32(p, ix);
                    r = _mm256_permutevar8x32_epi32(r, ix);
                }
                let v = combine_4freqs(p, r);
                for (j, &vj) in v.iter().enumerate() {
                    let y = if ROT {
                        fold(fold(_mm256_add_epi32(_mm256_loadu_si256(t.add(j)), vj), q2), q)
                    } else {
                        vj
                    };
                    _mm256_storeu_si256(t.add(j), y);
                }
            }
        }
    }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn direct_block_const<const R: usize, const D: usize, const ROT: bool>(
    n: usize,
    shift: u32,
    n_mask: u32,
    stride: usize,
    body_limbs: usize,
    src: *const u32,
    key: &SwitchKey<'_>,
    dst: *mut u32,
    body: *const u32,
    b: usize,
    back: u32,
) {
    unsafe {
        let dest = if ROT { pull(4 * b, back, shift, n_mask) >> 2 } else { b };
        let at = if ROT { pull(4 * dest, key.p, shift, n_mask) } else { 4 * b };
        let ix: V = core::mem::transmute(PERM[((at as u16).reverse_bits() >> 14) as usize]);
        let next_b = (b + 1) & ((n >> 2) - 1);
        if ROT {
            for i in 0..(2 * key.out_size) {
                _mm_prefetch::<_MM_HINT_T1>(dst.add(i * stride + dest * 16).cast());
            }
            for i in 0..body_limbs {
                _mm_prefetch::<_MM_HINT_T1>(body.add(i * stride + b * 16).cast());
            }
        }
        for i in 0..key.src_limbs {
            _mm_prefetch::<_MM_HINT_T1>(src.add(i * stride + next_b * 16).cast());
        }
        let mut prod0 = core::mem::MaybeUninit::<[V; 2 * MAX_OUT_LIMBS]>::uninit();
        let mut prod1 = core::mem::MaybeUninit::<[V; 2 * MAX_OUT_LIMBS]>::uninit();
        let p0 = prod0.as_mut_ptr().cast::<V>();
        let p1 = prod1.as_mut_ptr().cast::<V>();
        product_const::<R, D>(n, stride, src, key, b, p0, p1);
        finish_block::<ROT>(n, stride, body_limbs, body, key, dst, b, dest, ix, p0, p1);
    }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn direct_block_generic<const ROT: bool>(
    n: usize,
    shift: u32,
    n_mask: u32,
    stride: usize,
    body_limbs: usize,
    src: *const u32,
    key: &SwitchKey<'_>,
    dst: *mut u32,
    body: *const u32,
    b: usize,
    back: u32,
) {
    unsafe {
        let dest = if ROT { pull(4 * b, back, shift, n_mask) >> 2 } else { b };
        let at = if ROT { pull(4 * dest, key.p, shift, n_mask) } else { 4 * b };
        let ix: V = core::mem::transmute(PERM[((at as u16).reverse_bits() >> 14) as usize]);
        let next_b = (b + 1) & ((n >> 2) - 1);
        if ROT {
            for i in 0..(2 * key.out_size) {
                _mm_prefetch::<_MM_HINT_T1>(dst.add(i * stride + dest * 16).cast());
            }
            for i in 0..body_limbs {
                _mm_prefetch::<_MM_HINT_T1>(body.add(i * stride + b * 16).cast());
            }
        }
        for i in 0..key.src_limbs {
            _mm_prefetch::<_MM_HINT_T1>(src.add(i * stride + next_b * 16).cast());
        }
        let mut prod0 = core::mem::MaybeUninit::<[V; 2 * MAX_OUT_LIMBS]>::uninit();
        let mut prod1 = core::mem::MaybeUninit::<[V; 2 * MAX_OUT_LIMBS]>::uninit();
        let p0 = prod0.as_mut_ptr().cast::<V>();
        let p1 = prod1.as_mut_ptr().cast::<V>();
        product_generic(n, stride, src, key, b, p0, p1);
        finish_block::<ROT>(n, stride, body_limbs, body, key, dst, b, dest, ix, p0, p1);
    }
}

#[allow(clippy::too_many_arguments)]
fn direct_switch<E: TaskExecutor, const ROT: bool>(
    n: usize,
    stride: usize,
    body_limbs: usize,
    src: &[u32],
    key: &SwitchKey<'_>,
    dst: &mut [u32],
    body: &[u32],
) {
    let shift = 32 - n.ilog2();
    let n_mask = (n - 1) as u32;
    let back = odd_inv_u32(key.p);
    let blocks = n / 4;
    let chunk = 8usize.min(blocks).max(1);
    let tasks = blocks.div_ceil(chunk);
    let src_addr = src.as_ptr() as usize;
    let dst_addr = dst.as_mut_ptr() as usize;
    let body_addr = body.as_ptr() as usize;

    macro_rules! dispatch {
        ($r:literal, $d:literal) => {
            E::for_each(tasks, |t| {
                let start = t * chunk;
                let end = (start + chunk).min(blocks);
                for b in start..end {
                    unsafe {
                        direct_block_const::<$r, $d, ROT>(
                            n,
                            shift,
                            n_mask,
                            stride,
                            body_limbs,
                            src_addr as *const u32,
                            key,
                            dst_addr as *mut u32,
                            body_addr as *const u32,
                            b,
                            back,
                        );
                    }
                }
            })
        };
    }

    match (key.rows, key.dsize) {
        (3, 8) => dispatch!(3, 8),
        (5, 5) => dispatch!(5, 5),
        (7, 4) => dispatch!(7, 4),
        (4, 7) => dispatch!(4, 7),
        (4, 6) => dispatch!(4, 6),
        (6, 4) => dispatch!(6, 4),
        (4, 5) => dispatch!(4, 5),
        (3, 7) => dispatch!(3, 7),
        (3, 6) => dispatch!(3, 6),
        (2, 8) => dispatch!(2, 8),
        _ => E::for_each(tasks, |t| {
            let start = t * chunk;
            let end = (start + chunk).min(blocks);
            for b in start..end {
                unsafe {
                    direct_block_generic::<ROT>(
                        n,
                        shift,
                        n_mask,
                        stride,
                        body_limbs,
                        src_addr as *const u32,
                        key,
                        dst_addr as *mut u32,
                        body_addr as *const u32,
                        b,
                        back,
                    );
                }
            }
        }),
    }
}

// ---------------------------------------------------------------------------
// Public OEP entry points (`tmp_bytes`, `eval_self_into`, `eval_self_assign`)
// ---------------------------------------------------------------------------

fn fast_scratch_bytes<BE: Ntt4x30AvxBackend>(n: usize, l: usize, babies: usize, acc_limbs: usize) -> usize
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut + poulpy_hal::api::HostBufMut<'a>,
{
    let stride = 4 * n + LIMB_SKEW_WORDS;
    let u32_words = (2 * babies * l + 2 * acc_limbs + 3 * l) * stride;
    let i64_words = 2 * l * n;
    BE::scratch_aligned(u32_words * size_of::<u32>()) + BE::scratch_aligned(i64_words * size_of::<i64>())
}

/// Scratch upper bound for [`try_eval_self_into`] / [`try_eval_self_assign`], or `0` if ineligible.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_self_fast_tmp_bytes<BE, C, D, K>(
    module: &Module<BE>,
    streamed: bool,
    ct: &C,
    diagonal: &D,
    plan: &LinearTransformationPlan,
    key: &K,
) -> usize
where
    BE: Ntt4x30AvxBackend,
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut + poulpy_hal::api::HostBufMut<'a>,
    C: CKKSCtBounds,
    D: GLWEInfos,
    K: GGLWEInfos,
{
    let n = ct.n().as_usize();
    let base2k = ct.base2k().as_usize();
    if streamed
        || ct.rank().as_usize() != 1
        || diagonal.rank().as_usize() != 0
        || plan.rotations != BsgsRotations::PerRotation
        || ct.slot_layout() != SlotLayout::Full
        || diagonal.base2k() != ct.base2k()
        || diagonal.size() != 1
        || !(32..=58).contains(&base2k)
        || !n.is_power_of_two()
        || !(64..=packed::MAX_DEGREE).contains(&n)
        || n > module.n()
    {
        return 0;
    }
    let l = ct.max_size().max(ct.size());
    if l == 0 || l > MAX_SRC_LIMBS {
        return 0;
    }
    let babies = plan.baby_galois.len().max(1);
    let acc_limbs = key.size().max(l + 2).min(MAX_OUT_LIMBS);
    fast_scratch_bytes::<BE>(n, l, babies, acc_limbs)
}

struct KeySpec<'a, BE: Ntt4x30AvxBackend + 'a>
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef + 'a,
    for<'x> BE::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    for<'x> BE::BufMut<'x>: poulpy_hal::layouts::HostDataMut + poulpy_hal::api::HostBufMut<'x>,
{
    ak: GLWEAutomorphismKeyPreparedBackendRef<'a, BE, Standard>,
    p: u32,
    rows: usize,
    dsize: usize,
    width: usize,
    out_size: usize,
    src_limbs: usize,
    product_limbs: usize,
}

impl<'a, BE: Ntt4x30AvxBackend + 'a> KeySpec<'a, BE>
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef + 'a,
    for<'x> BE::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    for<'x> BE::BufMut<'x>: poulpy_hal::layouts::HostDataMut + poulpy_hal::api::HostBufMut<'x>,
{
    fn with_switch_key<R>(&self, f: impl FnOnce(&SwitchKey<'_>) -> R) -> R {
        let ak_ref = &self.ak;
        let kref = GGLWEPreparedToBackendRef::<BE, Standard>::to_backend_ref(&ak_ref);
        let raw: &[u32] = cast_slice(kref.data().raw());
        let sk = SwitchKey::new(
            raw,
            self.p,
            self.rows,
            self.dsize,
            self.width,
            self.out_size,
            self.src_limbs,
            self.product_limbs,
        );
        f(&sk)
    }
}

struct PreparedEval<'a, BE: Ntt4x30AvxBackend + 'a>
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef + 'a,
    for<'x> BE::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    for<'x> BE::BufMut<'x>: poulpy_hal::layouts::HostDataMut + poulpy_hal::api::HostBufMut<'x>,
{
    n: usize,
    base2k: usize,
    src_k: usize,
    l: usize,
    res_log_budget: usize,
    res_log_delta: usize,
    res_k: usize,
    res_size: usize,
    cnv_offset_lo: i64,
    out_meta: poulpy_ckks::GLWEPlaintextMeta,
    partial_m: Option<usize>,
    baby_id_idx: Option<usize>,
    baby_keys: Vec<Option<KeySpec<'a, BE>>>,
    giant_steps: Vec<(Option<KeySpec<'a, BE>>, Vec<DiagRef<'a>>)>,
    giant_lazy_size: usize,
    acc_limbs: usize,
}

#[allow(clippy::too_many_arguments)]
fn check_and_prepare<'a, BE, Dst, Src, P, H>(
    module: &Module<BE>,
    dst: &Dst,
    src: &Src,
    lt: &'a LinearTransformation<P>,
    keys: &'a H,
) -> Option<PreparedEval<'a, BE>>
where
    BE: Ntt4x30AvxBackend + 'a,
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef + 'a,
    for<'x> BE::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    for<'x> BE::BufMut<'x>: poulpy_hal::layouts::HostDataMut + poulpy_hal::api::HostBufMut<'x>,
    Dst: CKKSCtBounds,
    Src: GLWEToBackendRef<BE, Standard> + CKKSCtBounds,
    P: GLWEDiagonalProd<BE, Standard> + LtDiagonalMeta,
    H: GetAutomorphismKey<BE, Standard>,
{
    let n = src.n().as_usize();
    let base2k = src.base2k().as_usize();
    if dst.n().as_usize() != n
        || n > module.n()
        || !n.is_power_of_two()
        || !(64..=packed::MAX_DEGREE).contains(&n)
        || !(32..=58).contains(&base2k)
        || src.rank().as_usize() != 1
        || dst.rank().as_usize() != 1
        || dst.base2k() != src.base2k()
        || src.slot_layout() != SlotLayout::Full
        || !src.to_backend_ref().is_canonical()
        || lt.rotations != BsgsRotations::PerRotation
        || lt.giant_steps.is_empty()
    {
        return None;
    }

    let first = lt.first_diagonal_plaintext()?;
    if first.rank().as_usize() != 0 || first.base2k() != src.base2k() || first.size() != 1 {
        return None;
    }
    let first_meta = (first.lt_log_scale(), first.max_k().as_usize(), first.lt_slots());
    let res_log_budget_raw = src.log_budget().checked_sub(first.lt_log_scale())?;
    let res_log_delta = src.log_delta();
    let res_offset = (res_log_budget_raw + res_log_delta).saturating_sub(dst.k().as_usize());
    let res_log_budget = res_log_budget_raw.checked_sub(res_offset)?;
    let cnv_offset = first.max_k().as_usize() + res_offset;
    let (cnv_offset_hi, cnv_offset_lo) = cnv_offset_to_limb_offset(cnv_offset, base2k);
    if cnv_offset_hi != 0 {
        return None;
    }

    let src_k = src.k().as_usize();
    let l = src.size();
    let res_k = res_log_budget + res_log_delta;
    let res_size = res_k.div_ceil(base2k);
    if l == 0 || l > MAX_SRC_LIMBS || res_k == 0 || res_size == 0 || res_size > dst.max_size() {
        return None;
    }
    let out = ckks_linear_transformation_output_layout(
        lt,
        CKKSLayout {
            glwe_layout: src.glwe_layout(),
            meta: src.meta(),
        },
        dst.k(),
    );
    if out.k().as_usize() != res_k {
        return None;
    }

    // Collect unique baby Galois elements and validate every baby key.
    let mut baby_list: Vec<i64> = Vec::new();
    let mut baby_map: HashMap<i64, usize> = HashMap::new();
    let mut max_diag_m = 0usize;
    for gs in &lt.giant_steps {
        if gs.diagonals.is_empty() {
            return None;
        }
        for d in &gs.diagonals {
            let pt = &d.plaintext;
            if pt.rank().as_usize() != 0
                || pt.base2k() != src.base2k()
                || pt.size() != 1
                || (pt.lt_log_scale(), pt.max_k().as_usize(), pt.lt_slots()) != first_meta
            {
                return None;
            }
            let DiagonalOperand::Prepared(cnv) = pt.operand() else {
                return None;
            };
            let m = cnv.n();
            if !m.is_power_of_two() || m > n || cnv.cols() != 1 || cnv.size() != 1 {
                return None;
            }
            max_diag_m = max_diag_m.max(m);
            baby_map.entry(d.baby_galois).or_insert_with(|| {
                let idx = baby_list.len();
                baby_list.push(d.baby_galois);
                idx
            });
        }
    }
    if baby_list.is_empty() {
        return None;
    }

    // Resolve baby keys.
    let mut baby_id_idx = None;
    let mut baby_keys: Vec<Option<KeySpec<'a, BE>>> = Vec::with_capacity(baby_list.len());
    let mut max_baby_out = 0usize;
    for (idx, &gal) in baby_list.iter().enumerate() {
        if galois_is_identity(gal) {
            baby_id_idx = Some(idx);
            baby_keys.push(None);
            continue;
        }
        let p = galois_at(gal, 2 * n as i64);
        let p_mod = p.rem_euclid(2 * n as i64) as u32;
        if p_mod == 1 {
            baby_id_idx = Some(idx);
            baby_keys.push(None);
            continue;
        }
        if p_mod & 3 != 1 {
            return None;
        }
        let ak = keys.get_automorphism_key(p, src.k()).ok()?;
        let (rows, dsize, width, out_size, src_limbs, product_limbs) = {
            let ak_ref = &ak;
            let kref = GGLWEPreparedToBackendRef::<BE, Standard>::to_backend_ref(&ak_ref);
            if kref.base2k() != src.base2k()
                || !digits_aligned(kref.base2k(), kref.k_digit())
                || kref.k_offset().as_usize() != 0
                || kref.stride() != 1
                || kref.rank_in().as_usize() != 1
                || kref.rank_out().as_usize() != 1
                || kref.n().as_usize() != n
            {
                return None;
            }
            let rows = kref.dnum().as_usize();
            let dsize = kref.dsize().as_usize();
            let width = kref.size();
            let out_size = gglwe_product_output_size(src, src, &ak);
            if dsize == 0 || dsize > MAX_DSIZE || out_size == 0 || out_size > MAX_OUT_LIMBS || out_size > width {
                return None;
            }
            let src_limbs = l.min(rows * dsize);
            if src_limbs > MAX_SRC_LIMBS {
                return None;
            }
            let product_limbs = gglwe_product_limbs(&kref, 1);
            let raw: &[u32] = cast_slice(kref.data().raw());
            if raw.len() < 2 * rows * width * 4 * n {
                return None;
            }
            (rows, dsize, width, out_size, src_limbs, product_limbs)
        };
        max_baby_out = max_baby_out.max(out_size);
        baby_keys.push(Some(KeySpec {
            ak,
            p: p_mod,
            rows,
            dsize,
            width,
            out_size,
            src_limbs,
            product_limbs,
        }));
    }

    // Resolve giant keys and validate lazy-path eligibility.
    let res_infos = GLWELayout {
        k: TorusPrecision(res_k as u32),
        ..dst.glwe_layout()
    };
    let nonzero_giants = lt.giant_steps.iter().filter(|gs| !galois_is_identity(gs.galois)).count();

    let mut raw_giant_keys = Vec::with_capacity(lt.giant_steps.len());
    let mut key_output_size = res_size;
    let mut has_giant_key = false;
    for gs in &lt.giant_steps {
        if galois_is_identity(gs.galois) {
            raw_giant_keys.push(None);
            continue;
        }
        let p = galois_at(gs.galois, 2 * n as i64);
        let p_mod = p.rem_euclid(2 * n as i64) as u32;
        if p_mod == 1 {
            raw_giant_keys.push(None);
            continue;
        }
        if p_mod & 3 != 1 {
            return None;
        }
        let ak = keys.get_automorphism_key(p, res_infos.k).ok()?;
        let out_sz = {
            let ak_ref = &ak;
            let kref = GGLWEPreparedToBackendRef::<BE, Standard>::to_backend_ref(&ak_ref);
            if kref.base2k() != src.base2k()
                || res_k > kref.gglwe_layout().max_input_k().as_usize()
                || !digits_aligned(kref.base2k(), kref.k_digit())
                || kref.k_offset().as_usize() != 0
                || kref.stride() != 1
                || kref.rank_in().as_usize() != 1
                || kref.rank_out().as_usize() != 1
                || kref.n().as_usize() != n
            {
                return None;
            }
            gglwe_product_accumulation_output_size(&res_infos, &res_infos, &ak, nonzero_giants, l.saturating_sub(res_size))
        };
        if !has_giant_key {
            key_output_size = out_sz;
            has_giant_key = true;
        } else {
            key_output_size = key_output_size.max(out_sz);
        }
        raw_giant_keys.push(Some((p_mod, ak)));
    }
    let giant_lazy_size = key_output_size.max(l);
    if giant_lazy_size > MAX_OUT_LIMBS {
        return None;
    }

    // Check `carry_normalize_tiled` offset guard on the final normalization.
    let limb_offset = cnv_offset_lo.div_euclid(base2k as i64);
    let boundary = (res_size as i64 - 1).checked_add(limb_offset)?;
    let low = boundary.max(giant_lazy_size as i64 - 1);
    if low < limb_offset || (low as i128 - boundary as i128) > giant_lazy_size as i128 + 128 {
        return None;
    }

    // Build giant-step descriptors (evaluating identity giant steps first for zero-clear overwrite).
    let mut giant_steps: Vec<(Option<KeySpec<'a, BE>>, Vec<DiagRef<'a>>)> = Vec::with_capacity(lt.giant_steps.len());
    for (gs, gk_opt) in lt.giant_steps.iter().zip(raw_giant_keys) {
        let switch_key = if let Some((p_mod, ak)) = gk_opt {
            let (rows, dsize, width, output_size, src_limbs, product_limbs) = {
                let ak_ref = &ak;
                let kref = GGLWEPreparedToBackendRef::<BE, Standard>::to_backend_ref(&ak_ref);
                let rows = kref.dnum().as_usize();
                let dsize = kref.dsize().as_usize();
                let width = kref.size();
                let output_size = key_output_size.min(width);
                if dsize == 0 || dsize > MAX_DSIZE || output_size == 0 || output_size > MAX_OUT_LIMBS {
                    return None;
                }
                let mask_small_size = l.min(output_size);
                let src_limbs = mask_small_size.min(rows * dsize);
                if src_limbs > MAX_SRC_LIMBS {
                    return None;
                }
                let product_limbs = gglwe_product_limbs(&kref, nonzero_giants);
                let raw: &[u32] = cast_slice(kref.data().raw());
                if raw.len() < 2 * rows * width * 4 * n {
                    return None;
                }
                (rows, dsize, width, output_size, src_limbs, product_limbs)
            };
            Some(KeySpec {
                ak,
                p: p_mod,
                rows,
                dsize,
                width,
                out_size: output_size,
                src_limbs,
                product_limbs,
            })
        } else {
            None
        };

        let mut diags = Vec::with_capacity(gs.diagonals.len());
        for d in &gs.diagonals {
            let DiagonalOperand::Prepared(cnv) = d.plaintext.operand() else {
                return None;
            };
            let w: &'a [u32] = cast_slice(cnv.raw());
            if w.len() < 4 * cnv.n() {
                return None;
            }
            diags.push(DiagRef {
                baby_idx: baby_map[&d.baby_galois],
                w,
                shift: (n / cnv.n()).ilog2(),
            });
        }
        giant_steps.push((switch_key, diags));
    }

    // Use partial NTT for mask columns when all diagonals live in a proper subring (`2 <= max_diag_m < n`).
    let partial_m = (max_diag_m >= 2 && max_diag_m < n).then_some(max_diag_m);
    let acc_limbs = max_baby_out.max(giant_lazy_size);

    Some(PreparedEval {
        n,
        base2k,
        src_k,
        l,
        res_log_budget,
        res_log_delta,
        res_k,
        res_size,
        cnv_offset_lo,
        out_meta: out.meta,
        partial_m,
        baby_id_idx,
        baby_keys,
        giant_steps,
        giant_lazy_size,
        acc_limbs,
    })
}

fn execute_body<'a, BE: Ntt4x30AvxBackend + 'a, E: TaskExecutor>(
    table: &PackedTable,
    plan: &PreparedEval<'a, BE>,
    src_body_ptr: *const i64,
    src_mask_ptr: *const i64,
    src_limb_stride: usize,
    work_u32: &mut [u32],
    norm: &mut [i64],
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef + 'a,
    for<'x> BE::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    for<'x> BE::BufMut<'x>: poulpy_hal::layouts::HostDataMut + poulpy_hal::api::HostBufMut<'x>,
{
    let n = plan.n;
    let w = 4 * n;
    let stride = w + LIMB_SKEW_WORDS;
    let l = plan.l;
    let b_count = plan.baby_keys.len();
    let acc_limbs = plan.acc_limbs;
    let partial_m = plan.partial_m;

    let (babies, rest) = work_u32.split_at_mut(2 * b_count * l * stride);
    let (acc, rest) = rest.split_at_mut(2 * acc_limbs * stride);
    let (fwd, rest) = rest.split_at_mut(l * stride);
    let (body, mask) = rest.split_at_mut(l * stride);

    let src_body_addr = src_body_ptr as usize;
    let src_mask_addr = src_mask_ptr as usize;

    // 1. Prepare identity baby step (if present) and full-NTT source mask in `fwd` for non-identity baby switches.
    let babies_addr = babies.as_mut_ptr() as usize;
    let fwd_addr = fwd.as_mut_ptr() as usize;
    if let Some(id_idx) = plan.baby_id_idx {
        let id_base = babies_addr + (id_idx * 2 * l * stride) * size_of::<u32>();
        E::for_each(2 * l, |i| {
            let col = i / l;
            let limb = i % l;
            let src_slice = unsafe {
                let p = if col == 0 { src_body_addr } else { src_mask_addr } as *const i64;
                std::slice::from_raw_parts(p.add(limb * src_limb_stride), n)
            };
            let dst_slice = unsafe { std::slice::from_raw_parts_mut((id_base as *mut u32).add(i * stride), w) };
            if col == 1 {
                if let Some(m) = partial_m {
                    packed::forward_partial(table, n, m, src_slice, dst_slice, 1);
                } else {
                    packed::forward(table, n, src_slice, dst_slice);
                }
            } else {
                packed::forward(table, n, src_slice, dst_slice);
            }
        });
        if plan.baby_keys.iter().any(Option::is_some) {
            if let Some(m) = partial_m {
                E::for_each(l, |limb| {
                    let src_slice = unsafe { std::slice::from_raw_parts((id_base as *const u32).add((l + limb) * stride), w) };
                    let dst_slice = unsafe { std::slice::from_raw_parts_mut((fwd_addr as *mut u32).add(limb * stride), w) };
                    dst_slice.copy_from_slice(src_slice);
                    packed::extend_partial(table, n, m, dst_slice);
                });
            } else {
                // Copy identity mask into `fwd`? Even better: we can slice directly below, no copy needed!
            }
        }
    } else if plan.baby_keys.iter().any(Option::is_some) {
        E::for_each(l, |limb| {
            let src_slice = unsafe { std::slice::from_raw_parts((src_mask_addr as *const i64).add(limb * src_limb_stride), n) };
            let dst_slice = unsafe { std::slice::from_raw_parts_mut((fwd_addr as *mut u32).add(limb * stride), w) };
            packed::forward(table, n, src_slice, dst_slice);
        });
    }

    // 2. Non-identity baby rotations: switch -> inverse -> tiled normalize (+body) -> fused automorphism forward.
    let norm_addr = norm.as_mut_ptr() as usize;
    let acc_addr = acc.as_mut_ptr() as usize;
    let mask_src_slice: &[u32] = match (plan.baby_id_idx, partial_m) {
        (Some(id_idx), None) => &babies[(id_idx * 2 * l + l) * stride..(id_idx * 2 * l + 2 * l) * stride],
        _ => &fwd[..l * stride],
    };

    for (b_idx, bk_opt) in plan.baby_keys.iter().enumerate() {
        let Some(bk_spec) = bk_opt else { continue };
        bk_spec.with_switch_key(|bk| {
            direct_switch::<E, false>(n, stride, 0, mask_src_slice, bk, acc, &[]);
        });
        E::for_each(2 * bk_spec.out_size, |i| {
            let slot = unsafe { std::slice::from_raw_parts_mut((acc_addr as *mut u32).add(i * stride), w) };
            packed::inverse_in_place(table, n, slot);
        });
        unsafe {
            packed::carry_normalize_tiled::<E>(
                table,
                n,
                plan.base2k,
                plan.src_k,
                0,
                acc.as_ptr(),
                2 * stride,
                bk_spec.out_size,
                norm.as_mut_ptr(),
                2 * n,
                l,
                Some((src_body_ptr, src_limb_stride, l)),
            );
            packed::carry_normalize_tiled::<E>(
                table,
                n,
                plan.base2k,
                plan.src_k,
                0,
                acc.as_ptr().add(stride),
                2 * stride,
                bk_spec.out_size,
                norm.as_mut_ptr().add(n),
                2 * n,
                l,
                None,
            );
        }
        let slot_base = babies_addr + (b_idx * 2 * l * stride) * size_of::<u32>();
        let p = bk_spec.p as i64;
        E::for_each(2 * l, |i| {
            let col = i / l;
            let limb = i % l;
            let src_slice = unsafe { std::slice::from_raw_parts((norm_addr as *const i64).add((2 * limb + col) * n), n) };
            let dst_slice = unsafe { std::slice::from_raw_parts_mut((slot_base as *mut u32).add(i * stride), w) };
            if col == 1 {
                if let Some(m) = partial_m {
                    packed::forward_partial(table, n, m, src_slice, dst_slice, p);
                } else {
                    packed::forward_automorphism(table, n, src_slice, dst_slice, p);
                }
            } else {
                packed::forward_automorphism(table, n, src_slice, dst_slice, p);
            }
        });
    }

    // 3. Giant-step loop: evaluate identity giant step(s) first so the first overwrites `acc[0..2*l]` directly.
    let lazy_size = plan.giant_lazy_size;
    let mut acc_initialized = false;
    let baby_step = 2 * l * stride;
    let babies_const_addr = babies.as_ptr() as usize;

    for (gk_opt, diags) in &plan.giant_steps {
        if gk_opt.is_some() {
            continue;
        }
        if !acc_initialized {
            acc[2 * l * stride..2 * lazy_size * stride].fill(0);
            E::for_each(2 * l, |i| {
                let c = i % 2;
                let limb = i / 2;
                let dst = unsafe { (acc_addr as *mut u32).add(i * stride) };
                diagonal_limb(
                    n,
                    babies_const_addr as *const u32,
                    (c * l + limb) * stride,
                    dst,
                    baby_step,
                    diags,
                    1,
                );
                if c == 1
                    && let Some(m) = partial_m
                {
                    let slot = unsafe { std::slice::from_raw_parts_mut(dst, w) };
                    packed::extend_partial(table, n, m, slot);
                }
            });
            acc_initialized = true;
        } else {
            // Multiple identity giant steps (rare): compute into `(body, mask)` and add mod q into `acc`.
            let body_addr = body.as_mut_ptr() as usize;
            let mask_addr = mask.as_mut_ptr() as usize;
            E::for_each(2 * l, |i| {
                let c = i / l;
                let limb = i % l;
                let dst = unsafe { (if c == 0 { body_addr } else { mask_addr } as *mut u32).add(limb * stride) };
                diagonal_limb(n, babies_const_addr as *const u32, i * stride, dst, baby_step, diags, 1);
                if c == 1
                    && let Some(m) = partial_m
                {
                    let slot = unsafe { std::slice::from_raw_parts_mut(dst, w) };
                    packed::extend_partial(table, n, m, slot);
                }
                let acc_slot = unsafe { (acc_addr as *mut u32).add((2 * limb + c) * stride) };
                unsafe {
                    let q: V = core::mem::transmute([Q, Q]);
                    let a_v = acc_slot.cast::<V>();
                    let b_v = dst.cast::<V>();
                    for k in 0..w / 8 {
                        let s = fold(
                            _mm256_add_epi32(_mm256_loadu_si256(a_v.add(k)), _mm256_loadu_si256(b_v.add(k))),
                            q,
                        );
                        _mm256_storeu_si256(a_v.add(k), s);
                    }
                }
            });
        }
    }

    if !acc_initialized {
        acc[..2 * lazy_size * stride].fill(0);
    }

    let body_addr = body.as_mut_ptr() as usize;
    let mask_addr = mask.as_mut_ptr() as usize;
    let mask_scale = partial_m.map_or(1u64, |m| (n / m) as u64);

    for (gk_opt, diags) in &plan.giant_steps {
        let Some(gk_spec) = gk_opt else { continue };
        E::for_each(2 * l, |i| {
            let c = i / l;
            let limb = i % l;
            let dst = unsafe { (if c == 0 { body_addr } else { mask_addr } as *mut u32).add(limb * stride) };
            let h = if c == 0 { 1 } else { mask_scale };
            diagonal_limb(n, babies_const_addr as *const u32, i * stride, dst, baby_step, diags, h);
            if c == 1 {
                let slot = unsafe { std::slice::from_raw_parts_mut(dst, w) };
                if let Some(m) = partial_m {
                    packed::inverse_partial(table, n, m, slot);
                } else {
                    packed::inverse_in_place(table, n, slot);
                }
            }
        });
        let mask_small_size = l.min(gk_spec.out_size);
        unsafe {
            packed::carry_normalize_tiled::<E>(
                table,
                n,
                plan.base2k,
                mask_small_size * plan.base2k,
                0,
                mask.as_ptr(),
                stride,
                l,
                norm.as_mut_ptr(),
                n,
                mask_small_size,
                None,
            );
        }
        let fwd_limbs = gk_spec.src_limbs;
        E::for_each(fwd_limbs, |limb| {
            let src_slice = unsafe { std::slice::from_raw_parts((norm_addr as *const i64).add(limb * n), n) };
            let dst_slice = unsafe { std::slice::from_raw_parts_mut((fwd_addr as *mut u32).add(limb * stride), w) };
            packed::forward(table, n, src_slice, dst_slice);
        });
        gk_spec.with_switch_key(|gk| {
            direct_switch::<E, true>(n, stride, l.min(gk.out_size), fwd, gk, acc, body);
        });
    }

    // 4. Final inverse NTT on the accumulator (caller runs `carry_normalize_tiled` directly into `dst`).
    E::for_each(2 * lazy_size, |i| {
        let slot = unsafe { std::slice::from_raw_parts_mut((acc_addr as *mut u32).add(i * stride), w) };
        packed::inverse_in_place(table, n, slot);
    });
}

fn write_output<'a, BE, E: TaskExecutor, Dst>(
    table: &PackedTable,
    plan: &PreparedEval<'a, BE>,
    acc: &[u32],
    dst: &mut Dst,
    clear_noise: bool,
) where
    BE: Ntt4x30AvxBackend + 'a,
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef + 'a,
    for<'x> BE::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    for<'x> BE::BufMut<'x>: poulpy_hal::layouts::HostDataMut + poulpy_hal::api::HostBufMut<'x>,
    Dst: GLWEToBackendMut<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
{
    let n = plan.n;
    let stride = 4 * n + LIMB_SKEW_WORDS;
    dst.set_log_budget(plan.res_log_budget);
    dst.set_log_delta(plan.res_log_delta);
    dst.set_log_sparsity(plan.out_meta.log_sparsity);
    dst.set_slot_layout(SlotLayout::Full);
    {
        let mut dst_mut = dst.to_backend_mut();
        let shape = dst_mut.data().shape();
        let dst_size = dst_mut.data().size();
        debug_assert!(dst_size >= plan.res_size);
        for c in 0..2 {
            let dst_stride = if dst_size >= 2 {
                shape.scalar_offset(c, 1) - shape.scalar_offset(c, 0)
            } else {
                0
            };
            let dst_ptr = dst_mut.data_mut().base_mut_ptr().wrapping_add(shape.scalar_offset(c, 0));
            unsafe {
                packed::carry_normalize_tiled::<E>(
                    table,
                    n,
                    plan.base2k,
                    plan.res_k,
                    plan.cnv_offset_lo,
                    acc.as_ptr().add(c * stride),
                    2 * stride,
                    plan.giant_lazy_size,
                    dst_ptr,
                    dst_stride,
                    dst_size,
                    None,
                );
            }
        }
    }
    dst.set_canonical(true);
    dst.set_slots(plan.out_meta.slots);
    if clear_noise {
        dst.set_noise(None);
        dst.set_statement(None);
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_run<'a, BE, Dst>(
    module: &Module<BE>,
    plan: &PreparedEval<'a, BE>,
    src_body_ptr: *const i64,
    src_mask_ptr: *const i64,
    src_limb_stride: usize,
    dst: &mut Dst,
    clear_noise: bool,
    scratch: &mut ScratchArena<'_, BE>,
) -> bool
where
    BE: Ntt4x30AvxBackend + 'a,
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef + 'a,
    for<'x> BE::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    for<'x> BE::BufMut<'x>: poulpy_hal::layouts::HostDataMut + poulpy_hal::api::HostBufMut<'x>,
    Dst: GLWEToBackendMut<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
{
    let n = plan.n;
    let l = plan.l;
    let b_count = plan.baby_keys.len();
    let acc_limbs = plan.acc_limbs;
    let need = fast_scratch_bytes::<BE>(n, l, b_count, acc_limbs);
    if scratch.available() < need {
        return false;
    }

    let stride = 4 * n + LIMB_SKEW_WORDS;
    let u32_words = (2 * b_count * l + 2 * acc_limbs + 3 * l) * stride;
    let i64_words = 2 * l * n;
    let (work_u32, rest) = take_host_typed::<BE, u32>(scratch.borrow(), u32_words);
    let (norm, _) = take_host_typed::<BE, i64>(rest, i64_words);

    let table = super::packed_table::<Standard>(BE::base_module(module));
    let acc_off = 2 * b_count * l * stride;
    let acc_len = 2 * acc_limbs * stride;

    if BE::should_serialize_inner() {
        execute_body::<BE, SerialTaskExecutor>(table, plan, src_body_ptr, src_mask_ptr, src_limb_stride, work_u32, norm);
        write_output::<BE, SerialTaskExecutor, _>(table, plan, &work_u32[acc_off..acc_off + acc_len], dst, clear_noise);
    } else {
        execute_body::<BE, BE::TaskExecutor>(table, plan, src_body_ptr, src_mask_ptr, src_limb_stride, work_u32, norm);
        write_output::<BE, BE::TaskExecutor, _>(table, plan, &work_u32[acc_off..acc_off + acc_len], dst, clear_noise);
    }
    true
}

/// Attempts the AVX2 fast path for `ckks_linear_transformation_eval_self_into`.
///
/// Returns `true` if handled; returns `false` without writing `dst` so the caller falls back to the derived reference.
pub(crate) fn try_eval_self_into<BE, Dst, Src, P, H>(
    module: &Module<BE>,
    dst: &mut Dst,
    src: &Src,
    lt: &LinearTransformation<P>,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> bool
where
    BE: Ntt4x30AvxBackend + 'static,
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef + 'static,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut + poulpy_hal::api::HostBufMut<'a>,
    Dst: GLWEToBackendMut<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    Src: GLWEToBackendRef<BE, Standard> + CKKSCtBounds,
    P: GLWEDiagonalProd<BE, Standard> + LtDiagonalMeta,
    H: GetAutomorphismKey<BE, Standard>,
{
    let Some(plan) = check_and_prepare(module, dst, src, lt, keys) else {
        return false;
    };
    let (src_body_ptr, src_mask_ptr, src_limb_stride) = {
        let src_ref = src.to_backend_ref();
        let shape = src_ref.data().shape();
        let limb_stride = if plan.l >= 2 {
            shape.scalar_offset(0, 1) - shape.scalar_offset(0, 0)
        } else {
            0
        };
        if plan.l >= 2 && shape.scalar_offset(1, 1) - shape.scalar_offset(1, 0) != limb_stride {
            return false;
        }
        (
            src_ref.data().base_ptr().wrapping_add(shape.scalar_offset(0, 0)),
            src_ref.data().base_ptr().wrapping_add(shape.scalar_offset(1, 0)),
            limb_stride,
        )
    };
    dispatch_run(
        module,
        &plan,
        src_body_ptr,
        src_mask_ptr,
        src_limb_stride,
        dst,
        false,
        scratch,
    )
}

/// Attempts the AVX2 fast path for `ckks_linear_transformation_eval_self_assign` (in-place on `dst`, zero extra copy).
///
/// Returns `true` if handled; returns `false` without writing `dst` so the caller falls back to the derived reference.
pub(crate) fn try_eval_self_assign<BE, Dst, P, H>(
    module: &Module<BE>,
    dst: &mut Dst,
    lt: &LinearTransformation<P>,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> bool
where
    BE: Ntt4x30AvxBackend + 'static,
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef + 'static,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut + poulpy_hal::api::HostBufMut<'a>,
    Dst: GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    P: GLWEDiagonalProd<BE, Standard> + LtDiagonalMeta,
    H: GetAutomorphismKey<BE, Standard>,
{
    let Some(plan) = check_and_prepare(module, dst, dst, lt, keys) else {
        return false;
    };
    let (src_body_ptr, src_mask_ptr, src_limb_stride) = {
        let src_ref = dst.to_backend_ref();
        let shape = src_ref.data().shape();
        let limb_stride = if plan.l >= 2 {
            shape.scalar_offset(0, 1) - shape.scalar_offset(0, 0)
        } else {
            0
        };
        if plan.l >= 2 && shape.scalar_offset(1, 1) - shape.scalar_offset(1, 0) != limb_stride {
            return false;
        }
        (
            src_ref.data().base_ptr().wrapping_add(shape.scalar_offset(0, 0)),
            src_ref.data().base_ptr().wrapping_add(shape.scalar_offset(1, 0)),
            limb_stride,
        )
    };
    // SAFETY: `execute_body` reads `src_*_ptr` only during baby-step preparation (before `write_output` mutates `dst`).
    dispatch_run(module, &plan, src_body_ptr, src_mask_ptr, src_limb_stride, dst, true, scratch)
}
