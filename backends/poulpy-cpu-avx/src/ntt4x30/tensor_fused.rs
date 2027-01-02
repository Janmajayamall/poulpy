//! Cache-blocked one-pass conjugate-invariant GLWE product and relinearization on AVX2.
//!
//! Reads stock [`VmpPMat`](poulpy_hal::layouts::VmpPMat) tensor keys directly (no repacking or extra key storage)
//! and reproduces [`GLWETensoringReference::glwe_mul_relinearize_reference`] /
//! [`GLWETensoringReference::glwe_square_relinearize_reference`] bit for bit whenever the one-pass shape fits.
//!
//! Pipeline (all in skewed `4*n + 16`-word slabs to avoid L1 set aliasing):
//! 1. `ci_head::<false, LEAF1>` (`2^16`-scaled forward upper layers) on `a` (and `b` if not squaring).
//! 2. Cache-blocked `overlay`: per leaf of `LEAF1` frequencies, run `ci_leaf::<false, LEAF1>`, compute the three
//!    Karatsuba columns (`d0`, `d1`, `d2`) with Montgomery reduction (`2^16 * 2^16 -> 1`), and run
//!    `ci_leaf::<true, LEAF1>` on `d2`.
//! 3. `ci_tail::<LEAF1>` + `ci_carry_fused` on `d2` -> canonical `d2_digits`.
//! 4. `ci_head::<true, LEAF2>` (`2^32`-scaled forward upper layers) on `d2_digits`.
//! 5. Cache-blocked `phase2`: per leaf of `LEAF2` frequencies, run `ci_leaf::<false, LEAF2>` on `d2`, apply the
//!    strided gadget switch directly against `VmpPMat` using biased centered-input Montgomery accumulation
//!    (`2^32 * 1 -> 1`), fold `d0` and `d1`, and run `ci_leaf::<true, LEAF2>` on the output columns.
//! 6. `ci_tail::<LEAF2>` + `ci_carry_fused` on both output columns directly into `res`.

use core::arch::x86_64::*;
use std::mem::size_of;

use bytemuck::cast_slice;
use poulpy_core::{
    gadget::{cnv_offset_to_limb_offset, gglwe_gadget_input_size},
    layouts::{
        GGLWEInfos, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, LWEInfos, TorusPrecision,
        assert_no_row_offset, digits_aligned, prepared::GGLWEPreparedToBackendRef,
    },
    oep::gglwe_product_digit_output_size,
    reference::{
        keyswitching::gglwe_product_limbs,
        operations::{GLWETensoringReference, OnePassShape, one_pass_shape, product_tensor_k},
    },
};
use poulpy_cpu_portable::kernels::ntt4x30::primes::{PrimeSet, Primes30};
use poulpy_hal::{
    api::HostBufMut,
    execution::{SerialTaskExecutor, TaskExecutor},
    layouts::{
        Backend, ConjugateInvariant, CrtWord, HostDataMut, HostDataRef, Module, ScratchArena, VecZnxInfos, ZnxView, ZnxViewMut,
    },
};

use super::{
    NTT4x30Avx,
    packed::{self, CI_SPLIT_MAX_BASE2K, PackedTable},
};
use crate::hal_impl::take_host_typed;

const Q: [u32; 4] = Primes30::Q;
const MAX_TERMS: usize = 32;
const MAX_KS_LIMBS: usize = 64;
const TILE: usize = 6;

type V = __m256i;
type Pair = [V; 2];

/// Helper trait bridging `NTT4x30Avx` and `NTT4x30AvxRayon` to the shared `NTT4x30Avx` module handle.
pub(crate) trait Ntt4x30AvxBackend: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>
where
    for<'a> Self::BufRef<'a>: HostDataRef,
    for<'a> Self::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    fn base_module(module: &Module<Self>) -> &Module<NTT4x30Avx>;
    fn should_serialize_inner() -> bool {
        false
    }
}

impl Ntt4x30AvxBackend for NTT4x30Avx {
    #[inline(always)]
    fn base_module(module: &Module<Self>) -> &Module<NTT4x30Avx> {
        module
    }
}

#[cfg(feature = "enable-rayon")]
impl Ntt4x30AvxBackend for super::NTT4x30AvxRayon {
    #[inline(always)]
    fn base_module(module: &Module<Self>) -> &Module<NTT4x30Avx> {
        module.reinterpret()
    }

    #[inline(always)]
    fn should_serialize_inner() -> bool {
        poulpy_cpu_rayon::RayonTaskExecutor::should_serialize_inner()
    }
}

#[inline(always)]
unsafe fn prime_packed() -> V {
    unsafe { core::mem::transmute([Q, Q]) }
}
#[inline(always)]
unsafe fn ld(p: *const V) -> V {
    unsafe { _mm256_loadu_si256(p) }
}
#[inline(always)]
unsafe fn st(p: *mut V, x: V) {
    unsafe { _mm256_storeu_si256(p, x) }
}
#[inline(always)]
unsafe fn plus32(x: V, y: V) -> V {
    unsafe { _mm256_add_epi32(x, y) }
}
#[inline(always)]
unsafe fn sub32(x: V, y: V) -> V {
    unsafe { _mm256_sub_epi32(x, y) }
}
#[inline(always)]
unsafe fn add64(x: V, y: V) -> V {
    unsafe { _mm256_add_epi64(x, y) }
}
#[inline(always)]
unsafe fn mul32s(x: V, y: V) -> V {
    unsafe { _mm256_mul_epi32(x, y) }
}
#[inline(always)]
unsafe fn hi64(x: V) -> V {
    unsafe { _mm256_srli_epi64::<32>(x) }
}
#[inline(always)]
unsafe fn fold32(x: V, q: V) -> V {
    unsafe { _mm256_min_epu32(x, sub32(x, q)) }
}
#[inline(always)]
unsafe fn center32(x: V, q: V) -> V {
    unsafe { sub32(x, _mm256_and_si256(q, _mm256_cmpgt_epi32(x, _mm256_srli_epi32::<1>(q)))) }
}

/// Signed Montgomery reduction `(a, b) * 2^-32 mod q` for sums `|acc| < 2 * q * 2^32`.
///
/// `a` holds four 64-bit lanes for the even 32-bit positions of `q`; `b` holds four 64-bit lanes for the odd 32-bit
/// positions of `q`. Returns canonical `[0, q)` residues packed into 32-bit lanes matching `q`.
#[inline(always)]
unsafe fn mont_reduce(a: V, b: V, q: V) -> V {
    unsafe {
        let merge = |x: V, y: V| _mm256_blend_epi32::<0xaa>(hi64(x), y);
        let inv = sub32(_mm256_set1_epi32(2), q);
        let p2 = plus32(q, q);
        let t = fold32(plus32(merge(a, b), p2), p2);
        let u = merge(
            _mm256_mul_epu32(_mm256_mul_epu32(a, inv), q),
            _mm256_mul_epu32(_mm256_mul_epu32(b, hi64(inv)), hi64(q)),
        );
        fold32(fold32(sub32(plus32(t, q), u), p2), q)
    }
}

type Triples = [[V; 6]; MAX_TERMS];

#[inline(always)]
unsafe fn load_triples(dst: &mut Triples, src: *const u32, count: usize, stride: usize) {
    unsafe {
        let q = prime_packed();
        for (j, slot) in dst.iter_mut().enumerate().take(count) {
            let b = ld(src.add(2 * j * stride).cast());
            let a = ld(src.add((2 * j + 1) * stride).cast());
            let c = center32(fold32(plus32(a, b), q), q);
            let b = center32(b, q);
            let a = center32(a, q);
            *slot = [b, hi64(b), a, hi64(a), c, hi64(c)];
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tri<const SQ: bool>(
    a_size: usize,
    b_size: usize,
    dft_size: usize,
    cnv_offset_hi: usize,
    stride: usize,
    src: *const u32,
    d01: *mut u32,
    d2: *mut u32,
) {
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut left = [[zero; 6]; MAX_TERMS];
        let mut right = left;
        load_triples(&mut left, src, a_size, stride);
        if !SQ {
            load_triples(&mut right, src.add(2 * a_size * stride), b_size, stride);
        }
        let q = prime_packed();
        let p2 = plus32(q, q);
        let rhs = if SQ { &left } else { &right };
        let prod_bound = a_size + b_size - 1;
        for d in 0..dft_size {
            let t = d + cnv_offset_hi;
            if t >= prod_bound {
                st(d01.add(2 * d * stride).cast(), zero);
                st(d01.add((2 * d + 1) * stride).cast(), zero);
                st(d2.add(d * stride).cast(), zero);
                continue;
            }
            let first = (t + 1).saturating_sub(b_size);
            let end = if SQ { t.div_ceil(2) } else { (t + 1).min(a_size) };
            let mut s = [zero; 6];
            for i in first..end {
                let x = left.get_unchecked(i);
                let y = rhs.get_unchecked(t - i);
                for h in 0..6 {
                    s[h] = add64(s[h], mul32s(x[h], y[h]));
                }
            }
            if SQ {
                for sh in &mut s {
                    *sh = add64(*sh, *sh);
                }
                if t.is_multiple_of(2) {
                    let x = left.get_unchecked(t / 2);
                    for h in 0..6 {
                        s[h] = add64(s[h], mul32s(x[h], x[h]));
                    }
                }
            }
            let b = mont_reduce(s[0], s[1], q);
            let a = mont_reduce(s[2], s[3], q);
            let z = mont_reduce(s[4], s[5], q);
            let cross = fold32(fold32(sub32(plus32(z, p2), plus32(b, a)), p2), q);
            st(d01.add(2 * d * stride).cast(), b);
            st(d01.add((2 * d + 1) * stride).cast(), cross);
            st(d2.add(d * stride).cast(), a);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn tensor_block<const SQ: bool>(
    a_size: usize,
    b_size: usize,
    dft_size: usize,
    cnv_offset_hi: usize,
    stride: usize,
    src: *const u32,
    d01: *mut u32,
    d2: *mut u32,
    len_u32: usize,
) {
    unsafe {
        for i in (0..len_u32).step_by(8) {
            tri::<SQ>(
                a_size,
                b_size,
                dft_size,
                cnv_offset_hi,
                stride,
                src.add(i),
                d01.add(i),
                d2.add(i),
            );
        }
    }
}

/// Loads four consecutive frequencies of `[p0, p1, p2, p3]`, centers into `[-(q-1)/2, (q-1)/2]`,
/// and transposes into `[v0, v1, v2, v3]` where `v[prime]` holds `[c0, c1, c2, c3]` in low 32-bit halves.
#[inline(always)]
unsafe fn load_centered_4freqs(p: *const u32) -> [V; 4] {
    unsafe {
        let q = _mm_setr_epi32(Q[0] as i32, Q[1] as i32, Q[2] as i32, Q[3] as i32);
        let half = _mm_srli_epi32::<1>(q);
        let mut v = [_mm_setzero_si128(); 4];
        for (i, slot) in v.iter_mut().enumerate() {
            let a = _mm_loadu_si128(p.add(4 * i).cast());
            *slot = _mm_sub_epi32(a, _mm_and_si128(q, _mm_cmpgt_epi32(a, half)));
        }
        let a = _mm_unpacklo_epi32(v[0], v[1]);
        let b = _mm_unpacklo_epi32(v[2], v[3]);
        let c = _mm_unpackhi_epi32(v[0], v[1]);
        let d = _mm_unpackhi_epi32(v[2], v[3]);
        [
            _mm256_cvtepu32_epi64(_mm_unpacklo_epi64(a, b)),
            _mm256_cvtepu32_epi64(_mm_unpackhi_epi64(a, b)),
            _mm256_cvtepu32_epi64(_mm_unpacklo_epi64(c, d)),
            _mm256_cvtepu32_epi64(_mm_unpackhi_epi64(c, d)),
        ]
    }
}

#[inline(always)]
unsafe fn mac_pair(acc: &mut Pair, x: Pair, key_v: V) {
    unsafe {
        acc[0] = add64(acc[0], mul32s(x[0], key_v));
        acc[1] = add64(acc[1], mul32s(x[1], hi64(key_v)));
    }
}

#[inline(always)]
unsafe fn reduce_plane<const P: usize>(acc: Pair) -> V {
    unsafe {
        let q = _mm256_set1_epi64x((Q[P] as u64 | ((Q[P + 1] as u64) << 32)) as i64);
        mont_reduce(acc[0], acc[1], q)
    }
}

/// Evaluates one prime pair (`P`, `P + 1`) of the strided gadget switch over `ks_size` output limbs (2 cols each)
/// for block-pair `bp`, reading directly from `VmpPMat`'s prime-major layout.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn switch_plane<const P: usize>(
    x: &[Pair; MAX_TERMS],
    di_start: &[usize; MAX_TERMS + 1],
    di_row_end: &[usize; MAX_TERMS],
    di_reach: &[usize; MAX_TERMS],
    skip: usize,
    dsize: usize,
    rows: usize,
    key_size: usize,
    ks_size: usize,
    key_bp: *const V,
    out: *mut V,
) {
    unsafe {
        let q_pair = [_mm256_set1_epi64x(Q[P] as i64), _mm256_set1_epi64x(Q[P + 1] as i64)];
        let zero = _mm256_setzero_si256();
        let mut bias_di = [[zero; 2]; MAX_TERMS];
        let mut total_bias = [zero; 2];
        let mut common_end = ks_size;
        for di in skip..dsize {
            let mut b = [zero; 2];
            for x_item in &x[di_start[di]..di_start[di + 1]] {
                for j in 0..2 {
                    b[j] = _mm256_sub_epi64(b[j], mul32s(_mm256_srai_epi32::<1>(x_item[j]), q_pair[j]));
                }
            }
            bias_di[di] = b;
            total_bias[0] = add64(total_bias[0], b[0]);
            total_bias[1] = add64(total_bias[1], b[1]);
            common_end = common_end.min(di_reach[di]);
        }

        // Bulk region where every active digit `di in skip..dsize` contributes to all `TILE` output columns.
        let mut col = 0usize;
        while col + TILE <= 2 * common_end {
            let mut z = [total_bias; TILE];
            for di in skip..dsize {
                let row_end = di_row_end[di];
                let base_idx = di_start[di];
                let k_di = key_bp.add((col + 2 * di) * rows);
                for r in 0..row_end {
                    let xv = *x.get_unchecked(base_idx + r);
                    for (l, zl) in z.iter_mut().enumerate() {
                        mac_pair(zl, xv, ld(k_di.add(l * rows + r)));
                    }
                }
            }
            for (l, &zl) in z.iter().enumerate() {
                *out.add(col + l) = reduce_plane::<P>(zl);
            }
            col += TILE;
        }

        // Remaining limbs (2 columns per limb): check exact per-digit reach.
        while col < 2 * ks_size {
            let d = col / 2;
            let mut z0 = [zero; 2];
            let mut z1 = [zero; 2];
            for di in skip..dsize {
                if d >= di_reach[di] {
                    continue;
                }
                debug_assert!(d + di < key_size);
                z0[0] = add64(z0[0], bias_di[di][0]);
                z0[1] = add64(z0[1], bias_di[di][1]);
                z1[0] = add64(z1[0], bias_di[di][0]);
                z1[1] = add64(z1[1], bias_di[di][1]);
                let row_end = di_row_end[di];
                let base_idx = di_start[di];
                let k_di = key_bp.add((col + 2 * di) * rows);
                for r in 0..row_end {
                    let xv = *x.get_unchecked(base_idx + r);
                    mac_pair(&mut z0, xv, ld(k_di.add(r)));
                    mac_pair(&mut z1, xv, ld(k_di.add(rows + r)));
                }
            }
            *out.add(col) = reduce_plane::<P>(z0);
            *out.add(col + 1) = reduce_plane::<P>(z1);
            col += 2;
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn switch_bp(
    n: usize,
    bp: usize,
    a_size: usize,
    rows: usize,
    dsize: usize,
    key_size: usize,
    dft_size: usize,
    ks_size: usize,
    product_limbs: usize,
    stride: usize,
    d2_src: *const u32,
    d01: *mut u32,
    key: *const V,
) {
    unsafe {
        let zero = _mm256_setzero_si256();
        let skip = dsize.saturating_sub(a_size);
        let mut lo = [[zero; 2]; MAX_TERMS];
        let mut hi = lo;
        let mut di_start = [0usize; MAX_TERMS + 1];
        let mut di_row_end = [0usize; MAX_TERMS];
        let mut di_reach = [0usize; MAX_TERMS];

        let mut cursor = 0usize;
        for di in 0..dsize {
            di_start[di] = cursor;
            if di < skip {
                di_row_end[di] = 0;
                di_reach[di] = 0;
                continue;
            }
            let row_end = ((a_size + di) / dsize).min(rows);
            di_row_end[di] = row_end;
            let active = if di == 0 || dsize == 1 {
                ks_size.min(key_size)
            } else {
                gglwe_product_digit_output_size(ks_size, key_size, dsize, di, product_limbs).min(key_size.saturating_sub(di))
            };
            di_reach[di] = active;
            for r in 0..row_end {
                let in_limb = dsize - 1 - di + r * dsize;
                let v = load_centered_4freqs(d2_src.add(in_limb * stride + 16 * bp));
                lo[cursor + r] = [v[0], v[1]];
                hi[cursor + r] = [v[2], v[3]];
            }
            cursor += row_end;
        }
        di_start[dsize] = cursor;

        let bp_stride = 2 * key_size * rows;
        let pair_stride = (n / 4) * bp_stride;
        let mut u = core::mem::MaybeUninit::<[V; 2 * MAX_KS_LIMBS]>::uninit();
        let mut v = core::mem::MaybeUninit::<[V; 2 * MAX_KS_LIMBS]>::uninit();
        let u_ptr = u.as_mut_ptr().cast::<V>();
        let v_ptr = v.as_mut_ptr().cast::<V>();
        switch_plane::<0>(
            &lo,
            &di_start,
            &di_row_end,
            &di_reach,
            skip,
            dsize,
            rows,
            key_size,
            ks_size,
            key.add(bp * bp_stride),
            u_ptr,
        );
        switch_plane::<2>(
            &hi,
            &di_start,
            &di_row_end,
            &di_reach,
            skip,
            dsize,
            rows,
            key_size,
            ks_size,
            key.add(pair_stride + bp * bp_stride),
            v_ptr,
        );

        let q = prime_packed();
        for f in 0..2 * ks_size {
            let l = _mm256_unpacklo_epi64(*u_ptr.add(f), *v_ptr.add(f));
            let h = _mm256_unpackhi_epi64(*u_ptr.add(f), *v_ptr.add(f));
            let mut o0 = _mm256_permute2x128_si256::<0x20>(l, h);
            let mut o1 = _mm256_permute2x128_si256::<0x31>(l, h);
            let dst = d01.add(f * stride + 16 * bp);
            if f < 2 * dft_size {
                o0 = fold32(plus32(o0, ld(dst.cast())), q);
                o1 = fold32(plus32(o1, ld(dst.add(8).cast())), q);
            }
            st(dst.cast(), o0);
            st(dst.add(8).cast(), o1);
        }
    }
}

#[inline(always)]
unsafe fn leaves<const INV: bool, const LEAF: usize>(
    table: &PackedTable,
    n: usize,
    base: *mut u32,
    stride: usize,
    count: usize,
    b: usize,
) {
    unsafe {
        for j in 0..count {
            packed::ci_leaf::<INV, LEAF>(table, n, std::slice::from_raw_parts_mut(base.add(j * stride), 4 * LEAF), b);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_fused<E: TaskExecutor, const SQ: bool, const LEAF1: usize, const LEAF2: usize>(
    table: &PackedTable,
    n: usize,
    base2k: usize,
    cnv_offset_hi: usize,
    cnv_offset_lo: usize,
    a_size: usize,
    b_size: usize,
    a_raw: &[i64],
    b_raw: Option<&[i64]>,
    res_raw: &mut [i64],
    res_size: usize,
    res_k: usize,
    key_raw: &[u64],
    rows: usize,
    dsize: usize,
    key_size: usize,
    product_limbs: usize,
    shape: OnePassShape,
    work: &mut [u32],
    d2_digits: &mut [i64],
) {
    let w = 4 * n;
    let s = w + 16;
    let OnePassShape {
        dft_size,
        d2_size,
        ks_size,
        ..
    } = shape;
    let need = if SQ { 2 * a_size } else { 2 * (a_size + b_size) };
    let d2_slab_start = (2 * ks_size).max(need);
    let gadget_size = d2_size.min(rows * dsize);
    let work_addr = work.as_mut_ptr() as usize;

    // 1. Forward upper layers (`2^16`-scaled) on `a` (and `b` if `!SQ`).
    E::for_each(need, |i| {
        let src = if i < 2 * a_size {
            &a_raw[i * n..(i + 1) * n]
        } else {
            let j = i - 2 * a_size;
            &b_raw.unwrap()[j * n..(j + 1) * n]
        };
        let dst = unsafe { std::slice::from_raw_parts_mut((work_addr as *mut u32).add(i * s), w) };
        packed::ci_head::<false, LEAF1>(table, n, src, dst);
    });

    // 2. Cache-blocked leaf forward -> Karatsuba tensor -> leaf inverse on `d2`.
    let blocks1 = n / LEAF1;
    E::for_each(blocks1, |b| unsafe {
        let off = b * 4 * LEAF1;
        let x = (work_addr as *mut u32).add(off);
        let d2 = x.add(d2_slab_start * s);
        leaves::<false, LEAF1>(table, n, x, s, need, b);
        tensor_block::<SQ>(a_size, b_size, dft_size, cnv_offset_hi, s, x, x, d2, 4 * LEAF1);
        leaves::<true, LEAF1>(table, n, d2, s, dft_size, b);
    });

    // 3. Upper inverse layers + fused carry of `d2` into canonical `d2_digits`.
    let d2_addr = unsafe { (work_addr as *mut u32).add(d2_slab_start * s) } as usize;
    E::for_each(dft_size, |j| {
        let limb = unsafe { std::slice::from_raw_parts_mut((d2_addr as *mut u32).add(j * s), w) };
        packed::ci_tail::<LEAF1>(table, n, limb);
    });
    unsafe {
        packed::ci_carry_fused::<E>(
            table,
            n,
            base2k,
            d2_addr as *const u32,
            s,
            d2_digits.as_mut_ptr(),
            n,
            dft_size,
            d2_size * base2k,
            0,
        );
    }

    // 4. Forward upper layers (`2^32`-scaled) on `d2_digits[0..gadget_size]`.
    E::for_each(gadget_size, |j| {
        let limb = unsafe { std::slice::from_raw_parts_mut((d2_addr as *mut u32).add(j * s), w) };
        packed::ci_head::<true, LEAF2>(table, n, &d2_digits[j * n..(j + 1) * n], limb);
    });

    // 5. Cache-blocked leaf forward on `d2` -> direct `VmpPMat` switch + fold `(d0, d1)` -> leaf inverse on `d01`.
    let key_ptr = key_raw.as_ptr().cast::<V>() as usize;
    let blocks2 = n / LEAF2;
    let bps_per_leaf = LEAF2 / 4;
    E::for_each(blocks2, |b| unsafe {
        let off = b * 4 * LEAF2;
        let d01_b = (work_addr as *mut u32).add(off);
        let d2_b = (d2_addr as *mut u32).add(off);
        leaves::<false, LEAF2>(table, n, d2_b, s, gadget_size, b);
        for local_bp in 0..bps_per_leaf {
            let bp = b * bps_per_leaf + local_bp;
            switch_bp(
                n,
                bp,
                gadget_size,
                rows,
                dsize,
                key_size,
                dft_size,
                ks_size,
                product_limbs,
                s,
                d2_addr as *const u32,
                work_addr as *mut u32,
                key_ptr as *const V,
            );
        }
        leaves::<true, LEAF2>(table, n, d01_b, s, 2 * ks_size, b);
    });

    // 6. Upper inverse layers + fused carry of both output columns directly into `res`.
    E::for_each(2 * ks_size, |j| {
        let limb = unsafe { std::slice::from_raw_parts_mut((work_addr as *mut u32).add(j * s), w) };
        packed::ci_tail::<LEAF2>(table, n, limb);
    });
    let live = res_k.div_ceil(base2k);
    for col in 0..2 {
        unsafe {
            packed::ci_carry_fused::<E>(
                table,
                n,
                base2k,
                (work_addr as *const u32).add(col * s),
                2 * s,
                res_raw.as_mut_ptr().add(col * n),
                2 * n,
                ks_size,
                res_k,
                cnv_offset_lo,
            );
        }
        for l in live..res_size {
            res_raw[(l * 2 + col) * n..(l * 2 + col + 1) * n].fill(0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_fused_one_pass<BE, R, A, B, H, const SQ: bool>(
    module: &Module<BE>,
    cnv_offset: usize,
    res: &mut R,
    res_k: TorusPrecision,
    a: Option<&A>,
    b: Option<&B>,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> bool
where
    BE: Ntt4x30AvxBackend + poulpy_core::oep::GLWETensoringImpl<ConjugateInvariant>,
    for<'x> BE::BufRef<'x>: HostDataRef,
    for<'x> BE::BufMut<'x>: HostDataMut + HostBufMut<'x>,
    R: GLWEToBackendMut<BE, ConjugateInvariant> + GLWEInfos,
    A: GLWEToBackendRef<BE, ConjugateInvariant> + GLWEInfos,
    B: GLWEToBackendRef<BE, ConjugateInvariant> + GLWEInfos,
    H: GetTensorKey<BE, ConjugateInvariant>,
    Module<BE>: GLWETensoringReference<BE, ConjugateInvariant>,
{
    let n = res.n().as_usize();
    let base2k = res.base2k().as_usize();
    if res.rank().as_usize() != 1
        || !n.is_power_of_two()
        || !(256..=packed::MAX_DEGREE).contains(&n)
        || !(32..=CI_SPLIT_MAX_BASE2K).contains(&base2k)
        || cnv_offset < base2k
        || res_k.as_usize() == 0
    {
        return false;
    }

    let (left_k, a_size, left_canonical) = match a {
        Some(a) => {
            if a.n() != res.n() || a.base2k() != res.base2k() || a.rank().as_usize() != 1 {
                return false;
            }
            let sz = a.k().as_usize().div_ceil(base2k);
            if sz == 0 || sz > a.max_size() {
                return false;
            }
            (a.k(), sz, a.is_canonical())
        }
        None => {
            let sz = res.k().as_usize().div_ceil(base2k);
            if sz == 0 || sz > res.max_size() {
                return false;
            }
            (res.k(), sz, res.is_canonical())
        }
    };
    let (right_k, b_size, right_canonical) = if SQ {
        (left_k, a_size, left_canonical)
    } else {
        let b = b.expect("non-square product needs b");
        if b.n() != res.n() || b.base2k() != res.base2k() || b.rank().as_usize() != 1 {
            return false;
        }
        let sz = b.k().as_usize().div_ceil(base2k);
        if sz == 0 || sz > b.max_size() {
            return false;
        }
        (b.k(), sz, b.is_canonical())
    };
    if !left_canonical || !right_canonical || a_size > MAX_TERMS || b_size > MAX_TERMS {
        return false;
    }

    let operands_k = left_k.max(right_k);
    let Ok(tsk_ref) = tsk.get_tensor_key(operands_k) else {
        return false;
    };
    if tsk_ref.n() != res.n()
        || tsk_ref.base2k() != res.base2k()
        || tsk_ref.rank_out().as_usize() != 1
        || tsk_ref.k_offset().as_usize() != 0
        || !digits_aligned(tsk_ref.base2k(), tsk_ref.k_digit())
    {
        return false;
    }

    let tensor_k = product_tensor_k(operands_k, res_k, &tsk_ref);
    let tensor_infos = GLWELayout {
        n: res.n(),
        base2k: res.base2k(),
        k: tensor_k,
        rank: res.rank(),
    };
    let res_infos = GLWELayout {
        k: res_k,
        ..tensor_infos
    };
    // Keep reference scratch contract: if scratch is short of the reference query, fall back so the refusal matches.
    let ref_bytes = module.glwe_mul_relinearize_tmp_bytes_reference(&res_infos, a_size, b_size, operands_k, &tsk_ref);
    if scratch.available() < ref_bytes {
        return false;
    }

    let shape = one_pass_shape(
        &res_infos,
        &tensor_infos,
        &tsk_ref,
        a_size,
        b_size,
        left_k,
        right_k,
        cnv_offset,
    );
    if !shape.one_pass
        || shape.dft_size == 0
        || shape.d2_size == 0
        || shape.ks_size == 0
        || shape.ks_size > MAX_KS_LIMBS
        || res_k.as_usize().div_ceil(base2k) > shape.ks_size
        || res_k.as_usize().div_ceil(base2k) > res.size()
    {
        return false;
    }

    let rows = tsk_ref.dnum().as_usize();
    let dsize = tsk_ref.dsize().as_usize();
    let key_size = tsk_ref.size();
    let gadget_size = gglwe_gadget_input_size(
        tsk_ref.base2k(),
        tsk_ref.k_digit(),
        tsk_ref.dnum(),
        TorusPrecision((shape.d2_size * base2k) as u32),
        shape.d2_size,
    );
    if rows == 0 || dsize == 0 || dsize > MAX_TERMS || rows * dsize > MAX_TERMS || gadget_size != shape.d2_size {
        return false;
    }

    // Also look up the relinearization key at `tensor_infos.k` (matches `glwe_relinearize_columns` line 2573).
    let Ok(relin_tsk) = tsk.get_tensor_key(tensor_infos.k) else {
        return false;
    };
    if relin_tsk.dnum() != tsk_ref.dnum()
        || relin_tsk.dsize() != tsk_ref.dsize()
        || relin_tsk.size() != tsk_ref.size()
        || relin_tsk.k_offset().as_usize() != 0
    {
        return false;
    }
    let relin_ref = &relin_tsk;
    let relin_gglwe = relin_ref.to_backend_ref();
    if relin_gglwe.stride() != 1 {
        return false;
    }
    assert_no_row_offset("glwe_mul_relinearize", &relin_gglwe);

    let (cnv_offset_hi, cnv_offset_lo) = cnv_offset_to_limb_offset(cnv_offset, base2k);
    if cnv_offset_lo < 0 || cnv_offset_lo as usize >= base2k {
        return false;
    }

    let s = 4 * n + 16;
    let need = if SQ { 2 * a_size } else { 2 * (a_size + b_size) };
    let total_slabs = (2 * shape.ks_size).max(need) + shape.dft_size;
    let work_words = total_slabs * s;
    let d2_words = shape.d2_size * n;
    let fused_bytes = BE::scratch_aligned(work_words * size_of::<u32>()) + BE::scratch_aligned(d2_words * size_of::<i64>());
    if scratch.available() < fused_bytes {
        return false;
    }

    // Verify dense operands before taking raw slices.
    if let Some(a) = a
        && !a.to_backend_ref().data().is_dense()
    {
        return false;
    }
    if let Some(b) = b
        && !b.to_backend_ref().data().is_dense()
    {
        return false;
    }
    if !res.to_backend_mut().data().is_dense() {
        return false;
    }

    let product_limbs = gglwe_product_limbs(&relin_gglwe, 1);
    let key_raw: &[u64] = cast_slice(relin_gglwe.data().raw());
    let table = super::packed_table::<ConjugateInvariant>(BE::base_module(module));

    let (work, rest_scratch) = take_host_typed::<BE, u32>(scratch.borrow(), work_words);
    let (d2_digits, _) = take_host_typed::<BE, i64>(rest_scratch, d2_words);

    let res_size = res.size();
    let res_k_usize = res_k.as_usize();
    let cnv_lo = cnv_offset_lo as usize;

    macro_rules! dispatch_exec {
        ($a_slice:expr, $b_slice:expr, $res_slice:expr) => {
            if BE::should_serialize_inner() {
                if n >= 1024 {
                    execute_fused::<SerialTaskExecutor, SQ, 512, 128>(
                        table,
                        n,
                        base2k,
                        cnv_offset_hi,
                        cnv_lo,
                        a_size,
                        b_size,
                        $a_slice,
                        $b_slice,
                        $res_slice,
                        res_size,
                        res_k_usize,
                        key_raw,
                        rows,
                        dsize,
                        key_size,
                        product_limbs,
                        shape,
                        work,
                        d2_digits,
                    );
                } else {
                    execute_fused::<SerialTaskExecutor, SQ, 128, 128>(
                        table,
                        n,
                        base2k,
                        cnv_offset_hi,
                        cnv_lo,
                        a_size,
                        b_size,
                        $a_slice,
                        $b_slice,
                        $res_slice,
                        res_size,
                        res_k_usize,
                        key_raw,
                        rows,
                        dsize,
                        key_size,
                        product_limbs,
                        shape,
                        work,
                        d2_digits,
                    );
                }
            } else if n >= 1024 {
                execute_fused::<BE::TaskExecutor, SQ, 512, 128>(
                    table,
                    n,
                    base2k,
                    cnv_offset_hi,
                    cnv_lo,
                    a_size,
                    b_size,
                    $a_slice,
                    $b_slice,
                    $res_slice,
                    res_size,
                    res_k_usize,
                    key_raw,
                    rows,
                    dsize,
                    key_size,
                    product_limbs,
                    shape,
                    work,
                    d2_digits,
                );
            } else {
                execute_fused::<BE::TaskExecutor, SQ, 128, 128>(
                    table,
                    n,
                    base2k,
                    cnv_offset_hi,
                    cnv_lo,
                    a_size,
                    b_size,
                    $a_slice,
                    $b_slice,
                    $res_slice,
                    res_size,
                    res_k_usize,
                    key_raw,
                    rows,
                    dsize,
                    key_size,
                    product_limbs,
                    shape,
                    work,
                    d2_digits,
                );
            }
        };
    }

    match a {
        Some(a_ct) => {
            let a_ref = a_ct.to_backend_ref();
            let b_ref = b.map(|b_ct| b_ct.to_backend_ref());
            let mut res_mut = res.to_backend_mut();
            let a_slice = a_ref.data().raw();
            let b_slice = b_ref.as_ref().map(|r| r.data().raw());
            let res_slice = res_mut.data_mut().raw_mut();
            dispatch_exec!(a_slice, b_slice, res_slice);
        }
        None => {
            // Assign form (`res = res * b` or `res = res^2`): `res` is read completely in phase 1 before phase 6 writes it.
            let b_ref = b.map(|b_ct| b_ct.to_backend_ref());
            let mut res_mut = res.to_backend_mut();
            let res_ptr = res_mut.data_mut().raw_mut().as_mut_ptr();
            let res_len = res_mut.data_mut().raw_mut().len();
            // SAFETY: Phase 1 reads `a_slice` completely into `work` before Phase 6 writes `res_slice`.
            let a_slice = unsafe { std::slice::from_raw_parts(res_ptr as *const i64, res_len) };
            let res_slice = unsafe { std::slice::from_raw_parts_mut(res_ptr, res_len) };
            let b_slice = b_ref.as_ref().map(|r| r.data().raw());
            dispatch_exec!(a_slice, b_slice, res_slice);
        }
    }

    res.set_canonical(true);
    true
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn glwe_mul_relinearize_ci<BE, R, A, B, H>(
    module: &Module<BE>,
    cnv_offset: usize,
    res: &mut R,
    res_k: TorusPrecision,
    a: &A,
    b: &B,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend + poulpy_core::oep::GLWETensoringImpl<ConjugateInvariant>,
    for<'x> BE::BufRef<'x>: HostDataRef,
    for<'x> BE::BufMut<'x>: HostDataMut + HostBufMut<'x>,
    R: GLWEToBackendMut<BE, ConjugateInvariant> + GLWEInfos,
    A: GLWEToBackendRef<BE, ConjugateInvariant> + GLWEInfos,
    B: GLWEToBackendRef<BE, ConjugateInvariant> + GLWEInfos,
    H: GetTensorKey<BE, ConjugateInvariant>,
    Module<BE>: GLWETensoringReference<BE, ConjugateInvariant>,
{
    if !try_fused_one_pass::<BE, R, A, B, H, false>(module, cnv_offset, res, res_k, Some(a), Some(b), tsk, scratch) {
        module.glwe_mul_relinearize_reference(cnv_offset, res, res_k, a, b, tsk, scratch);
    }
}

pub(crate) fn glwe_mul_relinearize_assign_ci<BE, R, A, H>(
    module: &Module<BE>,
    cnv_offset: usize,
    res: &mut R,
    res_k: TorusPrecision,
    a: &A,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend + poulpy_core::oep::GLWETensoringImpl<ConjugateInvariant>,
    for<'x> BE::BufRef<'x>: HostDataRef,
    for<'x> BE::BufMut<'x>: HostDataMut + HostBufMut<'x>,
    R: GLWEToBackendMut<BE, ConjugateInvariant> + GLWEInfos,
    A: GLWEToBackendRef<BE, ConjugateInvariant> + GLWEInfos,
    H: GetTensorKey<BE, ConjugateInvariant>,
    Module<BE>: GLWETensoringReference<BE, ConjugateInvariant>,
{
    if !try_fused_one_pass::<BE, R, A, A, H, false>(module, cnv_offset, res, res_k, None, Some(a), tsk, scratch) {
        module.glwe_mul_relinearize_assign_reference(cnv_offset, res, res_k, a, tsk, scratch);
    }
}

pub(crate) fn glwe_square_relinearize_ci<BE, R, A, H>(
    module: &Module<BE>,
    cnv_offset: usize,
    res: &mut R,
    res_k: TorusPrecision,
    a: &A,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend + poulpy_core::oep::GLWETensoringImpl<ConjugateInvariant>,
    for<'x> BE::BufRef<'x>: HostDataRef,
    for<'x> BE::BufMut<'x>: HostDataMut + HostBufMut<'x>,
    R: GLWEToBackendMut<BE, ConjugateInvariant> + GLWEInfos,
    A: GLWEToBackendRef<BE, ConjugateInvariant> + GLWEInfos,
    H: GetTensorKey<BE, ConjugateInvariant>,
    Module<BE>: GLWETensoringReference<BE, ConjugateInvariant>,
{
    if !try_fused_one_pass::<BE, R, A, A, H, true>(module, cnv_offset, res, res_k, Some(a), None, tsk, scratch) {
        module.glwe_square_relinearize_reference(cnv_offset, res, res_k, a, tsk, scratch);
    }
}

pub(crate) fn glwe_square_relinearize_assign_ci<BE, R, H>(
    module: &Module<BE>,
    cnv_offset: usize,
    res: &mut R,
    res_k: TorusPrecision,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend + poulpy_core::oep::GLWETensoringImpl<ConjugateInvariant>,
    for<'x> BE::BufRef<'x>: HostDataRef,
    for<'x> BE::BufMut<'x>: HostDataMut + HostBufMut<'x>,
    R: GLWEToBackendMut<BE, ConjugateInvariant> + GLWEInfos,
    H: GetTensorKey<BE, ConjugateInvariant>,
    Module<BE>: GLWETensoringReference<BE, ConjugateInvariant>,
{
    type NoOp<B> = poulpy_core::layouts::GLWE<<B as Backend>::OwnedBuf, <B as Backend>::ZnxWord, ConjugateInvariant>;
    if !try_fused_one_pass::<BE, R, NoOp<BE>, NoOp<BE>, H, true>(module, cnv_offset, res, res_k, None, None, tsk, scratch) {
        module.glwe_square_relinearize_assign_reference(cnv_offset, res, res_k, tsk, scratch);
    }
}

#[cfg(test)]
mod tests {
    use poulpy_core::{
        Distribution, GetDistributionMut,
        api::{GLWETensorKeyEncryptSk, GLWETensorKeyPreparedFactory, GLWETensoring},
        layouts::{
            Base2K, Degree, Dnum, GLWE, GLWEAlloc, GLWELayout, GLWESecret, GLWESecretAlloc, GLWETensorKey, GLWETensorKeyAlloc,
            GLWETensorKeyLayout, GLWETensorKeyPrepared, ModuleCoreAlloc, Rank, TorusPrecision,
        },
        reference::operations::GLWETensoringReference,
    };
    use poulpy_hal::{
        AlignedBuf,
        api::{ModuleSource, ScratchOwnedAlloc, ScratchOwnedBorrow},
        layouts::{ConjugateInvariant, Module, ScratchOwned, ZnxView, ZnxViewMut},
        source::Source,
    };

    use super::*;

    fn fill_canonical(base2k: usize, k: usize, glwe: &mut GLWE<AlignedBuf, i64, ConjugateInvariant>, rng: &mut Source) {
        let size = k.div_ceil(base2k);
        let pad = size * base2k - k;
        let half = 1i64 << (base2k - 1);
        let mask = (1u64 << base2k) - 1;
        let pad_mask = !((1i64 << pad) - 1);
        for col in 0..2 {
            for limb in 0..size {
                for v in glwe.data_mut().at_mut(col, limb).iter_mut() {
                    let raw = (((rng.next_i64() as u64) & mask) as i64) - half;
                    *v = if limb + 1 == size && pad > 0 { raw & pad_mask } else { raw };
                }
            }
        }
        glwe.set_canonical(true);
    }

    fn check_ci_one_pass_parity<BE>(n: usize, base2k: usize, dsize: usize, dnum: usize)
    where
        BE: Ntt4x30AvxBackend<OwnedBuf = AlignedBuf>
            + poulpy_core::oep::GLWETensoringImpl<ConjugateInvariant>
            + poulpy_hal::oep::HalModuleImpl,
        for<'x> BE::BufRef<'x>: HostDataRef,
        for<'x> BE::BufMut<'x>: HostDataMut + HostBufMut<'x>,
        Module<BE>: ModuleSource
            + ModuleCoreAlloc<OwnedBuf = AlignedBuf, ZnxWord = i64>
            + GLWETensoring<BE, ConjugateInvariant>
            + GLWETensoringReference<BE, ConjugateInvariant>
            + GLWETensorKeyEncryptSk<BE, ConjugateInvariant>
            + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>
            + GLWEAlloc
            + GLWESecretAlloc
            + GLWETensorKeyAlloc,
        ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    {
        let module = Module::<BE>::new(n as u64);
        let mut source_xs = module.source([91; 32]);
        let mut source_xe = module.source([92; 32]);
        let mut source_xa = module.source([93; 32]);
        let k_digit = dsize * base2k;
        let k_aux = (dsize + 2) * base2k;
        let tsk_layout = GLWETensorKeyLayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            dnum: Dnum(dnum as u32),
            k_digit: TorusPrecision(k_digit as u32),
            k_aux: TorusPrecision(k_aux as u32),
            rank: Rank(1),
        };
        let mut sk: GLWESecret<AlignedBuf, i64, ConjugateInvariant> = module.glwe_secret_alloc(Rank(1));
        for v in sk.data_mut().raw_mut().iter_mut() {
            *v = (source_xs.next_i64().rem_euclid(3)) - 1;
        }
        *sk.dist_mut() = Distribution::TernaryProb(0.5);
        let mut tsk: GLWETensorKey<AlignedBuf, i64, ConjugateInvariant> = module.glwe_tensor_key_alloc_from_infos(&tsk_layout);
        let mut prep_scratch = ScratchOwned::<BE>::alloc(
            module
                .glwe_tensor_key_encrypt_sk_tmp_bytes(&tsk_layout)
                .max(module.glwe_tensor_key_prepare_tmp_bytes(&tsk_layout)),
        );
        module.glwe_tensor_key_encrypt_sk(&mut tsk, &sk, &mut source_xe, &mut source_xa, &mut prep_scratch.borrow());
        let mut tsk_prep: GLWETensorKeyPrepared<AlignedBuf, BE, ConjugateInvariant> =
            module.glwe_tensor_key_prepared_alloc_from_infos(&tsk_layout);
        module.glwe_tensor_key_prepare(&mut tsk_prep, &tsk, &mut prep_scratch.borrow());

        let max_k = dnum * dsize * base2k;
        let test_cases: &[(usize, usize, usize, usize)] = &[
            (max_k - 7, max_k - 7, max_k - base2k - 5, base2k + 3),
            (max_k - 7, max_k - 19, max_k - base2k - 11, 2 * base2k),
            (max_k, max_k, max_k - base2k, base2k),
        ];

        for &(ak, bk, res_k, cnv_offset) in test_cases {
            if ak == 0 || bk == 0 || res_k == 0 || cnv_offset < base2k {
                continue;
            }
            let a_layout = GLWELayout {
                n: Degree(n as u32),
                base2k: Base2K(base2k as u32),
                k: TorusPrecision(ak as u32),
                rank: Rank(1),
            };
            let b_layout = GLWELayout {
                k: TorusPrecision(bk as u32),
                ..a_layout
            };
            let res_layout = GLWELayout {
                k: TorusPrecision((res_k + base2k) as u32),
                ..a_layout
            };
            let mut a: GLWE<AlignedBuf, i64, ConjugateInvariant> = module.glwe_alloc_from_infos(&a_layout);
            let mut b: GLWE<AlignedBuf, i64, ConjugateInvariant> = module.glwe_alloc_from_infos(&b_layout);
            let bytes = module.glwe_mul_relinearize_tmp_bytes(&res_layout, a.size(), b.size(), a.k().max(b.k()), &tsk_prep);
            let mut scratch = ScratchOwned::<BE>::alloc(bytes);
            fill_canonical(base2k, ak, &mut a, &mut source_xa);
            fill_canonical(base2k, bk, &mut b, &mut source_xa);

            // 1. Out-of-place product.
            let mut got: GLWE<AlignedBuf, i64, ConjugateInvariant> = module.glwe_alloc_from_infos(&res_layout);
            let mut want: GLWE<AlignedBuf, i64, ConjugateInvariant> = module.glwe_alloc_from_infos(&res_layout);
            module.glwe_mul_relinearize_reference(
                cnv_offset,
                &mut want,
                TorusPrecision(res_k as u32),
                &a,
                &b,
                &tsk_prep,
                &mut scratch.borrow(),
            );
            let used = try_fused_one_pass::<BE, _, _, _, _, false>(
                &module,
                cnv_offset,
                &mut got,
                TorusPrecision(res_k as u32),
                Some(&a),
                Some(&b),
                &tsk_prep,
                &mut scratch.borrow(),
            );
            assert!(used, "expected fused path n={n} base2k={base2k} dsize={dsize} dnum={dnum}");
            assert_eq!(got.data().raw(), want.data().raw(), "mul mismatch n={n} ak={ak} bk={bk}");

            // 2. Out-of-place square.
            let mut got_sq: GLWE<AlignedBuf, i64, ConjugateInvariant> = module.glwe_alloc_from_infos(&res_layout);
            let mut want_sq: GLWE<AlignedBuf, i64, ConjugateInvariant> = module.glwe_alloc_from_infos(&res_layout);
            module.glwe_square_relinearize_reference(
                cnv_offset,
                &mut want_sq,
                TorusPrecision(res_k as u32),
                &a,
                &tsk_prep,
                &mut scratch.borrow(),
            );
            let used_sq = try_fused_one_pass::<BE, _, _, _, _, true>(
                &module,
                cnv_offset,
                &mut got_sq,
                TorusPrecision(res_k as u32),
                Some(&a),
                None::<&GLWE<AlignedBuf, i64, ConjugateInvariant>>,
                &tsk_prep,
                &mut scratch.borrow(),
            );
            assert!(used_sq, "expected fused square path");
            assert_eq!(got_sq.data().raw(), want_sq.data().raw(), "square mismatch n={n} ak={ak}");

            // 3. In-place square assign (when res_layout == a_layout).
            let mut got_assign: GLWE<AlignedBuf, i64, ConjugateInvariant> = module.glwe_alloc_from_infos(&a_layout);
            let mut want_assign: GLWE<AlignedBuf, i64, ConjugateInvariant> = module.glwe_alloc_from_infos(&a_layout);
            got_assign.data_mut().raw_mut().copy_from_slice(a.data().raw());
            want_assign.data_mut().raw_mut().copy_from_slice(a.data().raw());
            got_assign.set_canonical(true);
            want_assign.set_canonical(true);
            let bytes_assign = module.glwe_mul_relinearize_tmp_bytes(&a_layout, a.size(), a.size(), a.k(), &tsk_prep);
            let mut scratch_assign = ScratchOwned::<BE>::alloc(bytes_assign);
            module.glwe_square_relinearize_assign_reference(
                cnv_offset,
                &mut want_assign,
                TorusPrecision(res_k as u32),
                &tsk_prep,
                &mut scratch_assign.borrow(),
            );
            glwe_square_relinearize_assign_ci(
                &module,
                cnv_offset,
                &mut got_assign,
                TorusPrecision(res_k as u32),
                &tsk_prep,
                &mut scratch_assign.borrow(),
            );
            assert_eq!(
                got_assign.data().raw(),
                want_assign.data().raw(),
                "square assign mismatch n={n} ak={ak}"
            );
        }
    }

    #[test]
    fn ci_one_pass_fused_parity_serial() {
        check_ci_one_pass_parity::<NTT4x30Avx>(256, 52, 2, 3);
        check_ci_one_pass_parity::<NTT4x30Avx>(1024, 52, 4, 3);
        check_ci_one_pass_parity::<NTT4x30Avx>(1024, 36, 1, 4);
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn ci_one_pass_fused_parity_rayon() {
        check_ci_one_pass_parity::<super::super::NTT4x30AvxRayon>(256, 52, 2, 3);
        check_ci_one_pass_parity::<super::super::NTT4x30AvxRayon>(1024, 52, 4, 3);
        check_ci_one_pass_parity::<super::super::NTT4x30AvxRayon>(2048, 52, 8, 3);
    }
}
