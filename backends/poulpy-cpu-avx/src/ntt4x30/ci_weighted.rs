//! AVX2 fused weighted conjugate-invariant conversions
//! ([`GLWECIWeightedConversionImpl`](poulpy_core::oep::GLWECIWeightedConversionImpl)) for
//! `NTT4x30Avx` and `NTT4x30AvxRayon`.
//!
//! All online ciphertext transforms run at degree `N` (zero degree-`2N` NTTs online). Prepared
//! keys are weighted at degree `2N` during setup and packed into frequency-folded blocks of
//! centered Montgomery-scaled `i32` residues (`<< 32` for trace; `<< 31` for return embed so the
//! sum of the two square-root frequencies equals the exact integral even-indexed polynomial).
//! Reproduces [`GLWECIWeightedConversionReference`] bit for bit.

use core::arch::x86_64::*;
use std::mem::size_of;

use bytemuck::{cast_slice, cast_slice_mut};
use poulpy_core::{
    GLWEMulPlain, ScratchArenaTakeGLWE,
    layouts::{
        GGLWEBackendRef, GGLWEInfos, GLWECIWeightedEmbedLayout, GLWECIWeightedEmbedPrepared, GLWECIWeightedTraceLayout,
        GLWECIWeightedTracePrepared, GLWEInfos, GLWELayout, GLWESwitchingKeyLayout, GLWEToBackendMut, GLWEToBackendRef,
        IntPolyInfos, LWEInfos, Rank, SetK, TorusPrecision, ci_weighted_acc_limbs, digits_aligned, gglwe_at_backend_ref_from_ref,
    },
};
use poulpy_hal::{
    api::{HostBufMut, ScratchArenaTakeVecZnxDft, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes},
    execution::TaskExecutor,
    layouts::{
        ConjugateInvariant, DataViewMut, HostDataMut, HostDataRef, Module, ScalarZnxBackendRef, ScratchArena, Standard,
        VecZnxDftToBackendMut, ZnxView, ZnxViewMut,
    },
};

use super::{
    direct_linear::{Q, fold32, hi64, mont_reduce, pull, scale_center},
    packed, packed_table,
    tensor_fused::Ntt4x30AvxBackend,
};
use crate::hal_impl::take_host_typed;

type V = __m256i;

#[derive(Clone, Copy)]
struct SyncMutU32(*mut u32);
unsafe impl Sync for SyncMutU32 {}
unsafe impl Send for SyncMutU32 {}
impl SyncMutU32 {
    #[inline(always)]
    fn get(&self) -> *mut u32 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SyncMutI32(*mut i32);
unsafe impl Sync for SyncMutI32 {}
unsafe impl Send for SyncMutI32 {}
impl SyncMutI32 {
    #[inline(always)]
    fn get(&self) -> *mut i32 {
        self.0
    }
}

#[inline(always)]
fn wide_index<const TRACE: bool>(n: usize, f: usize, side: usize) -> usize {
    if TRACE {
        if side == 0 { f } else { 2 * n - 1 - f }
    } else {
        2 * f + side
    }
}

#[inline(always)]
fn input_index_embed(n: usize, f: usize, side: usize) -> usize {
    let t = 2 * f + side;
    if t < n { t } else { 2 * n - 1 - t }
}

#[inline(always)]
fn pack_pair<const TRACE: bool>(n: usize, block: usize, buf: &[u32], dst: &mut [i32]) {
    debug_assert_eq!(dst.len(), 16);
    let shift = if TRACE { 32 } else { 31 };
    for side in 0..2 {
        for j in 0..2 {
            let at = wide_index::<TRACE>(n, 2 * block + j, side);
            for p in 0..4 {
                dst[8 * side + 4 * j + p] = scale_center(buf[4 * at + p], Q[p], shift);
            }
        }
    }
}

#[inline(always)]
unsafe fn center_vec(v: V) -> V {
    unsafe {
        let q: V = core::mem::transmute([Q, Q]);
        _mm256_sub_epi32(v, _mm256_and_si256(q, _mm256_cmpgt_epi32(v, _mm256_srli_epi32::<1>(q))))
    }
}

/// Loads centered `Standard(N)` DFT pair for trace side `side ∈ {0, 1}` at rotated frequency `read`.
/// Both output frequencies `2*b` and `2*b + 1` share the same source index `read` (side 0) or
/// `n - 1 - read` (side 1).
#[inline(always)]
unsafe fn load_trace(src: *const u32, n: usize, w: usize, read: usize, col: usize, k: usize, side: usize) -> V {
    unsafe {
        let idx = if side == 0 { read } else { n - 1 - read };
        let v128 = _mm_loadu_si128(src.add((2 * k + col) * w + 4 * idx).cast());
        center_vec(_mm256_set_m128i(v128, v128))
    }
}

/// Loads centered `ConjugateInvariant(N)` DFT pair for embed block `block`, `side ∈ {0, 1}`.
#[inline(always)]
unsafe fn load_embed(src: *const u32, n: usize, w: usize, block: usize, col: usize, k: usize, side: usize) -> V {
    unsafe {
        let a = src.add((2 * k + col) * w);
        let i0 = input_index_embed(n, block * 2, side);
        let i1 = input_index_embed(n, block * 2 + 1, side);
        let v = _mm256_set_m128i(_mm_loadu_si128(a.add(4 * i1).cast()), _mm_loadu_si128(a.add(4 * i0).cast()));
        center_vec(v)
    }
}

#[inline(always)]
unsafe fn mac(a: &mut V, b: &mut V, v: V, vh: V, p: *const i32) {
    unsafe {
        let y = _mm256_loadu_si256(p.cast());
        *a = _mm256_add_epi64(*a, _mm256_mul_epi32(v, y));
        *b = _mm256_add_epi64(*b, _mm256_mul_epi32(vh, hi64(y)));
    }
}

/// Fast cache-blocked trace side accumulation for `(dnum = 3, dsize = 8)` (`<= 24` mask limbs,
/// `out_limbs <= 32`) grouping `U = 3` consecutive output limbs per tile.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn trace_block_3x8(
    b: usize,
    n: usize,
    a_size: usize,
    out_limbs: usize,
    key_limbs: usize,
    src: *const u32,
    matrices: &[i32],
    bodies: &[i32],
    perms: &[u32],
    dst: *mut u32,
) {
    const U: usize = 3;
    const DNUM: usize = 3;
    const DSIZE: usize = 8;
    const PROD: usize = DNUM * DSIZE;
    let w = 4 * n;
    let log_n = n.ilog2();
    let mat_blk_stride = key_limbs * DNUM * 32;
    let mat_term_stride = (n / 2) * mat_blk_stride;
    let body_term_stride = (n / 2) * 16;
    let zero = _mm256_setzero_si256();
    let q: V = unsafe { core::mem::transmute([Q, Q]) };

    unsafe {
        let mut acc = [[zero; 2]; 32];
        for (term, &p) in perms.iter().enumerate() {
            let read = pull(b, p, log_n);
            let m = matrices.as_ptr().add(term * mat_term_stride + b * mat_blk_stride);
            let body = bodies.as_ptr().add(term * body_term_stride + b * 16);
            for side in 0..2 {
                let mut x = [(zero, zero); PROD];
                for i in 0..DSIZE {
                    for j in 0..DNUM {
                        let h = j * DSIZE + (DSIZE - 1 - i);
                        if h >= a_size {
                            continue;
                        }
                        let v = load_trace(src, n, w, read, 1, h, side);
                        x[i * DNUM + j] = (v, hi64(v));
                    }
                }
                let key = m.add(8 * side);
                let body_s = body.add(8 * side);
                let bulk = (a_size / U) * U;
                for k in (0..bulk).step_by(U) {
                    let mut v = [(zero, zero, zero, zero); U];
                    for u in 0..U {
                        let bv = load_trace(src, n, w, read, 0, k + u, side);
                        let (ref mut al, ref mut ah, _, _) = v[u];
                        mac(al, ah, bv, hi64(bv), body_s);
                    }
                    for i in 0..PROD {
                        let (xv, xh) = *x.get_unchecked(i);
                        for u in 0..U {
                            let kp = key.add((DNUM * (k + u) + i) * 32);
                            let (ref mut l, ref mut h, ref mut c, ref mut d) = v[u];
                            mac(l, h, xv, xh, kp);
                            mac(c, d, xv, xh, kp.add(16));
                        }
                    }
                    for u in 0..U {
                        let (l, h, c, d) = v[u];
                        let slot = acc.get_unchecked_mut(k + u);
                        slot[0] = fold32(_mm256_add_epi32(slot[0], mont_reduce(l, h)), q);
                        slot[1] = fold32(_mm256_add_epi32(slot[1], mont_reduce(c, d)), q);
                    }
                }
                for k in bulk..out_limbs {
                    let (mut l, mut h, mut c, mut d) = (zero, zero, zero, zero);
                    if k < a_size {
                        let bv = load_trace(src, n, w, read, 0, k, side);
                        mac(&mut l, &mut h, bv, hi64(bv), body_s);
                    }
                    for i in 0..PROD {
                        let (xv, xh) = *x.get_unchecked(i);
                        let kp = key.add((DNUM * k + i) * 32);
                        mac(&mut l, &mut h, xv, xh, kp);
                        mac(&mut c, &mut d, xv, xh, kp.add(16));
                    }
                    let slot = acc.get_unchecked_mut(k);
                    slot[0] = fold32(_mm256_add_epi32(slot[0], mont_reduce(l, h)), q);
                    slot[1] = fold32(_mm256_add_epi32(slot[1], mont_reduce(c, d)), q);
                }
            }
        }
        for k in 0..out_limbs {
            for c in 0..2 {
                _mm256_storeu_si256(dst.add((2 * k + c) * w + 8 * b).cast(), acc[k][c]);
            }
        }
    }
}

/// General trace block accumulation supporting arbitrary `(dnum, dsize, a_size, out_limbs, num_terms)`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn trace_block_general(
    b: usize,
    n: usize,
    dnum: usize,
    dsize: usize,
    a_size: usize,
    out_limbs: usize,
    key_limbs: usize,
    src: *const u32,
    matrices: &[i32],
    bodies: &[i32],
    perms: &[u32],
    dst: *mut u32,
) {
    let w = 4 * n;
    let log_n = n.ilog2();
    let prod = dnum * dsize;
    let mat_blk_stride = key_limbs * dnum * 32;
    let mat_term_stride = (n / 2) * mat_blk_stride;
    let body_term_stride = (n / 2) * 16;
    let zero = _mm256_setzero_si256();
    let q: V = unsafe { core::mem::transmute([Q, Q]) };

    unsafe {
        let mut acc = vec![[zero; 2]; out_limbs];
        let mut x = vec![(zero, zero); prod];
        for (term, &p) in perms.iter().enumerate() {
            let read = pull(b, p, log_n);
            let m = matrices.as_ptr().add(term * mat_term_stride + b * mat_blk_stride);
            let body = bodies.as_ptr().add(term * body_term_stride + b * 16);
            for side in 0..2 {
                x.fill((zero, zero));
                for i in 0..dsize {
                    for j in 0..dnum {
                        let h = j * dsize + (dsize - 1 - i);
                        if h < a_size {
                            let v = load_trace(src, n, w, read, 1, h, side);
                            x[i * dnum + j] = (v, hi64(v));
                        }
                    }
                }
                let key = m.add(8 * side);
                let body_s = body.add(8 * side);
                for k in 0..out_limbs {
                    let mut first_chunk = true;
                    for start in (0..prod).step_by(31) {
                        let stop = (start + 31).min(prod);
                        let (mut l, mut h, mut c, mut d) = (zero, zero, zero, zero);
                        if first_chunk && k < a_size {
                            let bv = load_trace(src, n, w, read, 0, k, side);
                            mac(&mut l, &mut h, bv, hi64(bv), body_s);
                        }
                        first_chunk = false;
                        for (offset, &(xv, xh)) in x[start..stop].iter().enumerate() {
                            let kp = key.add((dnum * k + start + offset) * 32);
                            mac(&mut l, &mut h, xv, xh, kp);
                            mac(&mut c, &mut d, xv, xh, kp.add(16));
                        }
                        acc[k][0] = fold32(_mm256_add_epi32(acc[k][0], mont_reduce(l, h)), q);
                        acc[k][1] = fold32(_mm256_add_epi32(acc[k][1], mont_reduce(c, d)), q);
                    }
                }
            }
        }
        for k in 0..out_limbs {
            for c in 0..2 {
                _mm256_storeu_si256(dst.add((2 * k + c) * w + 8 * b).cast(), acc[k][c]);
            }
        }
    }
}

/// Embed block accumulation supporting arbitrary `(dnum, dsize, a_size, out_limbs)`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn embed_block(
    b: usize,
    n: usize,
    dnum: usize,
    dsize: usize,
    a_size: usize,
    out_limbs: usize,
    key_limbs: usize,
    src: *const u32,
    matrix: &[i32],
    body: &[i32],
    dst: *mut u32,
) {
    let w = 4 * n;
    let prod = dnum * dsize;
    let mat_blk_stride = key_limbs * dnum * 32;
    let zero = _mm256_setzero_si256();
    let q: V = unsafe { core::mem::transmute([Q, Q]) };

    unsafe {
        let m = matrix.as_ptr().add(b * mat_blk_stride);
        let body_b = body.as_ptr().add(b * 16);
        if prod <= 31 {
            let mut x = [[(zero, zero); 31]; 2];
            for side in 0..2 {
                for i in 0..dsize {
                    for j in 0..dnum {
                        let h = j * dsize + (dsize - 1 - i);
                        if h < a_size {
                            let v = load_embed(src, n, w, b, 1, h, side);
                            x[side][i * dnum + j] = (v, hi64(v));
                        }
                    }
                }
            }
            for k in 0..out_limbs {
                let (mut t, mut z) = (zero, zero);
                for side in 0..2 {
                    let (mut l, mut h, mut c, mut d) = (zero, zero, zero, zero);
                    if k < a_size {
                        let bv = load_embed(src, n, w, b, 0, k, side);
                        mac(&mut l, &mut h, bv, hi64(bv), body_b.add(8 * side));
                    }
                    let base = m.add(32 * k * dnum + 8 * side);
                    for i in 0..prod {
                        let (xv, xh) = *x.get_unchecked(side).get_unchecked(i);
                        let kp = base.add(32 * i);
                        mac(&mut l, &mut h, xv, xh, kp);
                        mac(&mut c, &mut d, xv, xh, kp.add(16));
                    }
                    t = _mm256_add_epi32(t, mont_reduce(l, h));
                    z = _mm256_add_epi32(z, mont_reduce(c, d));
                }
                _mm256_storeu_si256(dst.add(2 * k * w + 8 * b).cast(), fold32(t, q));
                _mm256_storeu_si256(dst.add((2 * k + 1) * w + 8 * b).cast(), fold32(z, q));
            }
        } else {
            let mut x = [vec![(zero, zero); prod], vec![(zero, zero); prod]];
            for side in 0..2 {
                for i in 0..dsize {
                    for j in 0..dnum {
                        let h = j * dsize + (dsize - 1 - i);
                        if h < a_size {
                            let v = load_embed(src, n, w, b, 1, h, side);
                            x[side][i * dnum + j] = (v, hi64(v));
                        }
                    }
                }
            }
            for k in 0..out_limbs {
                let (mut t, mut z) = (zero, zero);
                for side in 0..2 {
                    let mut first_chunk = true;
                    for start in (0..prod).step_by(31) {
                        let stop = (start + 31).min(prod);
                        let (mut l, mut h, mut c, mut d) = (zero, zero, zero, zero);
                        if first_chunk && k < a_size {
                            let bv = load_embed(src, n, w, b, 0, k, side);
                            mac(&mut l, &mut h, bv, hi64(bv), body_b.add(8 * side));
                        }
                        first_chunk = false;
                        let base = m.add(32 * (k * dnum + start) + 8 * side);
                        for (offset, &(xv, xh)) in x[side][start..stop].iter().enumerate() {
                            let kp = base.add(32 * offset);
                            mac(&mut l, &mut h, xv, xh, kp);
                            mac(&mut c, &mut d, xv, xh, kp.add(16));
                        }
                        t = fold32(_mm256_add_epi32(t, mont_reduce(l, h)), q);
                        z = fold32(_mm256_add_epi32(z, mont_reduce(c, d)), q);
                    }
                }
                _mm256_storeu_si256(dst.add(2 * k * w + 8 * b).cast(), t);
                _mm256_storeu_si256(dst.add((2 * k + 1) * w + 8 * b).cast(), z);
            }
        }
    }
}

fn prepare_weighted_tmp_bytes<BE>(module: &Module<BE>, key_layout: &GLWESwitchingKeyLayout) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    Module<BE>: GLWEMulPlain<BE, Standard>,
{
    let n2 = key_layout.n().as_usize();
    let limbs = key_layout.size();
    let row_layout = GLWELayout {
        n: key_layout.n(),
        base2k: key_layout.base2k(),
        k: key_layout.k(),
        rank: Rank(1),
    };
    let pt_layout = GLWELayout {
        n: key_layout.n(),
        base2k: key_layout.base2k(),
        k: TorusPrecision(key_layout.base2k().as_u32()),
        rank: Rank(0),
    };
    let row_buf = BE::scratch_aligned(BE::vec_znx_bytes_of(n2, 2, limbs));
    let dft_buf = BE::scratch_aligned(2 * limbs * 4 * n2 * size_of::<u32>());
    let mul_tmp = module.glwe_mul_plain_tmp_bytes(&row_layout, &row_layout, &pt_layout);
    row_buf + dft_buf + mul_tmp
}

#[allow(clippy::too_many_arguments)]
fn prepare_weighted_term<const TRACE: bool, BE, E, P>(
    module: &Module<BE>,
    kl: &GLWESwitchingKeyLayout,
    mat_dst: &mut [i32],
    body_dst: &mut [i32],
    key: &GGLWEBackendRef<'_, BE, Standard>,
    weight_pt: &P,
    weight_int: &ScalarZnxBackendRef<'_, BE, Standard>,
    encoded_k: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    E: TaskExecutor,
    Module<BE>: GLWEMulPlain<BE, Standard>,
    P: GLWEToBackendRef<BE, Standard> + IntPolyInfos + GLWEInfos,
{
    let n2 = kl.n().as_usize();
    let n = n2 / 2;
    let dnum = kl.dnum().as_usize();
    let limbs = kl.size();
    let w2 = 4 * n2;
    let blocks = n / 2;
    let table = packed_table::<Standard>(BE::base_module(module));

    let row_layout = GLWELayout {
        n: kl.n(),
        base2k: kl.base2k(),
        k: kl.k(),
        rank: Rank(1),
    };

    scratch.scope(|scratch| {
        let (mut weighted_row, scratch) = scratch.take_glwe_scratch::<_, Standard>(&row_layout);
        let (dft_buf, mut mul_scratch) = take_host_typed::<BE, u32>(scratch, 2 * limbs * w2);

        // 1. Body weight at degree 2N.
        packed::forward(table, n2, weight_int.at(0, 0), &mut dft_buf[..w2]);
        let body_ptr = SyncMutI32(body_dst.as_mut_ptr());
        let chunk = 32.min(blocks).max(1);
        let groups = blocks.div_ceil(chunk);
        E::for_each(groups, |g| {
            let start = g * chunk;
            let stop = (start + chunk).min(blocks);
            for blk in start..stop {
                let out = unsafe { std::slice::from_raw_parts_mut(body_ptr.get().add(blk * 16), 16) };
                pack_pair::<TRACE>(n, blk, &dft_buf[..w2], out);
            }
        });

        // 2. Weighted gadget rows.
        let dft_ptr = SyncMutU32(dft_buf.as_mut_ptr());
        let mat_ptr = SyncMutI32(mat_dst.as_mut_ptr());
        let mat_blk_len = limbs * dnum * 32;
        for row in 0..dnum {
            let src_row = gglwe_at_backend_ref_from_ref::<BE, Standard>(key, row, 0);
            let src_row_ref = &src_row;
            module.glwe_mul_plain(
                encoded_k,
                &mut weighted_row,
                &src_row_ref,
                weight_pt,
                &mut mul_scratch.borrow(),
            );
            let wref = weighted_row.to_backend_ref();
            let wdata = wref.data();
            E::for_each(2 * limbs, |idx| {
                let col = idx % 2;
                let limb = idx / 2;
                let dst = unsafe { std::slice::from_raw_parts_mut(dft_ptr.get().add(idx * w2), w2) };
                packed::forward(table, n2, wdata.at(col, limb), dst);
            });
            E::for_each(groups, |g| {
                let start = g * chunk;
                let stop = (start + chunk).min(blocks);
                for blk in start..stop {
                    let block_out = unsafe { std::slice::from_raw_parts_mut(mat_ptr.get().add(blk * mat_blk_len), mat_blk_len) };
                    for k in 0..limbs {
                        for col in 0..2 {
                            let j = ((k * dnum + row) * 2 + col) * 16;
                            pack_pair::<TRACE>(n, blk, &dft_buf[(2 * k + col) * w2..][..w2], &mut block_out[j..j + 16]);
                        }
                    }
                }
            });
        }
    });
}

pub(crate) fn trace_prepared_bytes_of<BE>(_module: &Module<BE>, layout: &GLWECIWeightedTraceLayout) -> (usize, usize)
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    let kl = &layout.key_layout;
    let n2 = kl.n().as_usize();
    assert!(
        n2.is_power_of_two() && (2 * packed::MIN_DEGREE..=packed::MAX_DEGREE).contains(&n2),
        "weighted CI trace 2N degree {n2} outside packed NTT range"
    );
    let n = n2 / 2;
    let mat_bytes = layout
        .num_terms()
        .checked_mul(64 * n)
        .and_then(|v| v.checked_mul(kl.dnum().as_usize()))
        .and_then(|v| v.checked_mul(kl.size()))
        .expect("glwe_ci_weighted_trace_prepared_bytes_of overflow");
    let body_bytes = layout
        .num_terms()
        .checked_mul(32 * n)
        .expect("glwe_ci_weighted_trace_prepared_bytes_of overflow");
    (mat_bytes, body_bytes)
}

pub(crate) fn trace_prepare_term_tmp_bytes<BE>(module: &Module<BE>, key_layout: &GLWESwitchingKeyLayout) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    Module<BE>: GLWEMulPlain<BE, Standard>,
{
    prepare_weighted_tmp_bytes(module, key_layout)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn trace_prepare_term<BE, E, P>(
    module: &Module<BE>,
    res: &mut GLWECIWeightedTracePrepared<BE::OwnedBuf, BE>,
    term: usize,
    key: &GGLWEBackendRef<'_, BE, Standard>,
    weight_pt: &P,
    weight_int: &ScalarZnxBackendRef<'_, BE, Standard>,
    encoded_k: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    E: TaskExecutor,
    Module<BE>: GLWEMulPlain<BE, Standard>,
    P: GLWEToBackendRef<BE, Standard> + IntPolyInfos + GLWEInfos,
{
    let kl = res.layout().key_layout;
    let num_terms = res.layout().num_terms();
    assert!(term < num_terms, "term ({term}) >= num_terms ({num_terms})");
    assert_eq!(key.n(), kl.n());
    assert_eq!(key.base2k(), kl.base2k());
    assert_eq!(key.dnum(), kl.dnum());
    assert_eq!(key.k_digit(), kl.k_digit());
    assert_eq!(key.k_offset().as_usize(), 0);
    assert_eq!(key.rank_in(), Rank(1));
    assert_eq!(key.rank_out(), Rank(1));
    assert_eq!(key.size(), kl.size());
    assert!(digits_aligned(kl.base2k(), kl.k_digit()));
    assert_eq!(weight_pt.n(), kl.n());
    assert_eq!(weight_pt.base2k(), kl.base2k());
    assert_eq!(weight_pt.size(), 1);
    assert_eq!(weight_int.n(), kl.n().as_usize());
    assert_eq!(weight_int.cols(), 1);
    assert!(
        scratch.available() >= trace_prepare_term_tmp_bytes(module, &kl),
        "glwe_ci_weighted_trace_prepare_term: insufficient scratch"
    );

    let n = kl.n().as_usize() / 2;
    let term_mat_i32 = 16 * n * kl.dnum().as_usize() * kl.size();
    let term_body_i32 = 8 * n;
    let (mat_buf, body_buf) = res.parts_mut();
    let mat_all: &mut [i32] = cast_slice_mut(mat_buf.as_mut());
    let body_all: &mut [i32] = cast_slice_mut(body_buf.as_mut());
    prepare_weighted_term::<true, BE, E, P>(
        module,
        &kl,
        &mut mat_all[term * term_mat_i32..(term + 1) * term_mat_i32],
        &mut body_all[term * term_body_i32..(term + 1) * term_body_i32],
        key,
        weight_pt,
        weight_int,
        encoded_k,
        scratch,
    );
}

pub(crate) fn trace_eval_tmp_bytes<BE, R, A>(
    module: &Module<BE>,
    res_infos: &R,
    a_infos: &A,
    layout: &GLWECIWeightedTraceLayout,
) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    Module<BE>: VecZnxIdftNormalizeTmpBytes,
    R: GLWEInfos,
    A: GLWEInfos,
{
    let kl = &layout.key_layout;
    let n = kl.n().as_usize() / 2;
    let base2k = kl.base2k().as_usize();
    let a_size = a_infos.max_size().min(kl.dnum().as_usize() * kl.dsize().as_usize());
    let out_limbs = ci_weighted_acc_limbs(a_size, res_infos.max_k().as_usize(), kl);
    let w = 4 * n;
    let core_buf = BE::scratch_aligned((2 * a_size + 2 * out_limbs) * w * size_of::<u32>());
    if (32..=58).contains(&base2k) {
        core_buf
    } else {
        core_buf
            + BE::scratch_aligned(2 * out_limbs * w * size_of::<u32>())
            + module.vec_znx_idft_normalize_tmp_bytes(res_infos.max_size(), out_limbs)
    }
}

pub(crate) fn trace_eval<BE, E, R, A>(
    module: &Module<BE>,
    res: &mut R,
    res_k: TorusPrecision,
    a: &A,
    prep: &GLWECIWeightedTracePrepared<BE::OwnedBuf, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    E: TaskExecutor,
    Module<BE>: VecZnxIdftNormalizeTmpBytes + VecZnxIdftNormalize<BE, ConjugateInvariant>,
    R: GLWEToBackendMut<BE, ConjugateInvariant> + GLWEInfos + SetK,
    A: GLWEToBackendRef<BE, Standard> + GLWEInfos,
{
    let layout = prep.layout();
    let kl = &layout.key_layout;
    let n2 = kl.n().as_usize();
    let n = n2 / 2;
    let base2k = kl.base2k().as_usize();
    let dnum = kl.dnum().as_usize();
    let dsize = kl.dsize().as_usize();
    let key_limbs = kl.size();
    let a_size = a.k().as_usize().div_ceil(base2k);
    let out_limbs = ci_weighted_acc_limbs(a_size, res_k.as_usize(), kl);
    let w = 4 * n;

    assert!(layout.num_terms() > 0);
    assert_eq!(a.n().as_usize(), n);
    assert_eq!(res.n().as_usize(), n);
    assert_eq!(a.base2k(), kl.base2k());
    assert_eq!(res.base2k(), kl.base2k());
    assert_eq!(a.rank(), Rank(1));
    assert_eq!(res.rank(), Rank(1));
    let a_ref = a.to_backend_ref();
    assert!(a_ref.is_canonical(), "weighted CI trace input must be canonical");
    assert!(a_size > 0 && a_size <= dnum * dsize);
    assert!(res_k.as_usize() > 0 && res_k.as_usize() <= res.max_k().as_usize());
    assert!(out_limbs + dsize - 1 <= key_limbs);
    assert!(
        scratch.available() >= trace_eval_tmp_bytes(module, res, a, layout),
        "glwe_ci_weighted_trace_eval: insufficient scratch"
    );

    let perms: Vec<u32> = layout
        .galois_elements
        .iter()
        .map(|&g| {
            assert!(g & 1 == 1, "weighted CI trace Galois element must be odd");
            g.rem_euclid(2 * n as i64) as u32
        })
        .collect();
    let matrices: &[i32] = cast_slice(prep.matrix_data().as_ref());
    let bodies: &[i32] = cast_slice(prep.body_data().as_ref());
    let base = BE::base_module(module);
    let table_std = packed_table::<Standard>(base);
    let table_ci = packed_table::<ConjugateInvariant>(base);
    let a_data = a_ref.data();

    scratch.scope(|scratch| {
        let (buf, rest) = take_host_typed::<BE, u32>(scratch, (2 * a_size + 2 * out_limbs) * w);
        let (src, acc) = buf.split_at_mut(2 * a_size * w);

        // Step 1: Forward-transform degree-N standard input limbs in [limb, col] order.
        let src_ptr = SyncMutU32(src.as_mut_ptr());
        E::for_each(2 * a_size, |idx| {
            let limb = idx / 2;
            let col = idx % 2;
            let dst = unsafe { std::slice::from_raw_parts_mut(src_ptr.get().add(idx * w), w) };
            packed::forward(table_std, n, a_data.at(col, limb), dst);
        });

        // Step 2: Frequency-folded weighted trace dot product across all terms.
        let blocks = n / 2;
        let chunk = 32.min(blocks).max(1);
        let groups = blocks.div_ceil(chunk);
        let acc_ptr = SyncMutU32(acc.as_mut_ptr());
        let use_fast = dnum == 3 && dsize == 8 && out_limbs <= 32;
        E::for_each(groups, |g| {
            let start = g * chunk;
            let stop = (start + chunk).min(blocks);
            for b in start..stop {
                unsafe {
                    if use_fast {
                        trace_block_3x8(
                            b,
                            n,
                            a_size,
                            out_limbs,
                            key_limbs,
                            src.as_ptr(),
                            matrices,
                            bodies,
                            &perms,
                            acc_ptr.get(),
                        );
                    } else {
                        trace_block_general(
                            b,
                            n,
                            dnum,
                            dsize,
                            a_size,
                            out_limbs,
                            key_limbs,
                            src.as_ptr(),
                            matrices,
                            bodies,
                            &perms,
                            acc_ptr.get(),
                        );
                    }
                }
            }
        });

        // Step 3: Inverse CI NTT + carry normalization directly into `res`.
        res.set_k(res_k);
        if (32..=58).contains(&base2k) {
            E::for_each(2 * out_limbs, |idx| {
                let slot = unsafe { std::slice::from_raw_parts_mut(acc_ptr.get().add(idx * w), w) };
                packed::inverse_in_place(table_ci, n, slot);
            });
            let mut res_mut = res.to_backend_mut();
            let res_data = res_mut.data_mut();
            let res_shape = res_data.shape();
            let res_size = res_data.size();
            for c in 0..2 {
                let res_stride = if res_shape.size() < 2 {
                    0
                } else {
                    res_shape.scalar_offset(c, 1) - res_shape.scalar_offset(c, 0)
                };
                let res_ptr = res_data.base_mut_ptr().wrapping_add(res_shape.scalar_offset(c, 0));
                unsafe {
                    packed::carry_normalize_tiled::<E>(
                        table_ci,
                        n,
                        base2k,
                        res_k.as_usize(),
                        0,
                        acc[c * w..].as_ptr(),
                        2 * w,
                        out_limbs,
                        res_ptr,
                        res_stride,
                        res_size,
                        None,
                    );
                }
            }
        } else {
            let (mut dft, mut norm_scratch) = rest.take_vec_znx_dft_scratch::<ConjugateInvariant>(n, 2, out_limbs);
            {
                let mut dft_mut = dft.to_backend_mut();
                let dft_u32: &mut [u32] = cast_slice_mut(dft_mut.data_mut().as_mut());
                dft_u32.copy_from_slice(acc);
            }
            let mut res_mut = res.to_backend_mut();
            for c in 0..2 {
                module.vec_znx_idft_normalize(
                    res_mut.data_mut(),
                    base2k,
                    res_k.as_usize(),
                    0,
                    c,
                    &mut dft.to_backend_mut(),
                    c,
                    base2k,
                    None,
                    None,
                    &mut norm_scratch.borrow(),
                );
            }
        }
        res.set_canonical(true);
        res.set_noise(None);
    });
}

pub(crate) fn embed_prepared_bytes_of<BE>(_module: &Module<BE>, layout: &GLWECIWeightedEmbedLayout) -> (usize, usize)
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    let kl = &layout.key_layout;
    let n2 = kl.n().as_usize();
    assert!(
        n2.is_power_of_two() && (2 * packed::MIN_DEGREE..=packed::MAX_DEGREE).contains(&n2),
        "weighted CI embed 2N degree {n2} outside packed NTT range"
    );
    let n = n2 / 2;
    let mat_bytes = (64 * n)
        .checked_mul(kl.dnum().as_usize())
        .and_then(|v| v.checked_mul(kl.size()))
        .expect("glwe_ci_weighted_embed_prepared_bytes_of overflow");
    let body_bytes = 32 * n;
    (mat_bytes, body_bytes)
}

pub(crate) fn embed_prepare_tmp_bytes<BE>(module: &Module<BE>, key_layout: &GLWESwitchingKeyLayout) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    Module<BE>: GLWEMulPlain<BE, Standard>,
{
    prepare_weighted_tmp_bytes(module, key_layout)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn embed_prepare<BE, E, P>(
    module: &Module<BE>,
    res: &mut GLWECIWeightedEmbedPrepared<BE::OwnedBuf, BE>,
    key: &GGLWEBackendRef<'_, BE, Standard>,
    weight_pt: &P,
    weight_int: &ScalarZnxBackendRef<'_, BE, Standard>,
    encoded_k: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    E: TaskExecutor,
    Module<BE>: GLWEMulPlain<BE, Standard>,
    P: GLWEToBackendRef<BE, Standard> + IntPolyInfos + GLWEInfos,
{
    let kl = res.layout().key_layout;
    assert_eq!(key.n(), kl.n());
    assert_eq!(key.base2k(), kl.base2k());
    assert_eq!(key.dnum(), kl.dnum());
    assert_eq!(key.k_digit(), kl.k_digit());
    assert_eq!(key.k_offset().as_usize(), 0);
    assert_eq!(key.rank_in(), Rank(1));
    assert_eq!(key.rank_out(), Rank(1));
    assert_eq!(key.size(), kl.size());
    assert!(digits_aligned(kl.base2k(), kl.k_digit()));
    assert_eq!(weight_pt.n(), kl.n());
    assert_eq!(weight_pt.base2k(), kl.base2k());
    assert_eq!(weight_pt.size(), 1);
    assert_eq!(weight_int.n(), kl.n().as_usize());
    assert_eq!(weight_int.cols(), 1);
    assert!(
        scratch.available() >= embed_prepare_tmp_bytes(module, &kl),
        "glwe_ci_weighted_embed_prepare: insufficient scratch"
    );

    let (mat_buf, body_buf) = res.parts_mut();
    let mat_all: &mut [i32] = cast_slice_mut(mat_buf.as_mut());
    let body_all: &mut [i32] = cast_slice_mut(body_buf.as_mut());
    prepare_weighted_term::<false, BE, E, P>(module, &kl, mat_all, body_all, key, weight_pt, weight_int, encoded_k, scratch);
}

pub(crate) fn embed_eval_tmp_bytes<BE, R, A>(
    module: &Module<BE>,
    res_infos: &R,
    a_infos: &A,
    layout: &GLWECIWeightedEmbedLayout,
) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    Module<BE>: VecZnxIdftNormalizeTmpBytes,
    R: GLWEInfos,
    A: GLWEInfos,
{
    let kl = &layout.key_layout;
    let n = kl.n().as_usize() / 2;
    let base2k = kl.base2k().as_usize();
    let a_size = a_infos.max_size().min(kl.dnum().as_usize() * kl.dsize().as_usize());
    let out_limbs = ci_weighted_acc_limbs(a_size, res_infos.max_k().as_usize(), kl);
    let w = 4 * n;
    let core_buf = BE::scratch_aligned((2 * a_size + 2 * out_limbs) * w * size_of::<u32>());
    if (32..=58).contains(&base2k) {
        core_buf
    } else {
        core_buf
            + BE::scratch_aligned(2 * out_limbs * w * size_of::<u32>())
            + module.vec_znx_idft_normalize_tmp_bytes(res_infos.max_size(), out_limbs)
    }
}

pub(crate) fn embed_eval<BE, E, R, A>(
    module: &Module<BE>,
    res: &mut R,
    res_k: TorusPrecision,
    a: &A,
    prep: &GLWECIWeightedEmbedPrepared<BE::OwnedBuf, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    E: TaskExecutor,
    Module<BE>: VecZnxIdftNormalizeTmpBytes + VecZnxIdftNormalize<BE, Standard>,
    R: GLWEToBackendMut<BE, Standard> + GLWEInfos + SetK,
    A: GLWEToBackendRef<BE, ConjugateInvariant> + GLWEInfos,
{
    let layout = prep.layout();
    let kl = &layout.key_layout;
    let n2 = kl.n().as_usize();
    let n = n2 / 2;
    let base2k = kl.base2k().as_usize();
    let dnum = kl.dnum().as_usize();
    let dsize = kl.dsize().as_usize();
    let key_limbs = kl.size();
    let a_size = a.k().as_usize().div_ceil(base2k);
    let out_limbs = ci_weighted_acc_limbs(a_size, res_k.as_usize(), kl);
    let w = 4 * n;

    assert_eq!(a.n().as_usize(), n);
    assert_eq!(res.n().as_usize(), n);
    assert_eq!(a.base2k(), kl.base2k());
    assert_eq!(res.base2k(), kl.base2k());
    assert_eq!(a.rank(), Rank(1));
    assert_eq!(res.rank(), Rank(1));
    let a_ref = a.to_backend_ref();
    assert!(a_ref.is_canonical(), "weighted CI embed input must be canonical");
    assert!(a_size > 0 && a_size <= dnum * dsize);
    assert!(res_k.as_usize() > 0 && res_k.as_usize() <= res.max_k().as_usize());
    assert!(out_limbs + dsize - 1 <= key_limbs);
    assert!(
        scratch.available() >= embed_eval_tmp_bytes(module, res, a, layout),
        "glwe_ci_weighted_embed_eval: insufficient scratch"
    );

    let matrix: &[i32] = cast_slice(prep.matrix_data().as_ref());
    let body: &[i32] = cast_slice(prep.body_data().as_ref());
    let base = BE::base_module(module);
    let table_ci = packed_table::<ConjugateInvariant>(base);
    let table_std = packed_table::<Standard>(base);
    let a_data = a_ref.data();

    scratch.scope(|scratch| {
        let (buf, rest) = take_host_typed::<BE, u32>(scratch, (2 * a_size + 2 * out_limbs) * w);
        let (src, acc) = buf.split_at_mut(2 * a_size * w);

        // Step 1: Forward-transform degree-N CI input limbs in [limb, col] order.
        let src_ptr = SyncMutU32(src.as_mut_ptr());
        E::for_each(2 * a_size, |idx| {
            let limb = idx / 2;
            let col = idx % 2;
            let dst = unsafe { std::slice::from_raw_parts_mut(src_ptr.get().add(idx * w), w) };
            packed::forward(table_ci, n, a_data.at(col, limb), dst);
        });

        // Step 2: Frequency-folded weighted embed dot product.
        let blocks = n / 2;
        let chunk = 32.min(blocks).max(1);
        let groups = blocks.div_ceil(chunk);
        let acc_ptr = SyncMutU32(acc.as_mut_ptr());
        E::for_each(groups, |g| {
            let start = g * chunk;
            let stop = (start + chunk).min(blocks);
            for b in start..stop {
                unsafe {
                    embed_block(
                        b,
                        n,
                        dnum,
                        dsize,
                        a_size,
                        out_limbs,
                        key_limbs,
                        src.as_ptr(),
                        matrix,
                        body,
                        acc_ptr.get(),
                    );
                }
            }
        });

        // Step 3: Inverse Standard NTT + carry normalization directly into `res`.
        res.set_k(res_k);
        if (32..=58).contains(&base2k) {
            E::for_each(2 * out_limbs, |idx| {
                let slot = unsafe { std::slice::from_raw_parts_mut(acc_ptr.get().add(idx * w), w) };
                packed::inverse_in_place(table_std, n, slot);
            });
            let mut res_mut = res.to_backend_mut();
            let res_data = res_mut.data_mut();
            let res_shape = res_data.shape();
            let res_size = res_data.size();
            for c in 0..2 {
                let res_stride = if res_shape.size() < 2 {
                    0
                } else {
                    res_shape.scalar_offset(c, 1) - res_shape.scalar_offset(c, 0)
                };
                let res_ptr = res_data.base_mut_ptr().wrapping_add(res_shape.scalar_offset(c, 0));
                unsafe {
                    packed::carry_normalize_tiled::<E>(
                        table_std,
                        n,
                        base2k,
                        res_k.as_usize(),
                        0,
                        acc[c * w..].as_ptr(),
                        2 * w,
                        out_limbs,
                        res_ptr,
                        res_stride,
                        res_size,
                        None,
                    );
                }
            }
        } else {
            let (mut dft, mut norm_scratch) = rest.take_vec_znx_dft_scratch::<Standard>(n, 2, out_limbs);
            {
                let mut dft_mut = dft.to_backend_mut();
                let dft_u32: &mut [u32] = cast_slice_mut(dft_mut.data_mut().as_mut());
                dft_u32.copy_from_slice(acc);
            }
            let mut res_mut = res.to_backend_mut();
            for c in 0..2 {
                module.vec_znx_idft_normalize(
                    res_mut.data_mut(),
                    base2k,
                    res_k.as_usize(),
                    0,
                    c,
                    &mut dft.to_backend_mut(),
                    c,
                    base2k,
                    None,
                    None,
                    &mut norm_scratch.borrow(),
                );
            }
        }
        res.set_canonical(true);
        res.set_noise(None);
    });
}
