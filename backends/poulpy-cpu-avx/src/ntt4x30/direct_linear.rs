//! AVX2 direct weighted-key linear stage ([`GLWEDirectLinearImpl`](poulpy_core::oep::GLWEDirectLinearImpl))
//! for `NTT4x30Avx` and `NTT4x30AvxRayon`.
//!
//! Prepared row storage packs each frequency pair contiguously in order
//! `[freq_block, col, row, key_digit, freq_in_pair, prime]` as centered Montgomery-scaled `i32`
//! residues (`x * 2^32 mod q` in `(-q/2, q/2]`). Public diagonals drop the `col` and `key_digit`
//! axes. Evaluation reproduces [`GLWEDirectLinearReference`] bit for bit for every power-of-two
//! degree in `[packed::MIN_DEGREE, packed::MAX_DEGREE]` and arbitrary `(input_limbs, key_limbs, rows)`.

use core::arch::x86_64::*;
use std::mem::size_of;

use bytemuck::{cast_slice, cast_slice_mut};
use poulpy_core::{
    GetDistribution,
    layouts::{
        GLWEDirectLinearDiagonalsPrepared, GLWEDirectLinearStage, GLWEDirectLinearStageBackendRef, GLWEDirectLinearStageLayout,
        GLWEDirectLinearStagePrepared, GLWEInfos, GLWESecretToBackendRef, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, Rank,
        SetK, TorusPrecision,
    },
    reference::direct_linear::GLWEDirectLinearReference,
};
use poulpy_cpu_portable::kernels::ntt4x30::primes::{PrimeSet, Primes30};
use poulpy_hal::{
    api::{HostBufMut, ScratchArenaTakeVecZnxDft, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes},
    execution::TaskExecutor,
    layouts::{
        DataViewMut, HostDataMut, HostDataRef, MatZnxBackendRef, Module, ScratchArena, Standard, VecZnxDftToBackendMut, ZnxView,
        ZnxViewMut, mat_znx_at_backend_ref_from_ref,
    },
    source::Source,
};

use super::{packed, packed_table, tensor_fused::Ntt4x30AvxBackend};
use crate::hal_impl::take_host_typed;

pub(super) const Q: [u32; 4] = Primes30::Q;
type V = __m256i;

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut u32);
unsafe impl Sync for SyncMutPtr {}
unsafe impl Send for SyncMutPtr {}
impl SyncMutPtr {
    #[inline(always)]
    fn get(&self) -> *mut u32 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SyncMutI32Ptr(*mut i32);
unsafe impl Sync for SyncMutI32Ptr {}
unsafe impl Send for SyncMutI32Ptr {}
impl SyncMutI32Ptr {
    #[inline(always)]
    fn get(&self) -> *mut i32 {
        self.0
    }
}

/// Maps standard-ring frequency index `f` under Galois automorphism `X -> X^p` (odd `p mod 2n`).
#[inline(always)]
pub(super) fn pull(f: usize, p: u32, log_n: u32) -> usize {
    let shift = 32 - log_n;
    let odd = 2 * ((f as u32).reverse_bits() >> shift) + 1;
    let mask = (1u32 << log_n) - 1;
    (((odd.wrapping_mul(p) >> 1) & mask).reverse_bits() >> shift) as usize
}

/// Scales canonical `[0, q)` residue `x` by `2^shift mod q` and centers into `(-q/2, q/2]`.
#[inline(always)]
pub(super) fn scale_center(x: u32, q: u32, shift: u32) -> i32 {
    let a = (((x as u64) << shift) % q as u64) as u32;
    a as i32 - if a > q / 2 { q as i32 } else { 0 }
}

#[inline(always)]
pub(super) unsafe fn fold32(x: V, q: V) -> V {
    unsafe { _mm256_min_epu32(x, _mm256_sub_epi32(x, q)) }
}

#[inline(always)]
pub(super) unsafe fn hi64(x: V) -> V {
    unsafe { _mm256_srli_epi64::<32>(x) }
}

#[inline(always)]
unsafe fn merge32(a: V, b: V) -> V {
    unsafe { _mm256_blend_epi32::<0xaa>(hi64(a), b) }
}

/// Signed Montgomery reduction `(a, b) * 2^-32 mod q` for sums `|acc| < 8 * q^2 < 2^63`
/// (up to 32 products of centered `(-q/2, q/2]` operands).
#[inline(always)]
pub(super) unsafe fn mont_reduce(a: V, b: V) -> V {
    unsafe {
        let q: V = core::mem::transmute([Q, Q]);
        let inv = _mm256_sub_epi32(_mm256_set1_epi32(2), q);
        let q2 = _mm256_add_epi32(q, q);
        let h = fold32(_mm256_add_epi32(merge32(a, b), q2), q2);
        let u = merge32(
            _mm256_mul_epu32(_mm256_mul_epu32(a, inv), q),
            _mm256_mul_epu32(_mm256_mul_epu32(b, hi64(inv)), hi64(q)),
        );
        fold32(fold32(_mm256_sub_epi32(_mm256_add_epi32(h, q), u), q2), q)
    }
}

/// Centers a slice of canonical `[0, q)` packed residues in place into `(-q/2, q/2]` (as `u32` bits).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn center_slice_avx(slice: &mut [u32]) {
    debug_assert_eq!(slice.len() % 8, 0);
    unsafe {
        let q: V = core::mem::transmute([Q, Q]);
        let half = _mm256_srli_epi32::<1>(q);
        let ptr = slice.as_mut_ptr().cast::<V>();
        for i in 0..slice.len() / 8 {
            let at = ptr.add(i);
            let x = _mm256_loadu_si256(at);
            _mm256_storeu_si256(at, _mm256_sub_epi32(x, _mm256_and_si256(q, _mm256_cmpgt_epi32(x, half))));
        }
    }
}

#[inline(always)]
unsafe fn gather(src: *const u32, at: usize) -> V {
    // Adjacent frequencies `(2*t, 2*t + 1)` have odd exponents differing by `n`, so for every odd `p`
    // their `p`-images are `(at, at ^ 1)`.
    unsafe {
        _mm256_set_m128i(
            _mm_loadu_si128(src.add((at ^ 1) * 4).cast()),
            _mm_loadu_si128(src.add(at * 4).cast()),
        )
    }
}

#[inline(always)]
unsafe fn mac(a: &mut [V; 2], x: [V; 2], y: V) {
    unsafe {
        a[0] = _mm256_add_epi64(a[0], _mm256_mul_epi32(x[0], y));
        a[1] = _mm256_add_epi64(a[1], _mm256_mul_epi32(x[1], hi64(y)));
    }
}

#[inline(always)]
unsafe fn unpack(x: V) -> [V; 2] {
    unsafe { [x, hi64(x)] }
}

#[inline(always)]
unsafe fn column_const<const L: usize, const K: usize, const R: usize>(
    x: &[[[V; 2]; L]; R],
    row: *const V,
    count: usize,
    dst: &mut [V; K],
) {
    unsafe {
        let mut acc = [[_mm256_setzero_si256(); 2]; K];
        for r in 0..count {
            let u = x.get_unchecked(r);
            for h in 0..K {
                let b = _mm256_loadu_si256(row.add(r * K + h));
                for j in 0..L {
                    if j <= h {
                        mac(acc.get_unchecked_mut(h - j), *u.get_unchecked(j), b);
                    }
                }
            }
        }
        let q: V = core::mem::transmute([Q, Q]);
        for h in 0..K {
            let [a, b] = acc[h];
            dst[h] = fold32(_mm256_add_epi32(dst[h], mont_reduce(a, b)), q);
        }
    }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn pair_const<const L: usize, const K: usize, const R: usize, const C: usize>(
    f: usize,
    w: usize,
    log_n: u32,
    src: *const u32,
    body: *const V,
    key: *const V,
    rot: &[u32],
    dst: *mut u32,
) {
    unsafe {
        let z = _mm256_setzero_si256();
        let q: V = core::mem::transmute([Q, Q]);
        let mut out = [[z; K]; 2];
        let mut input = [[[z; 2]; L]; R];
        let mut diagonal = [[z; 2]; L];
        for first in (0..rot.len()).step_by(R) {
            let count = (rot.len() - first).min(R);
            for r in 0..count {
                let t = first + r;
                let at = pull(f, *rot.get_unchecked(t), log_n);
                let d = _mm256_loadu_si256(body.add(t));
                for j in 0..L {
                    let u = gather(src.add(j * w), at);
                    mac(diagonal.get_unchecked_mut(j), unpack(u), d);
                    *input.get_unchecked_mut(r).get_unchecked_mut(L - 1 - j) = unpack(gather(src.add((L + j) * w), at));
                }
            }
            if (first / R + 1).is_multiple_of(C) || first + count == rot.len() {
                for j in 0..L {
                    let [a, b] = diagonal[j];
                    out[0][j] = fold32(_mm256_add_epi32(out[0][j], mont_reduce(a, b)), q);
                }
                diagonal = [[z; 2]; L];
            }
            for c in 0..2 {
                column_const::<L, K, R>(&input, key.add((rot.len() * c + first) * K), count, &mut out[c]);
            }
        }
        for c in 0..2 {
            for h in 0..K {
                _mm256_storeu_si256(dst.add((c * K + h) * w + 4 * f).cast(), out[c][h]);
            }
        }
    }
}

fn kernel_const<const L: usize, const K: usize, const R: usize, const C: usize, E: TaskExecutor>(
    n: usize,
    src: &[u32],
    body: &[i32],
    key: &[i32],
    rot: &[u32],
    dst: &mut [u32],
) {
    debug_assert!(K >= L && R * L <= 32 && R * C <= 32 && !rot.is_empty());
    let w = 4 * n;
    let log_n = n.ilog2();
    let blocks = n / 2;
    let key_blk_len = 2 * K * rot.len() * 8;
    let body_blk_len = rot.len() * 8;
    let chunk = 32.min(blocks).max(1);
    let groups = blocks.div_ceil(chunk);
    let out = SyncMutPtr(dst.as_mut_ptr());
    E::for_each(groups, |g| {
        let start = g * chunk;
        let stop = (start + chunk).min(blocks);
        for blk in start..stop {
            unsafe {
                pair_const::<L, K, R, C>(
                    2 * blk,
                    w,
                    log_n,
                    src.as_ptr(),
                    body.as_ptr().add(blk * body_blk_len).cast::<V>(),
                    key.as_ptr().add(blk * key_blk_len).cast::<V>(),
                    rot,
                    out.get(),
                );
            }
        }
    });
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn pair_general(
    f: usize,
    l: usize,
    k: usize,
    w: usize,
    log_n: u32,
    src: *const u32,
    body: *const V,
    key: *const V,
    rot: &[u32],
    dst: *mut u32,
) {
    unsafe {
        let z = _mm256_setzero_si256();
        let q: V = core::mem::transmute([Q, Q]);
        let mut out = [vec![z; k], vec![z; k]];
        let mut diag = vec![[z; 2]; l];
        let mut acc = [vec![[z; 2]; k], vec![[z; 2]; k]];
        let mut diag_terms = 0usize;
        let mut mask_terms = 0usize;
        let r_chunk = (32 / l).max(1);
        for (t, &p) in rot.iter().enumerate() {
            let at = pull(f, p, log_n);
            let d = _mm256_loadu_si256(body.add(t));
            for j in 0..l {
                let u = gather(src.add(j * w), at);
                mac(&mut diag[j], unpack(u), d);
            }
            diag_terms += 1;
            if diag_terms == 32 || t + 1 == rot.len() {
                for j in 0..l {
                    let [a, b] = diag[j];
                    out[0][j] = fold32(_mm256_add_epi32(out[0][j], mont_reduce(a, b)), q);
                    diag[j] = [z; 2];
                }
                diag_terms = 0;
            }

            if l <= 32 {
                for c in 0..2 {
                    let row = key.add((rot.len() * c + t) * k);
                    for j in 0..l {
                        let u = unpack(gather(src.add((l + l - 1 - j) * w), at));
                        for h in j..k {
                            let b = _mm256_loadu_si256(row.add(h));
                            mac(&mut acc[c][h - j], u, b);
                        }
                    }
                }
                mask_terms += 1;
                if mask_terms == r_chunk || t + 1 == rot.len() {
                    for c in 0..2 {
                        for h in 0..k {
                            let [a, b] = acc[c][h];
                            out[c][h] = fold32(_mm256_add_epi32(out[c][h], mont_reduce(a, b)), q);
                            acc[c][h] = [z; 2];
                        }
                    }
                    mask_terms = 0;
                }
            } else {
                // `l > 32`: flush every 32 inner terms to keep 64-bit accumulators below 8*q^2.
                for c in 0..2 {
                    let row = key.add((rot.len() * c + t) * k);
                    for j_start in (0..l).step_by(32) {
                        let j_end = (j_start + 32).min(l);
                        for j in j_start..j_end {
                            let u = unpack(gather(src.add((l + l - 1 - j) * w), at));
                            for h in j..k {
                                let b = _mm256_loadu_si256(row.add(h));
                                mac(&mut acc[c][h - j], u, b);
                            }
                        }
                        for h in 0..k {
                            let [a, b] = acc[c][h];
                            out[c][h] = fold32(_mm256_add_epi32(out[c][h], mont_reduce(a, b)), q);
                            acc[c][h] = [z; 2];
                        }
                    }
                }
            }
        }
        for c in 0..2 {
            for h in 0..k {
                _mm256_storeu_si256(dst.add((c * k + h) * w + 4 * f).cast(), out[c][h]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn kernel_general<E: TaskExecutor>(
    n: usize,
    l: usize,
    k: usize,
    src: &[u32],
    body: &[i32],
    key: &[i32],
    rot: &[u32],
    dst: &mut [u32],
) {
    let w = 4 * n;
    let log_n = n.ilog2();
    let blocks = n / 2;
    let key_blk_len = 2 * k * rot.len() * 8;
    let body_blk_len = rot.len() * 8;
    let chunk = 32.min(blocks).max(1);
    let groups = blocks.div_ceil(chunk);
    let out = SyncMutPtr(dst.as_mut_ptr());
    E::for_each(groups, |g| {
        let start = g * chunk;
        let stop = (start + chunk).min(blocks);
        for blk in start..stop {
            unsafe {
                pair_general(
                    2 * blk,
                    l,
                    k,
                    w,
                    log_n,
                    src.as_ptr(),
                    body.as_ptr().add(blk * body_blk_len).cast::<V>(),
                    key.as_ptr().add(blk * key_blk_len).cast::<V>(),
                    rot,
                    out.get(),
                );
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn pack_stage_batch<E: TaskExecutor>(
    dst: &mut [i32],
    n: usize,
    cols: usize,
    k: usize,
    rows: usize,
    first: usize,
    batch: usize,
    parts: &[u32],
) {
    let w = 4 * n;
    let blocks = n / 2;
    let blk_len = cols * k * rows * 8;
    let chunk = 32.min(blocks).max(1);
    let groups = blocks.div_ceil(chunk);
    let dst_ptr = SyncMutI32Ptr(dst.as_mut_ptr());
    E::for_each(groups, |g| {
        let start = g * chunk;
        let stop = (start + chunk).min(blocks);
        for blk in start..stop {
            let block = unsafe { std::slice::from_raw_parts_mut(dst_ptr.get().add(blk * blk_len), blk_len) };
            for c in 0..cols {
                let begin = (rows * c + first) * k * 8;
                for r in 0..batch {
                    for h in 0..k {
                        let at = ((r * cols + c) * k + h) * w + blk * 8;
                        let off = begin + (r * k + h) * 8;
                        for j in 0..8 {
                            block[off + j] = scale_center(parts[at + j], Q[j % 4], 32);
                        }
                    }
                }
            }
        }
    });
}

pub(crate) fn stage_encrypt_sk_tmp_bytes<BE>(module: &Module<BE>, layout: &GLWEDirectLinearStageLayout) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    Module<BE>: GLWEDirectLinearReference<BE>,
{
    module.glwe_direct_linear_stage_encrypt_sk_tmp_bytes_reference(layout)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_encrypt_sk<BE, S>(
    module: &Module<BE>,
    res: &mut GLWEDirectLinearStage<BE::OwnedBuf, BE::ZnxWord>,
    diagonals: &MatZnxBackendRef<'_, BE, Standard>,
    sk: &S,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    Module<BE>: GLWEDirectLinearReference<BE>,
    S: GLWESecretToBackendRef<BE, Standard> + GetDistribution,
{
    module.glwe_direct_linear_stage_encrypt_sk_reference(res, diagonals, sk, source_xe, source_xa, scratch);
}

pub(crate) fn stage_prepared_bytes_of<BE>(_module: &Module<BE>, layout: &GLWEDirectLinearStageLayout) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    assert_eq!(layout.rank, Rank(1), "direct linear stage requires rank 1");
    let n = layout.n.as_usize();
    assert!(
        n.is_power_of_two() && (packed::MIN_DEGREE..=packed::MAX_DEGREE).contains(&n),
        "direct linear stage degree {n} outside packed NTT range"
    );
    2usize
        .checked_mul(layout.num_rows())
        .and_then(|v| v.checked_mul(layout.key_limbs))
        .and_then(|v| v.checked_mul(4 * n))
        .and_then(|v| v.checked_mul(size_of::<i32>()))
        .expect("glwe_direct_linear_stage_prepared_bytes_of overflow")
}

pub(crate) fn stage_prepare_tmp_bytes<BE>(_module: &Module<BE>, layout: &GLWEDirectLinearStageLayout) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    let n = layout.n.as_usize();
    let batch = 4.min(layout.num_rows()).max(1);
    BE::scratch_aligned(batch * 2 * layout.key_limbs * 4 * n * size_of::<u32>())
}

pub(crate) fn stage_prepare<BE, E: TaskExecutor>(
    module: &Module<BE>,
    res: &mut GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE>,
    stage: &GLWEDirectLinearStageBackendRef<'_, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    assert_eq!(res.layout(), stage.layout());
    let layout = res.layout().clone();
    assert_eq!(layout.rank, Rank(1), "direct linear stage requires rank 1");
    let n = layout.n.as_usize();
    let k = layout.key_limbs;
    let rows = layout.num_rows();
    let w = 4 * n;
    let expected = stage_prepared_bytes_of(module, &layout);
    assert_eq!(res.data().as_ref().len(), expected);
    assert!(
        scratch.available() >= stage_prepare_tmp_bytes(module, &layout),
        "glwe_direct_linear_stage_prepare: insufficient scratch"
    );
    let table = packed_table::<Standard>(BE::base_module(module));
    let batch = 4.min(rows).max(1);
    let dst_i32: &mut [i32] = cast_slice_mut(res.data_mut().as_mut());
    scratch.scope(|scratch| {
        let (parts, _) = take_host_typed::<BE, u32>(scratch, batch * 2 * k * w);
        let parts_ptr = SyncMutPtr(parts.as_mut_ptr());
        for first in (0..rows).step_by(batch) {
            let count = (rows - first).min(batch);
            E::for_each(count * 2 * k, |idx| {
                let r = idx / (2 * k);
                let rem = idx % (2 * k);
                let c = rem / k;
                let h = rem % k;
                let row_mat = mat_znx_at_backend_ref_from_ref::<BE, Standard>(stage.data(), first + r, 0);
                let dst = unsafe { std::slice::from_raw_parts_mut(parts_ptr.get().add(idx * w), w) };
                packed::forward(table, n, row_mat.at(c, h), dst);
            });
            pack_stage_batch::<E>(dst_i32, n, 2, k, rows, first, count, &parts[..count * 2 * k * w]);
        }
    });
}

pub(crate) fn diagonals_prepared_bytes_of<BE>(_module: &Module<BE>, n: usize, num_rows: usize) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    assert!(
        n.is_power_of_two() && (packed::MIN_DEGREE..=packed::MAX_DEGREE).contains(&n),
        "direct linear diagonals degree {n} outside packed NTT range"
    );
    num_rows
        .checked_mul(4 * n)
        .and_then(|v| v.checked_mul(size_of::<i32>()))
        .expect("glwe_direct_linear_diagonals_prepared_bytes_of overflow")
}

pub(crate) fn diagonals_prepare_tmp_bytes<BE>(_module: &Module<BE>, n: usize, num_rows: usize) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    let batch = 8.min(num_rows).max(1);
    BE::scratch_aligned(batch * 4 * n * size_of::<u32>())
}

pub(crate) fn diagonals_prepare<BE, E: TaskExecutor>(
    module: &Module<BE>,
    res: &mut GLWEDirectLinearDiagonalsPrepared<BE::OwnedBuf, BE>,
    diagonals: &MatZnxBackendRef<'_, BE, Standard>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    let n = res.n().as_usize();
    let rows = res.num_rows();
    let w = 4 * n;
    assert_eq!(diagonals.n(), n);
    assert_eq!(diagonals.rows(), rows);
    assert_eq!(diagonals.cols_in(), 1);
    assert_eq!(diagonals.cols_out(), 1);
    assert_eq!(diagonals.size(), 1);
    assert_eq!(res.data().as_ref().len(), diagonals_prepared_bytes_of(module, n, rows));
    assert!(
        scratch.available() >= diagonals_prepare_tmp_bytes(module, n, rows),
        "glwe_direct_linear_diagonals_prepare: insufficient scratch"
    );
    let table = packed_table::<Standard>(BE::base_module(module));
    let batch = 8.min(rows).max(1);
    let dst_i32: &mut [i32] = cast_slice_mut(res.data_mut().as_mut());
    scratch.scope(|scratch| {
        let (parts, _) = take_host_typed::<BE, u32>(scratch, batch * w);
        let parts_ptr = SyncMutPtr(parts.as_mut_ptr());
        for first in (0..rows).step_by(batch) {
            let count = (rows - first).min(batch);
            E::for_each(count, |r| {
                let diag_r = mat_znx_at_backend_ref_from_ref::<BE, Standard>(diagonals, first + r, 0);
                let dst = unsafe { std::slice::from_raw_parts_mut(parts_ptr.get().add(r * w), w) };
                packed::forward(table, n, diag_r.at(0, 0), dst);
            });
            pack_stage_batch::<E>(dst_i32, n, 1, 1, rows, first, count, &parts[..count * w]);
        }
    });
}

pub(crate) fn stage_eval_tmp_bytes<BE, R, A>(
    module: &Module<BE>,
    res_infos: &R,
    _a_infos: &A,
    layout: &GLWEDirectLinearStageLayout,
) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    Module<BE>: VecZnxIdftNormalizeTmpBytes,
    R: GLWEInfos,
    A: GLWEInfos,
{
    let n = layout.n.as_usize();
    let base2k = layout.base2k.as_usize();
    let l = layout.input_limbs;
    let k = layout.key_limbs;
    let w = 4 * n;
    let core_buf = BE::scratch_aligned((2 * l + 2 * k) * w * size_of::<u32>());
    if (32..=58).contains(&base2k) {
        core_buf
    } else {
        let dft_buf = BE::scratch_aligned(2 * k * w * size_of::<u32>());
        let norm = module.vec_znx_idft_normalize_tmp_bytes(res_infos.max_size(), k);
        core_buf + dft_buf + norm
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_eval<BE, E, R, A>(
    module: &Module<BE>,
    res: &mut R,
    res_k: TorusPrecision,
    a: &A,
    diagonals: &GLWEDirectLinearDiagonalsPrepared<BE::OwnedBuf, BE>,
    stage: &GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    E: TaskExecutor,
    Module<BE>: VecZnxIdftNormalizeTmpBytes + VecZnxIdftNormalize<BE, Standard>,
    R: GLWEToBackendMut<BE, Standard> + GLWEInfos + SetK,
    A: GLWEToBackendRef<BE, Standard> + GLWEInfos,
{
    let layout = stage.layout();
    let n = layout.n.as_usize();
    let base2k = layout.base2k.as_usize();
    let l = layout.input_limbs;
    let k = layout.key_limbs;
    let w = 4 * n;

    assert_eq!(layout.rank, Rank(1), "direct linear stage requires rank 1");
    assert_eq!(a.n(), layout.n);
    assert_eq!(res.n(), layout.n);
    assert_eq!(diagonals.n(), layout.n);
    assert_eq!(a.base2k(), layout.base2k);
    assert_eq!(res.base2k(), layout.base2k);
    assert_eq!(diagonals.base2k(), layout.base2k);
    assert_eq!(a.rank(), Rank(1));
    assert_eq!(res.rank(), Rank(1));
    assert_eq!(diagonals.galois_elements(), layout.galois_elements.as_slice());
    let a_ref = a.to_backend_ref();
    assert!(a_ref.is_canonical(), "direct linear stage input must be canonical");
    let a_size = a.k().as_usize().div_ceil(base2k);
    assert!(
        a_size <= l,
        "direct linear stage input limbs ({a_size}) > stage input_limbs ({l})"
    );
    assert!(res_k.as_usize() > 0, "res_k must be nonzero");
    assert!(
        res_k.as_usize() <= res.max_k().as_usize(),
        "res_k ({}) > res.max_k ({})",
        res_k.as_usize(),
        res.max_k().as_usize()
    );
    assert!(res_k.as_usize().div_ceil(base2k) <= k, "res_k limbs > stage key_limbs ({k})");
    assert!(
        scratch.available() >= stage_eval_tmp_bytes(module, res, a, layout),
        "glwe_direct_linear_stage_eval: insufficient scratch"
    );

    let table = packed_table::<Standard>(BE::base_module(module));
    let rot: Vec<u32> = layout
        .galois_elements
        .iter()
        .map(|&g| {
            assert!(g & 1 == 1, "direct linear stage Galois element must be odd");
            g.rem_euclid(2 * n as i64) as u32
        })
        .collect();
    let body_i32: &[i32] = cast_slice(diagonals.data().as_ref());
    let key_i32: &[i32] = cast_slice(stage.data().as_ref());
    let a_data = a_ref.data();
    let a_active = a_size.min(a_data.size());

    scratch.scope(|scratch| {
        let (buf, rest) = take_host_typed::<BE, u32>(scratch, (2 * l + 2 * k) * w);
        let (src, acc) = buf.split_at_mut(2 * l * w);

        // Step 1: Forward-transform the 2*L input limbs and center residues mod Q while hot in cache.
        let src_ptr = SyncMutPtr(src.as_mut_ptr());
        E::for_each(2 * l, |idx| {
            let col = idx / l;
            let limb = idx % l;
            let dst = unsafe { std::slice::from_raw_parts_mut(src_ptr.get().add(idx * w), w) };
            if limb < a_active {
                packed::forward(table, n, a_data.at(col, limb), dst);
                unsafe { center_slice_avx(dst) };
            } else {
                dst.fill(0);
            }
        });

        // Step 2: Weighted fused rotation dot product across all rows.
        match (l, k) {
            (3, 6) => kernel_const::<3, 6, 9, 3, E>(n, src, body_i32, key_i32, &rot, acc),
            (3, 5) => kernel_const::<3, 5, 9, 3, E>(n, src, body_i32, key_i32, &rot, acc),
            (2, 4) => kernel_const::<2, 4, 16, 2, E>(n, src, body_i32, key_i32, &rot, acc),
            _ => kernel_general::<E>(n, l, k, src, body_i32, key_i32, &rot, acc),
        }

        // Step 3: Inverse NTT + carry normalization into `res`.
        res.set_k(res_k);
        if (32..=58).contains(&base2k) {
            let acc_ptr = SyncMutPtr(acc.as_mut_ptr());
            E::for_each(2 * k, |idx| {
                let slot = unsafe { std::slice::from_raw_parts_mut(acc_ptr.get().add(idx * w), w) };
                packed::inverse_in_place(table, n, slot);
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
                        table,
                        n,
                        base2k,
                        res_k.as_usize(),
                        0,
                        acc[c * k * w..].as_ptr(),
                        w,
                        k,
                        res_ptr,
                        res_stride,
                        res_size,
                        None,
                    );
                }
            }
        } else {
            let (mut dft, mut norm_scratch) = rest.take_vec_znx_dft_scratch::<Standard>(n, 2, k);
            {
                let mut dft_mut = dft.to_backend_mut();
                let dft_u32: &mut [u32] = cast_slice_mut(dft_mut.data_mut().as_mut());
                for c in 0..2 {
                    for h in 0..k {
                        let dst_off = (h * 2 + c) * w;
                        let src_off = (c * k + h) * w;
                        dft_u32[dst_off..dst_off + w].copy_from_slice(&acc[src_off..src_off + w]);
                    }
                }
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
