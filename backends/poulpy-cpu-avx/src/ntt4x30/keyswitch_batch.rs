//! AVX2 batched single-digit keyswitch dot product
//! ([`GLWEKeyswitchBatchImpl`](poulpy_core::oep::GLWEKeyswitchBatchImpl)) for `NTT4x30Avx` and
//! `NTT4x30AvxRayon`.
//!
//! Prepared storage orders centered Montgomery-scaled `i32` residues as
//! `[freq_block, out_limb_col, row, freq_in_block, prime]` with 4 frequencies (`PAIRS = 2`) per
//! block (`16` `i32` = one 64-byte cache line per `(freq_block, out_limb_col, row)`). Output
//! ordering `out_limb_col = 2 * limb + col` matches `VecZnxDft` interleaved limb/column order
//! directly. Reproduces [`GLWEKeyswitchBatchReference`] bit for bit.

use core::arch::x86_64::*;
use std::mem::size_of;

use bytemuck::{cast_slice, cast_slice_mut};
use poulpy_core::layouts::{
    GGLWEBackendRef, GGLWEInfos, GLWEInfos, GLWEKeyswitchBatchPrepared, GLWESwitchingKeyLayout, GLWEToBackendMut, LWEInfos, Rank,
    SetK, TorusPrecision, gglwe_at_backend_ref_from_ref,
};
use poulpy_hal::{
    api::{HostBufMut, ScratchArenaTakeVecZnxDft, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes},
    execution::TaskExecutor,
    layouts::{
        DataViewMut, HostDataMut, HostDataRef, Module, ScratchArena, Standard, VecZnxBackendRef, VecZnxDftToBackendMut, ZnxView,
        ZnxViewMut,
    },
};

use super::{
    direct_linear::{Q, center_slice_avx, fold32, hi64, mont_reduce, scale_center},
    packed, packed_table,
    tensor_fused::Ntt4x30AvxBackend,
};
use crate::hal_impl::take_host_typed;

const PAIRS: usize = 2;
const FREQ_PER_BLK: usize = 2 * PAIRS;
const STRIDE_I32: usize = 4 * FREQ_PER_BLK; // 16 i32 = 64 bytes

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

#[target_feature(enable = "avx2")]
#[allow(clippy::needless_range_loop)]
unsafe fn block_64(idx: usize, n: usize, num_out: usize, src: &[u32], key_blk: &[i32], out: *mut u32) {
    let zero = _mm256_setzero_si256();
    let mut left = [[(zero, zero); PAIRS]; 64];
    unsafe {
        for r in 0..64 {
            for j in 0..PAIRS {
                let t = idx * FREQ_PER_BLK + j * 2;
                let x = _mm256_loadu_si256(src.as_ptr().add(4 * (r * n + t)).cast());
                *left.get_unchecked_mut(r).get_unchecked_mut(j) = (x, hi64(x));
            }
        }
        let q: V = core::mem::transmute([Q, Q]);
        let row_stride = 64 * STRIDE_I32;
        for k in 0..num_out {
            let row = key_blk.as_ptr().add(k * row_stride);
            let mut answer = [zero; PAIRS];
            for group in 0..2 {
                let mut a = [zero; PAIRS];
                let mut b = [zero; PAIRS];
                for r in 32 * group..32 * (group + 1) {
                    for j in 0..PAIRS {
                        let (x, z) = *left.get_unchecked(r).get_unchecked(j);
                        let y = _mm256_loadu_si256(row.add((r * PAIRS + j) * 8).cast());
                        a[j] = _mm256_add_epi64(a[j], _mm256_mul_epi32(x, y));
                        b[j] = _mm256_add_epi64(b[j], _mm256_mul_epi32(z, hi64(y)));
                    }
                }
                for j in 0..PAIRS {
                    answer[j] = _mm256_add_epi32(answer[j], mont_reduce(a[j], b[j]));
                }
            }
            for j in 0..PAIRS {
                _mm256_storeu_si256(out.add(k * n * 4 + 8 * (idx * PAIRS + j)).cast(), fold32(answer[j], q));
            }
        }
    }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::needless_range_loop)]
unsafe fn block_general(idx: usize, n: usize, rows: usize, num_out: usize, src: &[u32], key_blk: &[i32], out: *mut u32) {
    let zero = _mm256_setzero_si256();
    let q: V = unsafe { core::mem::transmute([Q, Q]) };
    let row_stride = rows * STRIDE_I32;
    unsafe {
        if rows <= 64 {
            let mut left = [[(zero, zero); PAIRS]; 64];
            for r in 0..rows {
                for j in 0..PAIRS {
                    let t = idx * FREQ_PER_BLK + j * 2;
                    let x = _mm256_loadu_si256(src.as_ptr().add(4 * (r * n + t)).cast());
                    *left.get_unchecked_mut(r).get_unchecked_mut(j) = (x, hi64(x));
                }
            }
            for k in 0..num_out {
                let row = key_blk.as_ptr().add(k * row_stride);
                let mut answer = [zero; PAIRS];
                for first in (0..rows).step_by(32) {
                    let stop = (first + 32).min(rows);
                    let mut a = [zero; PAIRS];
                    let mut b = [zero; PAIRS];
                    for r in first..stop {
                        for j in 0..PAIRS {
                            let (x, z) = *left.get_unchecked(r).get_unchecked(j);
                            let y = _mm256_loadu_si256(row.add((r * PAIRS + j) * 8).cast());
                            a[j] = _mm256_add_epi64(a[j], _mm256_mul_epi32(x, y));
                            b[j] = _mm256_add_epi64(b[j], _mm256_mul_epi32(z, hi64(y)));
                        }
                    }
                    for j in 0..PAIRS {
                        answer[j] = fold32(_mm256_add_epi32(answer[j], mont_reduce(a[j], b[j])), q);
                    }
                }
                for j in 0..PAIRS {
                    _mm256_storeu_si256(out.add(k * n * 4 + 8 * (idx * PAIRS + j)).cast(), answer[j]);
                }
            }
        } else {
            let mut left = [[(zero, zero); PAIRS]; 32];
            for first in (0..rows).step_by(32) {
                let count = (rows - first).min(32);
                for r in 0..count {
                    for j in 0..PAIRS {
                        let t = idx * FREQ_PER_BLK + j * 2;
                        let x = _mm256_loadu_si256(src.as_ptr().add(4 * ((first + r) * n + t)).cast());
                        *left.get_unchecked_mut(r).get_unchecked_mut(j) = (x, hi64(x));
                    }
                }
                for k in 0..num_out {
                    let row = key_blk.as_ptr().add(k * row_stride + first * STRIDE_I32);
                    let mut a = [zero; PAIRS];
                    let mut b = [zero; PAIRS];
                    for r in 0..count {
                        for j in 0..PAIRS {
                            let (x, z) = *left.get_unchecked(r).get_unchecked(j);
                            let y = _mm256_loadu_si256(row.add((r * PAIRS + j) * 8).cast());
                            a[j] = _mm256_add_epi64(a[j], _mm256_mul_epi32(x, y));
                            b[j] = _mm256_add_epi64(b[j], _mm256_mul_epi32(z, hi64(y)));
                        }
                    }
                    for j in 0..PAIRS {
                        let dst_p = out.add(k * n * 4 + 8 * (idx * PAIRS + j)).cast::<V>();
                        let reduced = mont_reduce(a[j], b[j]);
                        let val = if first == 0 {
                            reduced
                        } else {
                            fold32(_mm256_add_epi32(_mm256_loadu_si256(dst_p), reduced), q)
                        };
                        _mm256_storeu_si256(dst_p, val);
                    }
                }
            }
        }
    }
}

pub(crate) fn prepared_bytes_of<BE>(_module: &Module<BE>, key_layout: &GLWESwitchingKeyLayout, num_keys: usize) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    assert_eq!(key_layout.dnum().as_usize(), 1, "keyswitch batch requires dnum == 1");
    assert_eq!(key_layout.rank_in(), Rank(1), "keyswitch batch requires rank_in == 1");
    assert_eq!(key_layout.rank_out(), Rank(1), "keyswitch batch requires rank_out == 1");
    let n = key_layout.n().as_usize();
    assert!(
        n.is_power_of_two() && (packed::MIN_DEGREE..=packed::MAX_DEGREE).contains(&n),
        "keyswitch batch degree {n} outside packed NTT range"
    );
    num_keys
        .checked_mul(2 * key_layout.size())
        .and_then(|v| v.checked_mul(4 * n))
        .and_then(|v| v.checked_mul(size_of::<i32>()))
        .expect("glwe_keyswitch_batch_prepared_bytes_of overflow")
}

pub(crate) fn prepare_row_tmp_bytes<BE>(_module: &Module<BE>, key_layout: &GLWESwitchingKeyLayout) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    let n = key_layout.n().as_usize();
    BE::scratch_aligned(2 * key_layout.size() * 4 * n * size_of::<u32>())
}

pub(crate) fn prepare_row<BE, E: TaskExecutor>(
    module: &Module<BE>,
    res: &mut GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE>,
    row: usize,
    key: &GGLWEBackendRef<'_, BE, Standard>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
{
    let layout = *res.key_layout();
    let num_keys = res.num_keys();
    assert!(row < num_keys, "row ({row}) >= num_keys ({num_keys})");
    assert_eq!(key.n(), layout.n());
    assert_eq!(key.base2k(), layout.base2k());
    assert_eq!(key.dnum().as_usize(), 1);
    assert_eq!(key.rank_in(), Rank(1));
    assert_eq!(key.rank_out(), Rank(1));
    assert_eq!(key.size(), layout.size());
    assert!(
        scratch.available() >= prepare_row_tmp_bytes(module, &layout),
        "glwe_keyswitch_batch_prepare_row: insufficient scratch"
    );

    let n = layout.n().as_usize();
    let key_size = layout.size();
    let num_out = 2 * key_size;
    let w = 4 * n;
    let blocks = n / FREQ_PER_BLK;
    let table = packed_table::<Standard>(BE::base_module(module));
    let key_row = gglwe_at_backend_ref_from_ref::<BE, Standard>(key, 0, 0);
    let key_data = key_row.data();
    let dst_i32: &mut [i32] = cast_slice_mut(res.data_mut().as_mut());
    assert_eq!(dst_i32.len(), num_keys * num_out * w);

    scratch.scope(|scratch| {
        let (dft, _) = take_host_typed::<BE, u32>(scratch, num_out * w);
        let dft_ptr = SyncMutU32(dft.as_mut_ptr());
        E::for_each(num_out, |j| {
            let col = j % 2;
            let limb = j / 2;
            let dst = unsafe { std::slice::from_raw_parts_mut(dft_ptr.get().add(j * w), w) };
            packed::forward(table, n, key_data.at(col, limb), dst);
        });

        let chunk = 32.min(blocks).max(1);
        let groups = blocks.div_ceil(chunk);
        let dst_ptr = SyncMutI32(dst_i32.as_mut_ptr());
        E::for_each(groups, |g| {
            let start = g * chunk;
            let stop = (start + chunk).min(blocks);
            for blk in start..stop {
                for out_idx in 0..num_out {
                    let src_off = out_idx * w + blk * STRIDE_I32;
                    let dst_off = ((blk * num_out + out_idx) * num_keys + row) * STRIDE_I32;
                    let dst_slot = unsafe { std::slice::from_raw_parts_mut(dst_ptr.get().add(dst_off), STRIDE_I32) };
                    for j in 0..STRIDE_I32 {
                        dst_slot[j] = scale_center(dft[src_off + j], Q[j % 4], 32);
                    }
                }
            }
        });
    });
}

pub(crate) fn eval_tmp_bytes<BE, R>(
    module: &Module<BE>,
    res_infos: &R,
    key_layout: &GLWESwitchingKeyLayout,
    num_keys: usize,
) -> usize
where
    BE: Ntt4x30AvxBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    Module<BE>: VecZnxIdftNormalizeTmpBytes,
    R: GLWEInfos,
{
    let n = key_layout.n().as_usize();
    let base2k = key_layout.base2k().as_usize();
    let key_size = key_layout.size();
    let w = 4 * n;
    let core_buf = BE::scratch_aligned((num_keys + 2 * key_size) * w * size_of::<u32>());
    let fallback = BE::scratch_aligned(2 * key_size * w * size_of::<u32>())
        + module.vec_znx_idft_normalize_tmp_bytes(res_infos.max_size(), key_size);
    if (32..=58).contains(&base2k) {
        core_buf
    } else {
        core_buf + fallback
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval<BE, E, R>(
    module: &Module<BE>,
    res: &mut R,
    res_k: TorusPrecision,
    masks: &VecZnxBackendRef<'_, BE, Standard>,
    addend_body: Option<&VecZnxBackendRef<'_, BE, Standard>>,
    batch: &GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Ntt4x30AvxBackend,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut + HostBufMut<'a>,
    E: TaskExecutor,
    Module<BE>: VecZnxIdftNormalizeTmpBytes + VecZnxIdftNormalize<BE, Standard>,
    R: GLWEToBackendMut<BE, Standard> + GLWEInfos + SetK,
{
    let layout = batch.key_layout();
    let n = layout.n().as_usize();
    let base2k = layout.base2k().as_usize();
    let key_size = layout.size();
    let num_keys = batch.num_keys();
    let num_out = 2 * key_size;
    let w = 4 * n;

    assert!(num_keys > 0, "keyswitch batch must be non-empty");
    assert_eq!(res.n(), layout.n());
    assert_eq!(res.base2k(), layout.base2k());
    assert_eq!(res.rank(), Rank(1));
    assert_eq!(masks.n(), n);
    assert_eq!(masks.cols(), num_keys);
    assert_eq!(masks.size(), 1);
    if let Some(addend) = addend_body {
        assert_eq!(addend.n(), n);
        assert_eq!(addend.cols(), 1);
        assert!(
            addend.size() <= key_size || !(32..=58).contains(&base2k),
            "keyswitch batch addend_body size ({}) exceeds key_size ({key_size})",
            addend.size()
        );
    }
    assert!(res_k.as_usize() > 0 && res_k.as_usize() <= res.max_k().as_usize());
    assert!(res_k.as_usize().div_ceil(base2k) <= key_size);
    assert!(
        scratch.available() >= eval_tmp_bytes(module, res, layout, num_keys),
        "glwe_keyswitch_batch_eval: insufficient scratch"
    );

    let table = packed_table::<Standard>(BE::base_module(module));
    let key_i32: &[i32] = cast_slice(batch.data().as_ref());
    assert_eq!(key_i32.len(), num_keys * num_out * w);

    scratch.scope(|scratch| {
        let (buf, rest) = take_host_typed::<BE, u32>(scratch, (num_keys + num_out) * w);
        let (masks_dft, acc) = buf.split_at_mut(num_keys * w);

        // Step 1: Forward-transform all 1-limb masks and center mod Q in cache.
        let masks_ptr = SyncMutU32(masks_dft.as_mut_ptr());
        E::for_each(num_keys, |r| {
            let dst = unsafe { std::slice::from_raw_parts_mut(masks_ptr.get().add(r * w), w) };
            packed::forward(table, n, masks.at(r, 0), dst);
            unsafe { center_slice_avx(dst) };
        });

        // Step 2: Streaming dot product across frequency blocks.
        let blocks = n / FREQ_PER_BLK;
        let blk_len = num_out * num_keys * STRIDE_I32;
        let chunk = 32.min(blocks).max(1);
        let groups = blocks.div_ceil(chunk);
        let acc_ptr = SyncMutU32(acc.as_mut_ptr());
        E::for_each(groups, |g| {
            let start = g * chunk;
            let stop = (start + chunk).min(blocks);
            for blk in start..stop {
                let key_blk = &key_i32[blk * blk_len..(blk + 1) * blk_len];
                unsafe {
                    if num_keys == 64 {
                        block_64(blk, n, num_out, masks_dft, key_blk, acc_ptr.get());
                    } else {
                        block_general(blk, n, num_keys, num_out, masks_dft, key_blk, acc_ptr.get());
                    }
                }
            }
        });

        // Step 3: Inverse NTT + carry normalization (with optional `addend_body` on column 0).
        res.set_k(res_k);
        if (32..=58).contains(&base2k) {
            E::for_each(num_out, |idx| {
                let slot = unsafe { std::slice::from_raw_parts_mut(acc_ptr.get().add(idx * w), w) };
                packed::inverse_in_place(table, n, slot);
            });
            let add_raw = addend_body.and_then(|add| {
                if add.size() == 0 {
                    return None;
                }
                let shape = add.shape();
                let stride = if shape.size() < 2 {
                    0
                } else {
                    shape.scalar_offset(0, 1) - shape.scalar_offset(0, 0)
                };
                Some((add.base_ptr().wrapping_add(shape.scalar_offset(0, 0)), stride, add.size()))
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
                        acc[c * w..].as_ptr(),
                        2 * w,
                        key_size,
                        res_ptr,
                        res_stride,
                        res_size,
                        if c == 0 { add_raw } else { None },
                    );
                }
            }
        } else {
            let (mut dft, mut norm_scratch) = rest.take_vec_znx_dft_scratch::<Standard>(n, 2, key_size);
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
                    if c == 0 { addend_body.map(|b| (b, 0)) } else { None },
                    None,
                    &mut norm_scratch.borrow(),
                );
            }
        }
        res.set_canonical(true);
        res.set_noise(None);
    });
}
