//! Public FFT first-factor projection for a grouped modulus raise under an ephemeral
//! subring secret `u(X^g)` (`g = 2^log_secret_gap`).
//!
//! When the first `CoeffsToSlots` factor merges `d` radix-2 layers (`D = 2^d` diagonals) and the
//! ephemeral raise secret lies in `Z[X^g]` (`1 <= g_exp <= d`), the `D` diagonals collapse into
//! `ROWS = 2^(d - g_exp)` distinct subring restrictions of the rotated mask `a` plus one direct
//! `D`-way decimated projection of the body `b`.
//!
//! Rather than computing `D` polynomial products in the ring, this plan evaluates the body
//! projection and all `ROWS` mask projections directly in the complex slot domain via the
//! backend's cached negacyclic `ReimFFT` / `ReimIFFT` plans, quantizing each result to a single
//! centered integer polynomial ready for [`poulpy_core::GLWEKeyswitchBatch`]. Nothing in this
//! plan depends on any secret or key material.

use std::f64::consts::PI;

use anyhow::{Result, ensure};
use bytemuck::cast_slice;
use poulpy_hal::{
    execution::{TaskExecutor, worker_count},
    layouts::{Backend, Module, Standard, VecZnxBackendMut, VecZnxBackendRef},
};

use crate::{
    CKKSResult,
    numerics::{CKKSFloat, ROOT_TABLE_LOG_ORDER},
    oep::{CKKSEncodingImpl, with_encoding_plans},
};

/// Precomputed permutation and twiddle tables for evaluating a depth-`d` first `CoeffsToSlots`
/// factor on a small ciphertext under a subring secret `u(X^(2^log_secret_gap))`.
///
/// The plan is purely public (determined solely by `(n, first_factor_depth, log_secret_gap, c2s_scaling)`)
/// and holds no backend-specific allocations: it delegates all negacyclic FFTs to the module's
/// cached `CKKSEncodingImpl<f64, Standard>` plans.
#[derive(Clone, Debug)]
pub struct GroupedPublicFftPlan {
    n: usize,
    first_factor_depth: usize,
    log_secret_gap: usize,
    c2s_scaling: f64,
    /// Flat `[ROWS][M]` index table into the `g`-way split forward FFT buffer `[g][S]`.
    perm: Vec<u32>,
    /// Flat `[ROWS][M]` complex twiddles including `c2s_scaling / (2 * ROWS * M)`.
    twist: Vec<[f64; 2]>,
    /// Length-`M` index table into the `D`-way body forward FFT buffer `[D][N / D]`.
    body_index: Vec<u32>,
}

/// Bit-reversed real slot index in `[0, n/2)` for an odd exponent `e ≡ 1 (mod 4)`.
///
/// Because every power of 5 is `1 mod 4`, `(e >> 1)` is always even, so bit-reversing its low
/// `log2(n)` bits places `0` in the top bit and lands strictly inside `[0, n/2)` (the real half
/// of a length-`n` Reim buffer `[re[0..n/2], im[0..n/2]]`).
#[inline]
fn reversed(e: usize, n: usize) -> usize {
    ((e >> 1) & (n - 1)).reverse_bits() >> (usize::BITS - n.trailing_zeros())
}

impl GroupedPublicFftPlan {
    /// Builds the public FFT projection tables for degree `n`, first-factor depth `d`, secret
    /// subring gap `2^log_secret_gap`, and overall `CoeffsToSlots` scaling `c2s_scaling`
    /// (excluding the `1 / (2 * M)` split-encode normalization, which this plan incorporates as
    /// `c2s_scaling / (2 * 2^d)`).
    pub fn new(n: usize, first_factor_depth: usize, log_secret_gap: usize, c2s_scaling: f64) -> Result<Self> {
        ensure!(
            n >= 4 && n.is_power_of_two(),
            "grouped public FFT requires power-of-two n >= 4, got {n}"
        );
        let log_n = n.ilog2() as usize;
        let log_m = log_n - 1;
        ensure!(
            first_factor_depth >= 1 && first_factor_depth <= log_m,
            "first_factor_depth ({first_factor_depth}) must be in 1..={log_m}"
        );
        ensure!(
            log_secret_gap >= 1 && log_secret_gap <= first_factor_depth,
            "log_secret_gap ({log_secret_gap}) must be in 1..={first_factor_depth}"
        );
        ensure!(
            c2s_scaling.is_finite() && c2s_scaling > 0.0,
            "c2s_scaling must be finite and positive, got {c2s_scaling}"
        );

        let m = n / 2;
        let d_ways = 1usize << first_factor_depth;
        let g = 1usize << log_secret_gap;
        let rows = d_ways / g;
        let s = n / g;
        let l_body = n / d_ways;
        let stride = m / d_ways;
        let half_g = m / g;

        let mut powers = Vec::with_capacity(m);
        let mut p = 1usize;
        let two_n_mask = 2 * n - 1;
        for _ in 0..m {
            powers.push(p);
            p = (5 * p) & two_n_mask;
        }

        // roots[k] = exp(-i * pi * k / S) * (c2s_scaling / (2 * ROWS * M))
        let order = 2 * s;
        let log_order = order.trailing_zeros();
        let root_scale = c2s_scaling / (2.0 * rows as f64 * m as f64);
        let roots: Vec<[f64; 2]> = (0..order)
            .map(|j| {
                let (c, sn) = if log_order <= ROOT_TABLE_LOG_ORDER {
                    let k = (order - j) % order;
                    f64::ckks_root_of_unity(k as u64, log_order)
                } else {
                    let (sn, c) = (-PI * j as f64 / s as f64).ckks_sin_cos();
                    (c, sn)
                };
                [c * root_scale, sn * root_scale]
            })
            .collect();

        let mut perm = vec![0u32; m * rows];
        let mut twist = vec![[0.0f64; 2]; m * rows];
        let mut body_index = vec![0u32; m];
        let shift_q = log_m - first_factor_depth;
        let rev_shift = usize::BITS - first_factor_depth as u32;
        let g_mask = g - 1;
        let order_mask = order - 1;

        for (j, &pj) in powers.iter().enumerate() {
            let q = (j >> shift_q).reverse_bits() >> rev_shift;
            let f = reversed(pj, n);
            body_index[f] = (q * l_body + reversed(pj, l_body)) as u32;
            let c = q & g_mask;
            let q_hi = q >> log_secret_gap;
            for r in 0..rows {
                let e = powers[(j + stride * r) % half_g];
                let h = r * m + f;
                perm[h] = (c * s + reversed(e, s)) as u32;
                twist[h] = roots[(e * q_hi) & order_mask];
            }
        }

        Ok(Self {
            n,
            first_factor_depth,
            log_secret_gap,
            c2s_scaling,
            perm,
            twist,
            body_index,
        })
    }

    /// Ring degree `N`.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Depth `d` of the first `CoeffsToSlots` factor.
    pub fn first_factor_depth(&self) -> usize {
        self.first_factor_depth
    }

    /// Logarithm of the ephemeral secret subring gap `g = 2^log_secret_gap`.
    pub fn log_secret_gap(&self) -> usize {
        self.log_secret_gap
    }

    /// Number of distinct subring-restricted mask projections (`ROWS = 2^(d - log_secret_gap)`).
    pub fn num_rows(&self) -> usize {
        1usize << (self.first_factor_depth - self.log_secret_gap)
    }

    /// Overall `CoeffsToSlots` scaling passed to [`Self::new`].
    pub fn c2s_scaling(&self) -> f64 {
        self.c2s_scaling
    }

    /// Splits `a` into `g = 2^log_secret_gap` cosets of length `S = N / g` and applies
    /// forward negacyclic FFTs in place into `split` (length `N`).
    fn split<BE: CKKSEncodingImpl<f64, Standard>>(
        &self,
        module: &Module<BE>,
        plans: &BE::Plans,
        a: &[f64],
        split: &mut [f64],
    ) -> CKKSResult<()> {
        let n = self.n;
        let g = 1usize << self.log_secret_gap;
        let s = n / g;
        debug_assert_eq!(a.len(), n);
        debug_assert_eq!(split.len(), n);

        // Process each coset c in 0..g.
        let mut results: Vec<CKKSResult<()>> = (0..g).map(|_| Ok(())).collect();
        let ptr_split = SyncMutF64(split.as_mut_ptr());
        let ptr_res = SyncMutRes(results.as_mut_ptr());
        BE::TaskExecutor::for_each(g, |c| {
            let part = unsafe { std::slice::from_raw_parts_mut(ptr_split.get().add(c * s), s) };
            for i in 0..s {
                part[i] = a[g * i + c];
            }
            let r = BE::ckks_encoding_reim_fft_host_with_plan(module, plans, part);
            unsafe { *ptr_res.get().add(c) = r };
        });
        for r in results {
            r?;
        }
        Ok(())
    }

    /// Evaluates the `D`-way decimated body projection of `b` (length `N`), scaled by
    /// `pad_factor`, and rounds ties-to-even into `out` (length `N`).
    fn body<BE: CKKSEncodingImpl<f64, Standard>>(
        &self,
        module: &Module<BE>,
        plans: &BE::Plans,
        b: &[f64],
        pad_factor: f64,
        out: &mut [i64],
    ) -> CKKSResult<()> {
        let n = self.n;
        let m = n / 2;
        let d_ways = 1usize << self.first_factor_depth;
        let l_body = n / d_ways;
        let l_half = l_body / 2;
        debug_assert_eq!(b.len(), n);
        debug_assert_eq!(out.len(), n);

        let mut tmp = vec![0.0f64; n];
        for q in 0..d_ways {
            let v = &mut tmp[q * l_body..(q + 1) * l_body];
            for i in 0..l_body {
                v[i] = b[q + d_ways * i];
            }
            BE::ckks_encoding_reim_fft_host_with_plan(module, plans, v)?;
        }

        let k_scale = self.c2s_scaling * pad_factor / (2.0 * m as f64);
        let mut slots = vec![0.0f64; n];
        for f in 0..m {
            let i = self.body_index[f] as usize;
            slots[f] = tmp[i] * k_scale;
            slots[f + m] = tmp[i + l_half] * k_scale;
        }
        BE::ckks_encoding_reim_ifft_host_with_plan(module, plans, &mut slots)?;
        round_ties_even_slice(&slots, out);
        Ok(())
    }

    /// Computes and quantizes one mask restriction row `r` (`0 <= r < num_rows()`) from the
    /// split forward FFT `split_x` (length `N`) using scratch `buf` (length `N`), writing the
    /// rounded integer polynomial into `out` (length `N`).
    #[allow(clippy::too_many_arguments)]
    fn quantize_row<BE: CKKSEncodingImpl<f64, Standard>>(
        &self,
        module: &Module<BE>,
        plans: &BE::Plans,
        r: usize,
        split_x: &[f64],
        pad_factor: f64,
        buf: &mut [f64],
        out: &mut [i64],
    ) -> CKKSResult<()> {
        let n = self.n;
        let m = n / 2;
        let s_half = (n >> self.log_secret_gap) / 2;
        debug_assert!(r < self.num_rows());
        debug_assert_eq!(split_x.len(), n);
        debug_assert_eq!(buf.len(), n);
        debug_assert_eq!(out.len(), n);

        let (re, im) = buf.split_at_mut(m);
        let perm = &self.perm[r * m..(r + 1) * m];
        let twist = &self.twist[r * m..(r + 1) * m];
        for f in 0..m {
            let t = perm[f] as usize;
            let [u, v] = twist[f];
            let (a, b) = (split_x[t], split_x[t + s_half]);
            re[f] = a.mul_add(u, -b * v);
            im[f] = a.mul_add(v, b * u);
        }
        BE::ckks_encoding_reim_ifft_host_with_plan(module, plans, buf)?;
        if pad_factor == 1.0 {
            round_ties_even_slice(buf, out);
        } else {
            for (x, y) in buf.iter().zip(out.iter_mut()) {
                *y = (*x * pad_factor).round_ties_even() as i64;
            }
        }
        Ok(())
    }

    /// Evaluates the grouped first-factor public FFT projection on a canonical rank-1 small
    /// ciphertext `src_data` (`cols = 2`, precision `k_small`, lifted by `scale_up` at radix
    /// `base2k`), populating:
    /// - `masks_out`: a `VecZnx` of shape `(n, cols = num_rows(), size = 1)` holding the
    ///   quantized integer mask restrictions `A_r`, and
    /// - `body_addend_out`: a `VecZnx` of shape `(n, cols = 1, size = k_large.div_ceil(base2k))`
    ///   holding the rounded body placed at torus position `k_large`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_into<BE: CKKSEncodingImpl<f64, Standard>>(
        &self,
        module: &Module<BE>,
        src_data: &VecZnxBackendRef<'_, BE, Standard>,
        k_small: usize,
        scale_up: usize,
        base2k: usize,
        k_large: usize,
        masks_out: &mut VecZnxBackendMut<'_, BE, Standard>,
        body_addend_out: &mut VecZnxBackendMut<'_, BE, Standard>,
    ) -> CKKSResult<()> {
        let n = self.n;
        let rows = self.num_rows();
        let src_limbs = k_small.div_ceil(base2k);
        let live = k_large.div_ceil(base2k);
        assert_eq!(src_data.n(), n);
        assert_eq!(src_data.cols(), 2);
        assert!(src_data.size() >= src_limbs);
        assert_eq!(masks_out.n(), n);
        assert_eq!(masks_out.cols(), rows);
        assert_eq!(masks_out.size(), 1);
        assert_eq!(body_addend_out.n(), n);
        assert_eq!(body_addend_out.cols(), 1);
        assert_eq!(body_addend_out.size(), live);

        // Download the small ciphertext's active limbs (2 * src_limbs * n * 8 bytes; 1 MiB at N=65536, 1 limb).
        let (b_f64, a_f64) = decode_small_ct_to_f64::<BE>(src_data, n, src_limbs, base2k);
        let pad_shift = (k_small + scale_up) as i32 - (src_limbs * base2k) as i32;
        let pad_factor = 2.0_f64.ckks_powi(pad_shift);

        let mut body_i64 = vec![0i64; n];
        let mut split_x = vec![0.0f64; n];

        with_encoding_plans::<BE, f64, Standard, _>(module, |plans| {
            // Compute body projection and split forward FFT of `a` concurrently.
            let (body_res, split_res) = BE::TaskExecutor::join(
                || self.body(module, plans, &b_f64, pad_factor, &mut body_i64),
                || self.split(module, plans, &a_f64, &mut split_x),
            );
            body_res?;
            split_res?;

            // Compute mask rows in bounded parallel batches so per-call heap usage stays small
            // (workers * n * 16 bytes, ~6 MiB at 6 threads and N = 65536) without mmap churn,
            // and write each row into the pre-allocated backend scratch `masks_out`.
            let workers = worker_count::<BE::TaskExecutor>(rows, rows);
            let mut fft_bufs = vec![0.0f64; workers * n];
            let mut row_i64s = vec![0i64; workers * n];
            let masks_shape = masks_out.shape();
            let row_bytes = n * size_of::<i64>();

            for batch_start in (0..rows).step_by(workers) {
                let batch_len = (rows - batch_start).min(workers);
                let mut batch_res: Vec<CKKSResult<()>> = (0..batch_len).map(|_| Ok(())).collect();
                let ptr_fft = SyncMutF64(fft_bufs.as_mut_ptr());
                let ptr_out = SyncMutI64(row_i64s.as_mut_ptr());
                let ptr_res = SyncMutRes(batch_res.as_mut_ptr());
                BE::TaskExecutor::for_each(batch_len, |w| {
                    let r = batch_start + w;
                    let buf = unsafe { std::slice::from_raw_parts_mut(ptr_fft.get().add(w * n), n) };
                    let out = unsafe { std::slice::from_raw_parts_mut(ptr_out.get().add(w * n), n) };
                    let res = self.quantize_row(module, plans, r, &split_x, pad_factor, buf, out);
                    unsafe { *ptr_res.get().add(w) = res };
                });
                for res in batch_res {
                    res?;
                }
                for w in 0..batch_len {
                    let r = batch_start + w;
                    let byte_off = masks_shape.scalar_offset(r, 0) * size_of::<i64>();
                    let mut dst_view = BE::region_mut_ref(masks_out.data_mut(), byte_off, row_bytes);
                    BE::copy_host_to_view(&mut dst_view, cast_slice(&row_i64s[w * n..(w + 1) * n]));
                }
            }
            Ok(())
        })?;

        // Place the rounded body integer polynomial at torus position `k_large` in balanced
        // base-2^base2k digits across `0..live` limbs.
        encode_body_addend::<BE>(&body_i64, n, base2k, k_large, body_addend_out);
        Ok(())
    }
}

/// Decodes columns 0 and 1 of `src_data` (`src_limbs` limbs at radix `base2k`) into host `f64`
/// vectors scaled so each coefficient equals its exact value times `2^(src_limbs * base2k)`.
fn decode_small_ct_to_f64<BE: Backend>(
    src_data: &VecZnxBackendRef<'_, BE, Standard>,
    n: usize,
    src_limbs: usize,
    base2k: usize,
) -> (Vec<f64>, Vec<f64>) {
    let shape = src_data.shape();
    let row_bytes = n * size_of::<i64>();
    let mut limb_buf = vec![0i64; n];
    let mut out = [vec![0.0f64; n], vec![0.0f64; n]];
    let radix = 2.0_f64.ckks_powi(base2k as i32);

    for (col, dst) in out.iter_mut().enumerate() {
        for limb in 0..src_limbs {
            let byte_off = shape.scalar_offset(col, limb) * size_of::<i64>();
            let view = BE::region_ref(src_data.data(), byte_off, row_bytes);
            BE::copy_view_to_host(&view, bytemuck::cast_slice_mut(&mut limb_buf));
            if limb == 0 {
                for (d, &x) in dst.iter_mut().zip(&limb_buf) {
                    *d = x as f64;
                }
            } else {
                for (d, &x) in dst.iter_mut().zip(&limb_buf) {
                    *d = d.mul_add(radix, x as f64);
                }
            }
        }
    }
    let [b, a] = out;
    (b, a)
}

/// Encodes `body_i64` (at torus position `k_large`, i.e., `body_i64[j] / 2^k_large`) as balanced
/// base-`2^base2k` limbs into `body_addend_out` (`cols = 1, size = live`).
fn encode_body_addend<BE: Backend>(
    body_i64: &[i64],
    n: usize,
    base2k: usize,
    k_large: usize,
    body_addend_out: &mut VecZnxBackendMut<'_, BE, Standard>,
) {
    let live = k_large.div_ceil(base2k);
    let pad = live * base2k - k_large;
    let half = 1i128 << (base2k - 1);
    let mask = (1i128 << base2k) - 1;
    let shape = body_addend_out.shape();
    let row_bytes = n * size_of::<i64>();

    // Determine how many low limbs can be nonzero: `|body_i64| < 2^63` -> `(body << pad)` takes
    // at most `(63 + pad + 1).div_ceil(base2k)` limbs from the bottom.
    let active_low = (64 + pad).div_ceil(base2k).min(live);
    let zero_top = live - active_low;
    let mut zeros = vec![0i64; n];
    for limb in 0..zero_top {
        let byte_off = shape.scalar_offset(0, limb) * size_of::<i64>();
        let mut dst_view = BE::region_mut_ref(body_addend_out.data_mut(), byte_off, row_bytes);
        BE::copy_host_to_view(&mut dst_view, cast_slice(&zeros));
    }
    zeros.clear();

    let mut limbs = vec![0i64; active_low * n];
    for (j, &x) in body_i64.iter().enumerate() {
        let mut v = (x as i128) << pad;
        for rev in 0..active_low {
            if v == 0 {
                break;
            }
            let digit = ((v + half) & mask) - half;
            let local_limb = active_low - 1 - rev;
            limbs[local_limb * n + j] = digit as i64;
            v = (v + half) >> base2k;
        }
    }
    for local_limb in 0..active_low {
        let limb = zero_top + local_limb;
        let byte_off = shape.scalar_offset(0, limb) * size_of::<i64>();
        let mut dst_view = BE::region_mut_ref(body_addend_out.data_mut(), byte_off, row_bytes);
        BE::copy_host_to_view(&mut dst_view, cast_slice(&limbs[local_limb * n..(local_limb + 1) * n]));
    }
}

#[inline]
fn round_ties_even_slice(src: &[f64], out: &mut [i64]) {
    for (x, y) in src.iter().zip(out.iter_mut()) {
        *y = x.round_ties_even() as i64;
    }
}

#[derive(Clone, Copy)]
struct SyncMutF64(*mut f64);
unsafe impl Sync for SyncMutF64 {}
unsafe impl Send for SyncMutF64 {}
impl SyncMutF64 {
    #[inline(always)]
    fn get(&self) -> *mut f64 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SyncMutI64(*mut i64);
unsafe impl Sync for SyncMutI64 {}
unsafe impl Send for SyncMutI64 {}
impl SyncMutI64 {
    #[inline(always)]
    fn get(&self) -> *mut i64 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SyncMutRes(*mut CKKSResult<()>);
unsafe impl Sync for SyncMutRes {}
unsafe impl Send for SyncMutRes {}
impl SyncMutRes {
    #[inline(always)]
    fn get(&self) -> *mut CKKSResult<()> {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CoeffsMeta,
        layouts::{DFTOutputFormat, DFTPlan, DFTType, dft_matrices::ckks_dft_matrices_gen},
        reference::encoding::EncodingPermutation,
    };
    use poulpy_core::layouts::{Evaluate, LinearTransformationStrategy, PlainRing};
    use poulpy_hal::{
        api::{ReimFFT, ReimIFFT, ReimM},
        layouts::galois_element,
    };

    /// Minimal pure-Rust negacyclic Reim FFT for unit-testing `GroupedPublicFftPlan` without
    /// pulling a backend crate into `poulpy-ckks`'s unit tests.
    struct TestFft {
        m: usize,
        roots: Vec<(f64, f64)>,
    }

    impl TestFft {
        fn new(m: usize) -> Self {
            let n = 2 * m;
            let order = 4 * m;
            let log_order = order.trailing_zeros();
            let roots = (0..n)
                .map(|j| {
                    let exp = (2 * poulpy_hal::bit_reverse(j, n) + 1) as u64;
                    f64::ckks_root_of_unity(exp % order as u64, log_order)
                })
                .collect();
            Self { m, roots }
        }
    }

    impl ReimM for TestFft {
        fn m(&self) -> usize {
            self.m
        }
    }

    impl ReimFFT<f64> for TestFft {
        fn reim_fft(&self, data: &mut [f64]) {
            let m = self.m;
            let n = 2 * m;
            assert_eq!(data.len(), n);
            let coeffs = data.to_vec();
            for j in 0..m {
                let (mut re, mut im) = (0.0, 0.0);
                let exp_base = 2 * poulpy_hal::bit_reverse(j, n) + 1;
                let order = 4 * m;
                let log_order = order.trailing_zeros();
                for (k, &c) in coeffs.iter().enumerate() {
                    let (cr, ci) = f64::ckks_root_of_unity(((exp_base * k) % order) as u64, log_order);
                    re += c * cr;
                    im += c * ci;
                }
                data[j] = re;
                data[j + m] = im;
            }
            let _ = &self.roots;
        }
    }

    impl ReimIFFT<f64> for TestFft {
        fn reim_ifft(&self, data: &mut [f64]) {
            let m = self.m;
            let n = 2 * m;
            assert_eq!(data.len(), n);
            let (re, im) = data.split_at(m);
            let re = re.to_vec();
            let im = im.to_vec();
            let order = 4 * m;
            let log_order = order.trailing_zeros();
            for (k, slot) in data.iter_mut().enumerate().take(n) {
                let mut sum = 0.0;
                for j in 0..m {
                    let exp_base = 2 * poulpy_hal::bit_reverse(j, n) + 1;
                    let idx = (order - ((exp_base * k) % order)) % order;
                    let (cr, ci) = f64::ckks_root_of_unity(idx as u64, log_order);
                    // Re((re + i*im) * (cr + i*ci)) = re*cr - im*ci
                    sum += re[j] * cr - im[j] * ci;
                }
                *slot = sum;
            }
        }
    }

    fn negacyclic_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
        let n = a.len();
        let mut out = vec![0.0; n];
        for (i, &ai) in a.iter().enumerate() {
            if ai == 0.0 {
                continue;
            }
            for (j, &bj) in b.iter().enumerate() {
                let idx = i + j;
                if idx < n {
                    out[idx] += ai * bj;
                } else {
                    out[idx - n] -= ai * bj;
                }
            }
        }
        out
    }

    fn automorphism(a: &[f64], p: usize) -> Vec<f64> {
        let n = a.len();
        let mut out = vec![0.0; n];
        for (i, &c) in a.iter().enumerate() {
            let idx = (i * p) % (2 * n);
            if idx < n {
                out[idx] += c;
            } else {
                out[idx - n] -= c;
            }
        }
        out
    }

    /// Verifies `GroupedPublicFftPlan` against direct polynomial DFT factor 0 in clear arithmetic:
    /// `body(b) + Σ_r A_r(a) * phi_{p_r}(s)` equals `Factor_0(b + a * s)` for arbitrary subring
    /// secrets `s(X^g)` across multiple `(N, d, g_exp)` parameter sets!
    #[test]
    fn grouped_public_fft_matches_direct_factor_zero() {
        let cases = [(32usize, 2usize, 1usize), (64, 3, 1), (64, 3, 2), (128, 4, 2), (256, 4, 2)];
        let scaling = 0.940893757297062 / 16.0;
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next_i64 = |bound: i64| -> i64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = ((state >> 20) as i64) % (2 * bound + 1);
            r - bound
        };

        for (n, d, g_exp) in cases {
            let log_n = n.ilog2() as usize;
            let m = n / 2;
            let g = 1 << g_exp;
            let rows = 1 << (d - g_exp);
            let d_ways = 1 << d;
            let l_body = n / d_ways;
            let s_len = n / g;
            let stride = m / d_ways;

            let plan = GroupedPublicFftPlan::new(n, d, g_exp, scaling).unwrap();

            // Random integer ciphertext (b, a) and subring secret s(X^g).
            let b_int: Vec<i64> = (0..n).map(|_| next_i64(1 << 20)).collect();
            let a_int: Vec<i64> = (0..n).map(|_| next_i64(1 << 20)).collect();
            let mut sk = vec![0.0f64; n];
            for i in (0..n).step_by(g) {
                sk[i] = next_i64(1) as f64;
            }
            let b_f: Vec<f64> = b_int.iter().map(|&x| x as f64).collect();
            let a_f: Vec<f64> = a_int.iter().map(|&x| x as f64).collect();

            // Expected: decrypt phase m_poly = b + a * sk, map to slots, apply Factor 0 with dyadic scaling.
            let phase: Vec<f64> = b_f.iter().zip(negacyclic_mul(&a_f, &sk)).map(|(x, y)| x + y).collect();
            let perm = EncodingPermutation::new(m).unwrap();
            let fft_full = TestFft::new(m);
            let mut phase_slots = phase.clone();
            perm.coeffs_to_slots_assign(&fft_full, &mut phase_slots).unwrap();

            let mut dft_plan = DFTPlan::new(
                DFTType::Encode,
                vec![(d, 1), (log_n - 1 - d, 1)],
                DFTOutputFormat::SplitRealAndImag,
                CoeffsMeta::from_delta_budget(40, 2),
            )
            .unwrap()
            .with_scaling(scaling)
            .unwrap();
            dft_plan.dyadic_first_factor_scaling = true;
            let factor0 = &ckks_dft_matrices_gen::<f64>(&dft_plan, log_n)[0];
            let (exp_re, exp_im) = factor0.evaluate(
                (&phase_slots[..m], &phase_slots[m..]),
                LinearTransformationStrategy::Direct,
                &PlainRing,
            );
            let mut exp_coeffs = Vec::with_capacity(n);
            exp_coeffs.extend_from_slice(&exp_re);
            exp_coeffs.extend_from_slice(&exp_im);
            perm.slots_to_coeffs_assign(&fft_full, &mut exp_coeffs).unwrap();

            // Actual via GroupedPublicFftPlan using TestFft.
            let fft_s = TestFft::new(s_len / 2);
            let fft_body = TestFft::new(l_body / 2);
            let mut split = vec![0.0; n];
            for c in 0..g {
                let part = &mut split[c * s_len..(c + 1) * s_len];
                for i in 0..s_len {
                    part[i] = a_f[g * i + c];
                }
                fft_s.reim_fft(part);
            }
            let mut tmp_b = vec![0.0; n];
            for q in 0..d_ways {
                let v = &mut tmp_b[q * l_body..(q + 1) * l_body];
                for i in 0..l_body {
                    v[i] = b_f[q + d_ways * i];
                }
                fft_body.reim_fft(v);
            }
            let k_scale = scaling / (2.0 * m as f64);
            let mut body_slots = vec![0.0; n];
            for f in 0..m {
                let i = plan.body_index[f] as usize;
                body_slots[f] = tmp_b[i] * k_scale;
                body_slots[f + m] = tmp_b[i + l_body / 2] * k_scale;
            }
            fft_full.reim_ifft(&mut body_slots);
            let mut got: Vec<f64> = body_slots.iter().map(|&x| x.round_ties_even()).collect();

            let mut buf = vec![0.0; n];
            for r in 0..rows {
                let (re, im) = buf.split_at_mut(m);
                let p_row = &plan.perm[r * m..(r + 1) * m];
                let t_row = &plan.twist[r * m..(r + 1) * m];
                for f in 0..m {
                    let t = p_row[f] as usize;
                    let [u, v] = t_row[f];
                    let (ar, ai) = (split[t], split[t + s_len / 2]);
                    re[f] = ar.mul_add(u, -ai * v);
                    im[f] = ar.mul_add(v, ai * u);
                }
                fft_full.reim_ifft(&mut buf);
                let a_r: Vec<f64> = buf.iter().map(|&x| x.round_ties_even()).collect();
                let rot_p = galois_element((r * stride) as i64, 2 * n as i64) as usize;
                let sk_rot = automorphism(&sk, rot_p);
                let prod = negacyclic_mul(&a_r, &sk_rot);
                for (g_c, p_c) in got.iter_mut().zip(prod) {
                    *g_c += p_c;
                }
            }

            // Rounding error is at most 0.5 per term times sqrt(rows * weight).
            let max_err = got.iter().zip(&exp_coeffs).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
            let bound = 0.5 + (rows * (n / g)) as f64;
            assert!(
                max_err <= bound,
                "case ({n}, {d}, {g_exp}): max_err={max_err} > bound={bound}"
            );
        }
    }
}
