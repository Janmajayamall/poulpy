//! The packed transform of the AVX2 backend, beside [`split`](super::split), at every degree from [`MIN_DEGREE`] to
//! [`MAX_DEGREE`].
//!
//! A register holds two coefficients for each of the four primes, the pair in the two 32-bit halves of a 64-bit lane,
//! so each butterfly instruction serves twice the coefficients of the split transform. Montgomery products by twiddles
//! in Montgomery form keep every value below `4q`, which fits a 32-bit half. The forward transform reads a limb of the
//! full degree and its last stage writes the packed `VecZnxDft` limb, four canonical residues per coefficient; the
//! inverse reads that limb in its first stage, and [`reconstruct`] lifts each coefficient from the CRT of its residues.
//! On the conjugate-invariant ring the forward transform folds `a_j - i a_(n-j)` on the way in, `i` the square root of
//! -1 of each prime, and [`reconstruct`] undoes it. The outputs are those of the split transform. The twiddle of a
//! butterfly block does not depend on the degree, so one table per ring, of the module's degree, serves every smaller
//! one. The strided and canonical outputs of the prepares stay on the split transform.
use core::arch::x86_64::*;

use poulpy_cpu_portable::kernels::ntt4x30::{
    fused::TOTAL_Q,
    ntt::modq_pow_portable as pow,
    primes::{PrimeSet, PrimeSetCrt4, Primes30},
};

type V = __m256i;

const Q: [u32; 4] = Primes30::Q;
/// A root of unity of order `2^LOG_ROOT_ORDER` modulo each prime.
const ROOT: [u32; 4] = Primes30::OMEGA;
const LOG_ROOT_ORDER: u32 = 19;
const CRT: [u32; 4] = Primes30::CRT_CST;
const P: u128 = TOTAL_Q;

/// The smallest and largest degrees the packed transform takes: eight coefficients fill the four registers `finish`
/// reads at once, and the root has the order the conjugate-invariant ring needs up to the largest.
pub(super) const MIN_DEGREE: usize = 8;
pub(super) const MAX_DEGREE: usize = 1 << 17;

/// Coefficients per cache-local subtree, two per 32-byte register: 1024 registers fill a 32 KiB L1 data cache.
const BLOCK: usize = 2048;

// Every value lies below 4q, within a 32-bit half. q = 1 mod 2^19 holds the roots of the largest transform and makes
// (q - 1)^2 vanish mod 2^32, so q - 2 is -1/q mod 2^32, the Montgomery factor of the twiddle pairs. Below 2^30, each
// residue and each 30-bit chunk of P / q keep the four-term sums of `reconstruct4` below 2^62, and P > 0.92 * 2^120
// bounds its quotient estimate one below the true quotient at most.
const _: () = {
    let mut i = 0;
    while i < 4 {
        assert!(Q[i] < 1 << 30 && Q[i] as u64 % (1 << LOG_ROOT_ORDER) == 1);
        i += 1;
    }
    assert!(P < 1 << 120 && P > 23 * (1 << 120) / 25);
    assert!(4 * MAX_DEGREE <= 1 << LOG_ROOT_ORDER && BLOCK.is_power_of_two() && MIN_DEGREE.is_power_of_two());
};

/// A twiddle per prime: its Montgomery form `w = t * 2^32 mod q` in the low half of a lane and `w * (q - 2) mod 2^32`
/// in the high half.
#[repr(align(32))]
#[derive(Clone, Copy, Default)]
struct W([u64; 4]);

impl W {
    fn new(t: impl Fn(usize) -> u32) -> Self {
        Self(std::array::from_fn(|i| {
            let w = (((t(i) as u64) << 32) % Q[i] as u64) as u32;
            w as u64 | ((w.wrapping_mul(Q[i] - 2) as u64) << 32)
        }))
    }
}

/// The twiddles of one ring, for every degree up to the largest it was built for.
pub(crate) struct PackedTable {
    ci: bool,
    /// Entry `m + b`, for `m` a power of two below the largest degree, belongs to block `b` of the layer of `m` blocks,
    /// whatever the degree: the forward roots, and their inverses in `inv`. Degree `n` reads the first `n`.
    fwd: Vec<W>,
    inv: Vec<W>,
    /// The square root of -1.
    imag: W,
    /// By `log2(n)`: `n^-1` (`(2n)^-1` on the conjugate-invariant ring) times the CRT weight, and `n^-1` times it for
    /// the constant coefficient of the conjugate-invariant ring.
    scales: Vec<(W, W)>,
    /// By `log2(n)`: fused last-butterfly CI unfold scales `[lo_a, lo_b, hi_a, hi_b]` (populated when `ci` is true).
    ci_unfold: Vec<[[u64; 4]; 4]>,
}

impl PackedTable {
    pub(crate) fn new(n: usize, ci: bool) -> Self {
        assert!(
            n.is_power_of_two() && (MIN_DEGREE..=MAX_DEGREE).contains(&n),
            "packed transform: degree outside the range it takes"
        );
        // Block b of the layer of m blocks reduces modulo X^(n/m) - z, z = s * s^(order * bitrev(b)) for s a root of
        // order 2 * order * m: the odd powers of a root of order 2n for the standard ring, of order 4n for the
        // conjugate-invariant one. Each layer runs through its blocks in bit-reversed order, one product per entry.
        let order = if ci { 4 } else { 2 };
        let root = |e: i64| -> [u64; 4] { std::array::from_fn(|i| pow(ROOT[i], e, Q[i]) as u64) };
        let product = |x: [u64; 4], y: [u64; 4]| -> [u64; 4] { std::array::from_fn(|i| x[i] * y[i] % Q[i] as u64) };
        let mut fwd = vec![W::default(); n];
        let mut inv = vec![W::default(); n];
        for log in 0..n.ilog2() {
            let m = 1usize << log;
            let e = ((1 << LOG_ROOT_ORDER) / (2 * order * m)) as i64;
            let (step, step_inv) = (root(order as i64 * e), root(-(order as i64) * e));
            let (mut z, mut z_inv) = (root(e), root(-e));
            for j in 0..m {
                let b = (j as u32).reverse_bits().checked_shr(32 - log).unwrap_or(0) as usize;
                fwd[m + b] = W::new(|i| z[i] as u32);
                inv[m + b] = W::new(|i| z_inv[i] as u32);
                z = product(z, step);
                z_inv = product(z_inv, step_inv);
            }
        }
        let scale = |den: usize| W::new(|i| ((pow(den as u32, -1, Q[i]) as u64 * CRT[i] as u64) % Q[i] as u64) as u32);
        let scales = (0..=n.ilog2())
            .map(|log| {
                let d = 1usize << log;
                (scale(if ci { 2 * d } else { d }), scale(d))
            })
            .collect();
        let ci_unfold = if ci {
            let u8 = root(1 << (LOG_ROOT_ORDER - 3));
            let i4 = product(u8, u8);
            let ui: [u64; 4] = std::array::from_fn(|r| (Q[r] as u64 - i4[r]) * u8[r] % Q[r] as u64);
            (0..=n.ilog2())
                .map(|log| {
                    let d = 1usize << log;
                    let b: [u64; 4] = std::array::from_fn(|r| {
                        let q = Q[r] as u64;
                        let inv_2d = pow((2 * d) as u32, -1, Q[r]) as u64;
                        (((inv_2d * CRT[r] as u64) % q) << 32) % q
                    });
                    [
                        b,
                        std::array::from_fn(|r| b[r] * u8[r] % Q[r] as u64),
                        std::array::from_fn(|r| b[r] * ui[r] % Q[r] as u64),
                        std::array::from_fn(|r| b[r] * i4[r] % Q[r] as u64),
                    ]
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            ci,
            fwd,
            inv,
            imag: W::new(|i| pow(ROOT[i], 1 << (LOG_ROOT_ORDER - 2), Q[i])),
            scales,
            ci_unfold,
        }
    }

    /// Panics unless the table serves degree `n`.
    fn check(&self, n: usize) {
        assert!(
            n.is_power_of_two() && MIN_DEGREE <= n && n <= self.fwd.len(),
            "packed transform: degree the table does not serve"
        );
    }
}

#[inline(always)]
unsafe fn prime() -> V {
    unsafe { _mm256_set_epi64x(Q[3] as i64, Q[2] as i64, Q[1] as i64, Q[0] as i64) }
}
/// The low half of each lane copied into its high half.
#[inline(always)]
unsafe fn dup(x: V) -> V {
    unsafe { _mm256_shuffle_epi32::<0xa0>(x) }
}
#[inline(always)]
unsafe fn hi(x: V) -> V {
    unsafe { _mm256_srli_epi64::<32>(x) }
}
/// Each 32-bit half below `2p` mapped below `p`.
#[inline(always)]
unsafe fn fold(x: V, p: V) -> V {
    unsafe { _mm256_min_epu32(x, _mm256_sub_epi32(x, p)) }
}
/// The high half of each lane of `x` beside the high half of each lane of `y`.
#[inline(always)]
unsafe fn merge(x: V, y: V) -> V {
    unsafe { _mm256_blend_epi32::<0xaa>(hi(x), y) }
}
#[inline(always)]
unsafe fn load(p: *const V) -> V {
    unsafe { _mm256_loadu_si256(p) }
}
#[inline(always)]
unsafe fn store(p: *mut V, x: V) {
    unsafe { _mm256_storeu_si256(p, x) }
}
#[inline(always)]
unsafe fn add(x: V, y: V) -> V {
    unsafe { _mm256_add_epi32(x, y) }
}
#[inline(always)]
unsafe fn sub(x: V, y: V) -> V {
    unsafe { _mm256_sub_epi32(x, y) }
}
#[inline(always)]
unsafe fn mul(x: V, y: V) -> V {
    unsafe { _mm256_mul_epu32(x, y) }
}
/// `x * w + ((x * nw) mod 2^32) * q` on the low halves, a multiple of `2^32` whose high half is `x * w / 2^32 mod q`,
/// below `2q` for `x < 4q`.
#[inline(always)]
unsafe fn mont(x: V, w: V, nw: V, q: V) -> V {
    unsafe { _mm256_add_epi64(mul(x, w), mul(mul(x, nw), q)) }
}
/// Both halves of `x` times the twiddle `w`, each below `2q` for halves below `4q`.
#[inline(always)]
unsafe fn times(x: V, w: V, q: V) -> V {
    unsafe {
        let nw = hi(w);
        merge(mont(x, w, nw, q), mont(hi(x), w, nw, q))
    }
}
/// `x mod q` for every i64, below `4q`: one Montgomery reduction of `lo * 2^32 + hi * 2^64`, `hi` signed, plus `q * 2^32`
/// to keep the sum positive.
#[inline(always)]
unsafe fn lift(x: i64) -> V {
    const fn r(q: u32) -> i64 {
        ((1u64 << 32) % q as u64) as i64
    }
    const fn r2(q: u32) -> i64 {
        ((1u128 << 64) % q as u128) as i64
    }
    unsafe {
        let q = prime();
        let r = _mm256_set_epi64x(r(Q[3]), r(Q[2]), r(Q[1]), r(Q[0]));
        let r2 = _mm256_set_epi64x(r2(Q[3]), r2(Q[2]), r2(Q[1]), r2(Q[0]));
        let xx = _mm256_set1_epi64x(x);
        let t = _mm256_add_epi64(mul(xx, r), _mm256_mul_epi32(hi(xx), r2));
        let m = mul(t, _mm256_sub_epi64(q, _mm256_set1_epi64x(2)));
        let v = _mm256_add_epi64(t, mul(m, q));
        _mm256_add_epi64(v, _mm256_slli_epi64::<32>(q))
    }
}

/// Reads the `n` coefficients of `src` into the `n / 2` registers of `dst`, through the conjugate-invariant fold with
/// `CI`.
///
/// # Safety
///
/// `src` holds `n` words and `dst` `n / 2` registers.
#[inline(always)]
unsafe fn first<const CI: bool>(dst: *mut V, src: *const i64, n: usize, imag: V) {
    unsafe {
        let q = prime();
        let p = dup(add(q, q));
        for j in 0..n / 2 {
            let i = 2 * j;
            let x = merge(lift(*src.add(i)), lift(*src.add(i + 1)));
            let z = if CI {
                let y = merge(lift(if i == 0 { 0 } else { *src.add(n - i) }), lift(*src.add(n - i - 1)));
                sub(add(fold(x, p), p), times(y, imag, q))
            } else {
                x
            };
            store(dst.add(j), z);
        }
    }
}

/// One layer of `blocks` butterfly blocks of `2 * half` registers, block `b` on twiddle `m + b`: Cooley-Tukey outputs
/// below `4q`, Gentleman-Sande outputs below `2q` with `INV`.
///
/// # Safety
///
/// `data` holds `2 * blocks * half` registers and `tw` the entries up to `m + blocks`.
#[inline(always)]
unsafe fn layer<const INV: bool>(data: *mut V, tw: *const W, m: usize, blocks: usize, half: usize) {
    unsafe {
        let q = prime();
        let p = dup(add(q, q));
        for block in 0..blocks {
            let a = data.add(block * 2 * half);
            let b = a.add(half);
            let w = load(tw.add(m + block).cast());
            for i in 0..half {
                let u = load(a.add(i));
                let v = load(b.add(i));
                if INV {
                    store(a.add(i), fold(add(u, v), p));
                    store(b.add(i), times(sub(add(u, p), v), w, q));
                } else {
                    let u = fold(u, p);
                    let t = times(v, w, q);
                    store(a.add(i), add(u, t));
                    store(b.add(i), sub(add(u, p), t));
                }
            }
        }
    }
}

/// Two layers in one pass over `groups` blocks of four quarters of `quarter` registers starting at twiddle `first`.
///
/// # Safety
///
/// `at` holds `4 * groups * quarter` registers and `tw` holds entries up to `2 * (first + groups)`.
#[inline(always)]
unsafe fn pair_layer_at<const INV: bool>(at: *mut V, tw: *const W, first: usize, groups: usize, quarter: usize) {
    unsafe {
        let q = prime();
        let p = dup(add(q, q));
        for j in 0..groups {
            let b = first + j;
            let block_at = at.add(4 * quarter * j);
            let u = load(tw.add(b).cast());
            let v = load(tw.add(2 * b).cast());
            let w = load(tw.add(2 * b + 1).cast());
            for i in 0..quarter {
                let x0 = block_at.add(i);
                let x1 = x0.add(quarter);
                let x2 = x1.add(quarter);
                let x3 = x2.add(quarter);
                let (a, b, c, d) = (load(x0), load(x1), load(x2), load(x3));
                if INV {
                    let s = fold(add(a, b), p);
                    let t = fold(add(c, d), p);
                    let f = times(sub(add(a, p), b), v, q);
                    let g = times(sub(add(c, p), d), w, q);
                    store(x0, fold(add(s, t), p));
                    store(x1, fold(add(f, g), p));
                    store(x2, times(sub(add(s, p), t), u, q));
                    store(x3, times(sub(add(f, p), g), u, q));
                } else {
                    let a = fold(a, p);
                    let c = times(c, u, q);
                    let b = fold(b, p);
                    let d = times(d, u, q);
                    let s = fold(add(a, c), p);
                    let t = fold(sub(add(a, p), c), p);
                    let f = times(add(b, d), v, q);
                    let g = times(sub(add(b, p), d), w, q);
                    store(x0, add(s, f));
                    store(x1, sub(add(s, p), f));
                    store(x2, add(t, g));
                    store(x3, sub(add(t, p), g));
                }
            }
        }
    }
}

/// Compile-time specialized quarter size for inner L1-resident radix-4 butterfly passes.
#[inline(always)]
unsafe fn radix4<const INV: bool, const QTR: usize>(at: *mut V, tw: *const W, first: usize, groups: usize) {
    unsafe { pair_layer_at::<INV>(at, tw, first, groups, QTR) }
}

/// Two layers in one pass over `m` blocks of four quarters of `quarter` registers, so the wide layers read and write
/// each register once per two layers.
///
/// # Safety
///
/// `data` holds `4 * m * quarter` registers and `tw` the entries up to `4 * m`.
#[inline(always)]
unsafe fn pair_layer<const INV: bool>(data: *mut V, tw: *const W, m: usize, quarter: usize) {
    unsafe { pair_layer_at::<INV>(data, tw, m, m, quarter) }
}

/// Paired inner subtree layers over `size` coefficients (`size / 2` registers) rooted at twiddle `root`.
#[inline(always)]
unsafe fn subtree_inner<const INV: bool>(at: *mut V, src: *const V, tw: *const W, root: usize, size: usize) {
    unsafe {
        if INV {
            edge::<true>(at, src, tw.add(root * size / 2), size / 2);
            let mut m = size / 4;
            while m >= 2 {
                let quarter = size / (4 * m);
                let first = root * (m / 2);
                let groups = m / 2;
                match quarter {
                    1 => radix4::<true, 1>(at, tw, first, groups),
                    4 => radix4::<true, 4>(at, tw, first, groups),
                    16 => radix4::<true, 16>(at, tw, first, groups),
                    64 => radix4::<true, 64>(at, tw, first, groups),
                    256 => radix4::<true, 256>(at, tw, first, groups),
                    _ => pair_layer_at::<true>(at, tw, first, groups, quarter),
                }
                m /= 4;
            }
            if m == 1 {
                layer::<true>(at, tw, root, 1, size / 4);
            }
        } else {
            let mut m = 1;
            while 4 * m <= size / 2 {
                let quarter = size / (8 * m);
                let first = root * m;
                match quarter {
                    256 => radix4::<false, 256>(at, tw, first, m),
                    64 => radix4::<false, 64>(at, tw, first, m),
                    16 => radix4::<false, 16>(at, tw, first, m),
                    4 => radix4::<false, 4>(at, tw, first, m),
                    1 => radix4::<false, 1>(at, tw, first, m),
                    _ => pair_layer_at::<false>(at, tw, first, m, quarter),
                }
                m *= 4;
            }
            if m < size / 2 {
                layer::<false>(at, tw, root * m, m, size / (4 * m));
            }
            edge::<false>(at, at, tw.add(root * size / 2), size / 2);
        }
    }
}

/// The butterfly between the two coefficients of each register, against the packed layout of four primes per
/// coefficient: forward, the last layer, reduced to canonical residues and written in that layout; with `INV`, the
/// first inverse layer, read from it. Twiddle `i` serves register `i`.
///
/// # Safety
///
/// `src` and `dst` hold `len` registers and `tw` `len` entries; inverse inputs are canonical.
#[inline(always)]
unsafe fn edge<const INV: bool>(dst: *mut V, src: *const V, tw: *const W, len: usize) {
    unsafe {
        let q = prime();
        let p = add(q, q);
        for i in 0..len {
            let w = load(tw.add(i).cast());
            let mut x = load(src.add(i));
            if INV {
                x = _mm256_permutevar8x32_epi32(x, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                let y = hi(x);
                let a = add(x, y);
                let b = mont(sub(add(x, p), y), w, hi(w), q);
                store(dst.add(i), _mm256_blend_epi32::<0xaa>(a, b));
            } else {
                let a = fold(x, p);
                let b = hi(mont(hi(x), w, hi(w), q));
                let u = fold(fold(add(a, b), p), q);
                let v = fold(fold(sub(add(a, p), b), p), q);
                let pair = _mm256_blend_epi32::<0xaa>(u, _mm256_slli_epi64::<32>(v));
                store(
                    dst.add(i),
                    _mm256_permutevar8x32_epi32(pair, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7)),
                );
            }
        }
    }
}

/// The transform of the `n / 2` registers at `data`: forward in place, or inverse from the packed limb at `src`.
/// The wide layers run over all of `data`, the others subtree by subtree of [`BLOCK`] coefficients, or of `n` below.
///
/// # Safety
///
/// `data` and `src` hold `n / 2` registers and `tw` `n` entries, `n` a power of two from [`MIN_DEGREE`].
unsafe fn ntt<const INV: bool>(data: *mut V, src: *const V, n: usize, tw: *const W) {
    let block_n = BLOCK.min(n);
    let blocks = n / block_n;
    unsafe {
        if !INV {
            let mut m = 1;
            while 4 * m <= blocks {
                pair_layer::<false>(data, tw, m, n / (8 * m));
                m *= 4;
            }
            if m < blocks {
                layer::<false>(data, tw, m, m, n / (4 * m));
            }
        }
        for block in 0..blocks {
            let offset = block * block_n / 2;
            let at = data.add(offset);
            subtree_inner::<INV>(at, src.add(offset), tw, blocks + block, block_n);
        }
        if INV {
            let mut m = blocks / 2;
            while m >= 2 {
                pair_layer::<true>(data, tw, m / 2, n / (4 * m));
                m /= 4;
            }
            if m == 1 {
                layer::<true>(data, tw, 1, 1, n / 4);
            }
        }
    }
}

/// The forward transform of the `n` coefficients of `src` into the packed limb `dst`, as the split transform writes it.
pub(super) fn forward(t: &PackedTable, n: usize, src: &[i64], dst: &mut [u32]) {
    t.check(n);
    assert!(
        src.len() == n && dst.len() >= 4 * n,
        "packed transform: a limb of the degree required"
    );
    let dst = dst.as_mut_ptr().cast();
    // SAFETY: `src` holds n words and `dst` 4n, the n / 2 registers of the transform; `t` has the n entries of degree n.
    unsafe {
        if t.ci {
            first::<true>(dst, src.as_ptr(), n, load(t.imag.0.as_ptr().cast()));
        } else {
            first::<false>(dst, src.as_ptr(), n, _mm256_setzero_si256());
        }
        ntt::<false>(dst, dst, n, t.fwd.as_ptr());
    }
}

/// The inverse transform of the packed limb `src` of canonical residues into the `2 * n` words of `tmp`, each residue
/// below `2q`, for [`reconstruct`].
pub(super) fn inverse(t: &PackedTable, n: usize, src: &[u32], tmp: &mut [u64]) {
    t.check(n);
    assert!(
        src.len() == 4 * n && tmp.len() >= 2 * n,
        "packed transform: a limb of the degree and 2n words required"
    );
    // SAFETY: `src` holds 4n words and `tmp` at least 2n, the n / 2 registers of the transform; `t` has n entries.
    unsafe { ntt::<true>(tmp.as_mut_ptr().cast(), src.as_ptr().cast(), n, t.inv.as_ptr()) }
}

/// In-place inverse transform of the packed limb `data` into `n / 2` registers of residues below `2q`.
pub(crate) fn inverse_in_place(t: &PackedTable, n: usize, data: &mut [u32]) {
    t.check(n);
    assert!(data.len() == 4 * n, "packed transform: a limb of the degree required");
    let ptr = data.as_mut_ptr().cast::<V>();
    // SAFETY: `edge::<true>` processes registers sequentially so aliasing `data` and `src` is valid.
    unsafe { ntt::<true>(ptr, ptr, n, t.inv.as_ptr()) }
}

/// Odd multiplicative inverse of `p` modulo `2 * n` (for power-of-two `n`).
#[inline]
fn odd_inv_mod_2n(p: i64, n: usize) -> usize {
    let mask = 2 * n - 1;
    let p_mod = (p.rem_euclid(2 * n as i64)) as u64;
    debug_assert_eq!(p_mod & 1, 1);
    let mut inv = p_mod;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(p_mod.wrapping_mul(inv)));
    }
    (inv as usize) & mask
}

/// Forward lift of `src` with negacyclic automorphism `X -> X^p` folded in (standard ring).
///
/// # Safety
///
/// `src` holds `n` words and `dst` `n / 2` registers; `p` is odd.
#[inline(always)]
unsafe fn first_automorphism_standard(dst: *mut V, src: *const i64, n: usize, p: i64) {
    let inv = odd_inv_mod_2n(p, n);
    let mask_2n = 2 * n - 1;
    let mask_n = n - 1;
    unsafe {
        let at = |i: usize| {
            let e = i.wrapping_mul(inv) & mask_2n;
            let d = *src.add(e & mask_n);
            if e >= n { d.wrapping_neg() } else { d }
        };
        for j in 0..n / 2 {
            store(dst.add(j), merge(lift(at(2 * j)), lift(at(2 * j + 1))));
        }
    }
}

/// Standard-ring forward transform of `src` with automorphism `X -> X^p` (`p` odd) folded into the lift.
pub(crate) fn forward_automorphism(t: &PackedTable, n: usize, src: &[i64], dst: &mut [u32], p: i64) {
    t.check(n);
    assert!(!t.ci, "forward_automorphism: standard ring required");
    assert!(src.len() == n && dst.len() >= 4 * n && (p & 1) != 0);
    let d = dst.as_mut_ptr().cast::<V>();
    unsafe {
        if p.rem_euclid(2 * n as i64) == 1 {
            first::<false>(d, src.as_ptr(), n, _mm256_setzero_si256());
        } else {
            first_automorphism_standard(d, src.as_ptr(), n, p);
        }
        ntt::<false>(d, d, n, t.fwd.as_ptr());
    }
}

/// Standard-ring partial forward transform stopping after `log2(m)` layers (`2 <= m < n`, power of two),
/// with optional automorphism `X -> X^p` folded into the lift. Output is canonical `[freq, prime]` order.
pub(crate) fn forward_partial(t: &PackedTable, n: usize, m: usize, src: &[i64], dst: &mut [u32], p: i64) {
    t.check(n);
    assert!(!t.ci, "forward_partial: standard ring required");
    assert!(src.len() == n && dst.len() >= 4 * n && (p & 1) != 0);
    assert!(m.is_power_of_two() && (2..n).contains(&m));
    let d = dst.as_mut_ptr().cast::<V>();
    let tw = t.fwd.as_ptr();
    unsafe {
        if p.rem_euclid(2 * n as i64) == 1 {
            first::<false>(d, src.as_ptr(), n, _mm256_setzero_si256());
        } else {
            first_automorphism_standard(d, src.as_ptr(), n, p);
        }
        let mut i = 1;
        while i * 4 <= m {
            pair_layer::<false>(d, tw, i, n / (8 * i));
            i *= 4;
        }
        if i < m {
            layer::<false>(d, tw, i, i, n / (4 * i));
        }
        let q = dup(prime());
        let p2 = add(q, q);
        let perm = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        for j in 0..n / 2 {
            let x = fold(fold(load(d.add(j)), p2), q);
            store(d.add(j), _mm256_permutevar8x32_epi32(x, perm));
        }
    }
}

/// Completes a partial forward transform of `m` blocks (`2 <= m < n`) in-place into a full packed NTT limb.
pub(crate) fn extend_partial(t: &PackedTable, n: usize, m: usize, data: &mut [u32]) {
    t.check(n);
    assert!(!t.ci, "extend_partial: standard ring required");
    assert!(data.len() == 4 * n && m.is_power_of_two() && (2..n).contains(&m));
    let d = data.as_mut_ptr().cast::<V>();
    let tw = t.fwd.as_ptr();
    let sub_n = n / m;
    unsafe {
        let unperm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for j in 0..n / 2 {
            let x = load(d.add(j));
            store(d.add(j), _mm256_permutevar8x32_epi32(x, unperm));
        }
        for b in 0..m {
            let at = d.add(b * sub_n / 2);
            if sub_n == 2 {
                edge::<false>(at, at, tw.add(m + b), 1);
            } else {
                subtree_inner::<false>(at, at, tw, m + b, sub_n);
            }
        }
    }
}

/// Undoes the top `log2(m)` inverse layers in-place (`2 <= m < n`, power of two) from canonical `[freq, prime]` order
/// into the `n / 2` register layout expected by [`reconstruct`] / tiled normalization.
pub(crate) fn inverse_partial(t: &PackedTable, n: usize, m: usize, data: &mut [u32]) {
    t.check(n);
    assert!(!t.ci, "inverse_partial: standard ring required");
    assert!(data.len() == 4 * n && m.is_power_of_two() && (2..n).contains(&m));
    let d = data.as_mut_ptr().cast::<V>();
    let tw = t.inv.as_ptr();
    unsafe {
        let unperm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for j in 0..n / 2 {
            let x = load(d.add(j));
            store(d.add(j), _mm256_permutevar8x32_epi32(x, unperm));
        }
        let mut i = m;
        while i >= 4 {
            i /= 4;
            pair_layer::<true>(d, tw, i, n / (8 * i));
        }
        if i == 2 {
            layer::<true>(d, tw, 1, 1, n / 4);
        }
    }
}

// ---------------------------------------------------------------------------
// Split head / leaf / tail transforms for cache-blocked CI product+relinearize
// ---------------------------------------------------------------------------

/// Precomputed constants `[c0, c1, c2, c3]` such that
/// `mont_red(x_lo * c0 + x_hi * c1 + y_lo * c2 + y_hi * c3) = A * (x - i * y) mod q`,
/// where `A = 2^16` (tensor) or `2^32` (gadget) and `SECOND` folds the primitive 8th root twiddle.
const fn ci_lift_factors<const GADGET: bool, const SECOND: bool>() -> [[u64; 4]; 4] {
    let mut res = [[0u64; 4]; 4];
    let mut r = 0;
    while r < 4 {
        let q = Q[r] as u64;
        let mut i = ROOT[r] as u64;
        let mut j = 0;
        while j < LOG_ROOT_ORDER - 2 {
            i = (i * i) % q;
            j += 1;
        }
        let u = if GADGET { 1u64 << 32 } else { 1u64 << 16 };
        let mut a = u % q;
        if SECOND {
            let mut k = 0;
            let mut w = ROOT[r] as u64;
            while k < LOG_ROOT_ORDER - 3 {
                w = (w * w) % q;
                k += 1;
            }
            a = (a * w) % q;
        }
        res[0][r] = (a << 32) % q;
        res[1][r] = (res[0][r] << 32) % q;
        res[2][r] = res[0][r] * (q - i) % q;
        res[3][r] = (res[2][r] << 32) % q;
        // For |x|, |y| <= 2^57 (|high| <= 2^25), ensure t in (-q*2^32, 2*q*2^32):
        // (c0 + c2) * 2^32 + (c1 + c3) * 2^25 < 2 * q * 2^32.
        assert!(((res[0][r] + res[2][r]) << 7) + res[1][r] + res[3][r] < (q << 8));
        r += 1;
    }
    res
}

/// Maximum `base2k` whose centered digits `|x| <= 2^(base2k - 1)` stay within `ci_lift_factors`'s proven range.
pub(crate) const CI_SPLIT_MAX_BASE2K: usize = 58;

#[inline(always)]
unsafe fn ci_lift_fold<const GADGET: bool, const SECOND: bool>(x: i64, y: i64) -> V {
    unsafe {
        let c: [V; 4] = core::mem::transmute(const { ci_lift_factors::<GADGET, SECOND>() });
        let (x, y) = (_mm256_set1_epi64x(x), _mm256_set1_epi64x(y));
        let p = _mm256_add_epi64(mul(x, c[0]), _mm256_mul_epi32(hi(x), c[1]));
        let r = _mm256_add_epi64(mul(y, c[2]), _mm256_mul_epi32(hi(y), c[3]));
        let t = _mm256_add_epi64(p, r);
        let q = prime();
        let m = mul(t, sub(q, repeat(2)));
        _mm256_add_epi64(_mm256_add_epi64(t, mul(m, q)), _mm256_slli_epi64::<32>(q))
    }
}

/// First CI forward layer with Montgomery scaling (`2^16` for tensor, `2^32` for gadget) and primitive 8th root
/// twiddle absorbed into the lift.
#[inline(always)]
unsafe fn ci_first_layer<const GADGET: bool>(src: *const i64, d: *mut V, n: usize) {
    unsafe {
        let half = n / 2;
        let qtr = n / 4;
        let at = |j: usize| ci_lift_fold::<GADGET, false>(*src.add(j), if j == 0 { 0 } else { *src.add(n - j) });
        let second = |j: usize| ci_lift_fold::<GADGET, true>(*src.add(half + j), *src.add(half - j));
        let p = dup(add(prime(), prime()));
        for i in 0..qtr {
            let v = fold(merge(at(2 * i), at(2 * i + 1)), p);
            let u = fold(merge(second(2 * i), second(2 * i + 1)), p);
            store(d.add(i), add(v, u));
            store(d.add(i + qtr), sub(add(v, p), u));
        }
    }
}

/// Upper forward layers of a split CI transform down to leaves of `LEAF` coefficients (`LEAF` in `{128, 512}`).
pub(crate) fn ci_head<const GADGET: bool, const LEAF: usize>(t: &PackedTable, n: usize, src: &[i64], dst: &mut [u32]) {
    t.check(n);
    assert!(t.ci && matches!(LEAF, 128 | 512) && n >= 2 * LEAF && src.len() == n && dst.len() == 4 * n);
    let d = dst.as_mut_ptr().cast::<V>();
    let tw = t.fwd.as_ptr();
    let blocks = n / LEAF;
    unsafe {
        ci_first_layer::<GADGET>(src.as_ptr(), d, n);
        let mut m = 2;
        while 4 * m <= blocks {
            pair_layer::<false>(d, tw, m, n / (8 * m));
            m *= 4;
        }
        if m < blocks {
            layer::<false>(d, tw, m, m, n / (4 * m));
        }
    }
}

/// Lower leaf transform (forward or inverse) of block `b` (`0 <= b < n / LEAF`) of `LEAF` coefficients (`128` or `512`).
pub(crate) fn ci_leaf<const INV: bool, const LEAF: usize>(t: &PackedTable, n: usize, dst: &mut [u32], b: usize) {
    t.check(n);
    assert!(t.ci && matches!(LEAF, 128 | 512) && n >= 2 * LEAF && b < n / LEAF && dst.len() == 4 * LEAF);
    let d = dst.as_mut_ptr().cast::<V>();
    let tw = if INV { t.inv.as_ptr() } else { t.fwd.as_ptr() };
    let base = n / LEAF + b;
    unsafe { subtree_inner::<INV>(d, d, tw, base, LEAF) }
}

/// Upper inverse layers of a split CI transform from leaves of `LEAF` coefficients back up to layer `m = 2`,
/// stopping before the final layer `m = 1` (which [`ci_carry_fused`] folds into CRT reconstruction).
pub(crate) fn ci_tail<const LEAF: usize>(t: &PackedTable, n: usize, dst: &mut [u32]) {
    t.check(n);
    assert!(t.ci && matches!(LEAF, 128 | 512) && n >= 2 * LEAF && dst.len() == 4 * n);
    let d = dst.as_mut_ptr().cast::<V>();
    let tw = t.inv.as_ptr();
    let mut cur = n / LEAF;
    unsafe {
        if cur.ilog2().is_multiple_of(2) {
            cur /= 2;
            layer::<true>(d, tw, cur, cur, n / (4 * cur));
        }
        while cur >= 8 {
            cur /= 4;
            pair_layer::<true>(d, tw, cur, n / (8 * cur));
        }
    }
}

#[inline(always)]
unsafe fn repeat(x: u128) -> V {
    unsafe { _mm256_set1_epi64x(x as i64) }
}
/// Arithmetic shift right by 60 of each lane.
#[inline(always)]
unsafe fn sar60(x: V) -> V {
    unsafe { _mm256_sub_epi64(_mm256_srli_epi64::<60>(_mm256_add_epi64(x, repeat(1 << 63))), repeat(8)) }
}
/// `x * p` for `x` below 2^32 and `p` below 2^64.
#[inline(always)]
unsafe fn small_multiple(x: V, p: u128) -> V {
    unsafe { _mm256_add_epi64(mul(x, repeat(p)), _mm256_slli_epi64::<32>(mul(x, repeat(p >> 32)))) }
}

/// The centred values of four coefficients from their CRT-weighted canonical residues, split into `(lo, hi)`
/// with `0 <= lo < 2^60`, `|hi| <= 2^59`, and exact value `lo + hi * 2^60` in `[-P/2, P/2]`.
#[inline(always)]
unsafe fn split_crt(v: [V; 4]) -> (V, V) {
    unsafe {
        let l01 = _mm256_unpacklo_epi64(v[0], v[1]);
        let h01 = _mm256_unpackhi_epi64(v[0], v[1]);
        let l23 = _mm256_unpacklo_epi64(v[2], v[3]);
        let h23 = _mm256_unpackhi_epi64(v[2], v[3]);
        let x = [
            _mm256_permute2x128_si256::<0x20>(l01, l23),
            _mm256_permute2x128_si256::<0x20>(h01, h23),
            _mm256_permute2x128_si256::<0x31>(l01, l23),
            _mm256_permute2x128_si256::<0x31>(h01, h23),
        ];
        const B: u128 = 1 << 30;
        const H: u128 = B * B;
        let mut acc = [_mm256_setzero_si256(); 3];
        for (i, &xi) in x.iter().enumerate() {
            for (j, a) in acc.iter_mut().enumerate() {
                *a = _mm256_add_epi64(*a, mul(xi, repeat(((P / Q[i] as u128) >> (30 * j)) % B)));
            }
        }
        let l = _mm256_add_epi64(acc[0], _mm256_slli_epi64::<30>(_mm256_and_si256(acc[1], repeat(B - 1))));
        let h = _mm256_add_epi64(acc[2], _mm256_srli_epi64::<30>(acc[1]));
        let k = _mm256_srli_epi64::<60>(_mm256_add_epi64(h, repeat((P / 2) / H)));
        let l = _mm256_sub_epi64(l, small_multiple(k, P % H));
        let h = _mm256_sub_epi64(h, small_multiple(k, P / H));
        const C: u128 = P / 2 + 1;
        let carry = sar60(_mm256_sub_epi64(l, repeat(C % H)));
        let mask = _mm256_cmpgt_epi64(_mm256_add_epi64(h, carry), repeat(C / H - 1));
        let l = _mm256_sub_epi64(l, _mm256_and_si256(mask, repeat(P % H)));
        let h = _mm256_sub_epi64(h, _mm256_and_si256(mask, repeat(P / H)));
        let h = _mm256_add_epi64(h, sar60(l));
        (_mm256_and_si256(l, repeat(H - 1)), h)
    }
}

/// The centred values of four coefficients from their CRT-weighted canonical residues, written as four i128 at `dst`.
///
/// # Safety
///
/// `dst` holds four i128.
#[inline(always)]
unsafe fn reconstruct4(dst: *mut i128, v: [V; 4]) {
    unsafe {
        let (l, h) = split_crt(v);
        let lo = _mm256_or_si256(l, _mm256_slli_epi64::<60>(h));
        let hi = _mm256_sub_epi64(_mm256_srli_epi64::<4>(_mm256_add_epi64(h, repeat(1 << 63))), repeat(1 << 59));
        let a = _mm256_unpacklo_epi64(lo, hi);
        let b = _mm256_unpackhi_epi64(lo, hi);
        store(dst.cast(), _mm256_permute2x128_si256::<0x20>(a, b));
        store(dst.add(2).cast(), _mm256_permute2x128_si256::<0x31>(a, b));
    }
}

#[inline(always)]
unsafe fn add64(a: V, b: V) -> V {
    unsafe { _mm256_add_epi64(a, b) }
}

/// Four standard-ring coefficients from `base[0..2]` scaled by `n^-1 * CRT` and CRT-lifted into `(lo, hi)`.
#[inline(always)]
unsafe fn std_four(base: *const V, w: V) -> (V, V) {
    unsafe {
        let q = prime();
        let a = fold(times(load(base), w, q), dup(q));
        let b = fold(times(load(base.add(1)), w, q), dup(q));
        split_crt([a, hi(a), b, hi(b)])
    }
}

/// Four conjugate-invariant coefficients from `base` at register index `j` (`coeff = 2*j..2*j+4`),
/// scaled by `(2n)^-1 * CRT` (or `n^-1 * CRT` at coeff 0) and CRT-lifted into `(lo, hi)`.
#[inline(always)]
unsafe fn ci_four(base: *const V, j: usize, n: usize, w: V, w0: V, imag: V) -> (V, V) {
    unsafe {
        let q = prime();
        let half = n / 2;
        let unpack = |k: usize| {
            let x = load(base.add(k));
            let a = load(base.add((half - k) & (half - 1)));
            let b = load(base.add(half - k - 1));
            let y = _mm256_blend_epi32::<0xaa>(a, b);
            let z = add(x, times(y, imag, q));
            let r = if k == 0 {
                merge(mont(x, w0, hi(w0), q), mont(hi(z), w, hi(w), q))
            } else {
                times(z, w, q)
            };
            fold(r, dup(q))
        };
        let a = unpack(j);
        let b = unpack(j + 1);
        split_crt([a, hi(a), b, hi(b)])
    }
}

/// Fused L1-tiled CRT reconstruction, optional `addend`, left-shift, carry propagation, and ties-to-even rounding
/// over `4 * TILE` consecutive coefficients starting at `first`.
///
/// Supports `32 <= base2k <= 58`, `res_k > 0`, arbitrary `res_offset` (split into `limb_offset` and `0 <= lsh < b`),
/// and both `Standard` and `ConjugateInvariant` rings.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn normalize_tile<const CI: bool, const HAS_SHIFT: bool, const HAS_ADDEND: bool, const TILE: usize>(
    src: *const u32,
    src_stride: usize,
    a_size: usize,
    dst: *mut i64,
    dst_stride: usize,
    res_size: usize,
    addend: Option<(*const i64, usize, usize)>,
    n: usize,
    b: usize,
    active: usize,
    pad: usize,
    limb_offset: i64,
    lsh: usize,
    low: i64,
    boundary: i64,
    first: usize,
    t: &PackedTable,
) {
    unsafe {
        let (finish, constant) = &t.scales[n.ilog2() as usize];
        let w = load(finish.0.as_ptr().cast());
        let w0 = load(constant.0.as_ptr().cast());
        let imag = load(t.imag.0.as_ptr().cast());

        let b_mask = repeat((1u128 << b) - 1);
        let bias = repeat(1u128 << (b - 1));
        let keep = repeat((1u128 << b) - (1u128 << pad));
        let b_vec = repeat(b as u128);
        let s_vec = repeat((60 - b) as u128);
        let t_vec = repeat((2 * b - 60) as u128);
        let sign63 = repeat(1u128 << 63);
        let sar_b_off = repeat(1u128 << (63 - b));
        let sar_t_off = repeat(1u128 << (63 - (2 * b - 60)));
        let lsh_vec = repeat(lsh as u128);
        let rsh_vec = repeat((b - lsh) as u128);
        let pad_vec = repeat(pad as u128);
        let pad_half_m1 = repeat(if pad > 0 { (1u128 << (pad - 1)) - 1 } else { 0 });
        let b_half_m1 = repeat((1u128 << (b - 1)) - 1);
        let zero = _mm256_setzero_si256();
        let one = repeat(1);
        let mask60 = repeat((1u128 << 60) - 1);

        let mut lo = [zero; TILE];
        let mut top = [zero; TILE];
        let mut small = [zero; TILE];
        let mut lower = [zero; TILE];
        let mut sticky = [zero; TILE];
        let mut cc = [zero; TILE];

        let mut s = low;
        while s >= limb_offset {
            let has_src = (0..a_size as i64).contains(&s);
            let src_base = if has_src {
                src.add(s as usize * src_stride).cast::<V>()
            } else {
                core::ptr::null()
            };
            let add_base = if HAS_ADDEND && has_src {
                addend.and_then(|(p, st, sz)| ((s as usize) < sz).then(|| p.add(s as usize * st)))
            } else {
                None
            };
            let has_next_src = TILE > 2 && (0..a_size as i64).contains(&(s - 1));
            for j in 0..TILE {
                let idx = first + 4 * j;
                if has_next_src {
                    _mm_prefetch::<_MM_HINT_T0>(src.add((s - 1) as usize * src_stride + 4 * idx).cast());
                    if CI {
                        _mm_prefetch::<_MM_HINT_T0>(src.add((s - 1) as usize * src_stride + 4 * (n - idx - 4)).cast());
                    }
                }
                let (mut x, mut y) = if has_src {
                    if CI {
                        ci_four(src_base, idx / 2, n, w, w0, imag)
                    } else {
                        std_four(src_base.add(idx / 2), w)
                    }
                } else {
                    (zero, zero)
                };
                if HAS_ADDEND && let Some(ap) = add_base {
                    let av = load(ap.add(idx).cast());
                    x = add64(x, _mm256_and_si256(av, mask60));
                    y = add64(y, sar60(av));
                }
                // Carry in the unshifted base-2^b radix.
                let z = add64(x, lo[j]);
                let u = _mm256_and_si256(z, b_mask);
                let z_sar = _mm256_sub_epi64(_mm256_srlv_epi64(add64(z, sign63), b_vec), sar_b_off);
                let y_low = _mm256_and_si256(_mm256_sllv_epi64(y, s_vec), b_mask);
                lo[j] = add64(y_low, add64(z_sar, top[j]));
                top[j] = _mm256_sub_epi64(_mm256_srlv_epi64(add64(y, sign63), t_vec), sar_t_off);

                let mut v = if HAS_SHIFT {
                    let shifted = _mm256_or_si256(_mm256_and_si256(_mm256_sllv_epi64(u, lsh_vec), b_mask), small[j]);
                    small[j] = _mm256_srlv_epi64(u, rsh_vec);
                    shifted
                } else {
                    u
                };

                if s > boundary {
                    if s == boundary + 1 {
                        lower[j] = v;
                    } else {
                        sticky[j] = _mm256_or_si256(sticky[j], v);
                    }
                } else if s == boundary {
                    if pad > 0 {
                        let st = _mm256_or_si256(sticky[j], lower[j]);
                        let odd = _mm256_srlv_epi64(v, pad_vec);
                        let inc = _mm256_and_si256(one, _mm256_or_si256(odd, _mm256_cmpgt_epi64(st, zero)));
                        v = add64(v, add64(inc, pad_half_m1));
                    } else {
                        let inc = _mm256_and_si256(one, _mm256_or_si256(v, _mm256_cmpgt_epi64(sticky[j], zero)));
                        v = add64(v, _mm256_srlv_epi64(add64(add64(inc, lower[j]), b_half_m1), b_vec));
                    }
                    let c = add64(v, bias);
                    cc[j] = _mm256_srlv_epi64(c, b_vec);
                    let d = (s - limb_offset) as usize;
                    if d < res_size {
                        store(
                            dst.add(d * dst_stride + idx).cast(),
                            _mm256_sub_epi64(_mm256_and_si256(c, keep), bias),
                        );
                    }
                } else {
                    let c = add64(add64(v, cc[j]), bias);
                    cc[j] = _mm256_srlv_epi64(c, b_vec);
                    let d = (s - limb_offset) as usize;
                    if d < res_size {
                        store(
                            dst.add(d * dst_stride + idx).cast(),
                            _mm256_sub_epi64(_mm256_and_si256(c, b_mask), bias),
                        );
                    }
                }
            }
            s -= 1;
        }
        for d in active..res_size {
            for j in 0..TILE {
                store(dst.add(d * dst_stride + first + 4 * j).cast(), zero);
            }
        }
    }
}

/// Fused L1-tiled CRT + addend + shift + carry + rounding normalization from inverse-transformed packed limbs
/// directly into `dst`.
///
/// `src` holds `a_size` inverse-transformed limbs (output of [`inverse_in_place`] or [`inverse_partial`]) at stride
/// `src_stride` `u32` words; `dst` holds `res_size` limbs at stride `dst_stride` `i64` words.
///
/// # Safety
///
/// All raw pointers and strides must cover `[0..n)` across their respective limb counts; `dst` must not alias
/// `src` or `addend`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn carry_normalize_tiled<E: poulpy_hal::execution::TaskExecutor>(
    t: &PackedTable,
    n: usize,
    b: usize,
    res_k: usize,
    res_offset: i64,
    src: *const u32,
    src_stride: usize,
    a_size: usize,
    dst: *mut i64,
    dst_stride: usize,
    res_size: usize,
    addend: Option<(*const i64, usize, usize)>,
) {
    t.check(n);
    debug_assert!((32..=58).contains(&b) && res_k > 0 && a_size > 0 && res_size > 0);
    let active = res_k.div_ceil(b);
    let pad = active * b - res_k;
    let limb_offset = res_offset.div_euclid(b as i64);
    let lsh = res_offset.rem_euclid(b as i64) as usize;
    let boundary = (active as i64 - 1) + limb_offset;
    let low = boundary.max(a_size as i64 - 1);

    let src_addr = src as usize;
    let dst_addr = dst as usize;
    let add_addr = addend.map(|(p, st, sz)| (p as usize, st, sz));
    let ci = t.ci;
    let has_shift = lsh != 0;
    let has_addend = add_addr.is_some();

    let run_range = |start: usize, count: usize| {
        let src_p = src_addr as *const u32;
        let dst_p = dst_addr as *mut i64;
        let add_p = add_addr.map(|(p, st, sz)| (p as *const i64, st, sz));
        if count >= 128 {
            for first in (start..start + count).step_by(128) {
                unsafe {
                    match (ci, has_shift, has_addend) {
                        (false, false, false) => normalize_tile::<false, false, false, 32>(
                            src_p,
                            src_stride,
                            a_size,
                            dst_p,
                            dst_stride,
                            res_size,
                            add_p,
                            n,
                            b,
                            active,
                            pad,
                            limb_offset,
                            lsh,
                            low,
                            boundary,
                            first,
                            t,
                        ),
                        (false, false, true) => normalize_tile::<false, false, true, 32>(
                            src_p,
                            src_stride,
                            a_size,
                            dst_p,
                            dst_stride,
                            res_size,
                            add_p,
                            n,
                            b,
                            active,
                            pad,
                            limb_offset,
                            lsh,
                            low,
                            boundary,
                            first,
                            t,
                        ),
                        (false, true, false) => normalize_tile::<false, true, false, 32>(
                            src_p,
                            src_stride,
                            a_size,
                            dst_p,
                            dst_stride,
                            res_size,
                            add_p,
                            n,
                            b,
                            active,
                            pad,
                            limb_offset,
                            lsh,
                            low,
                            boundary,
                            first,
                            t,
                        ),
                        (false, true, true) => normalize_tile::<false, true, true, 32>(
                            src_p,
                            src_stride,
                            a_size,
                            dst_p,
                            dst_stride,
                            res_size,
                            add_p,
                            n,
                            b,
                            active,
                            pad,
                            limb_offset,
                            lsh,
                            low,
                            boundary,
                            first,
                            t,
                        ),
                        (true, false, false) => normalize_tile::<true, false, false, 32>(
                            src_p,
                            src_stride,
                            a_size,
                            dst_p,
                            dst_stride,
                            res_size,
                            add_p,
                            n,
                            b,
                            active,
                            pad,
                            limb_offset,
                            lsh,
                            low,
                            boundary,
                            first,
                            t,
                        ),
                        (true, false, true) => normalize_tile::<true, false, true, 32>(
                            src_p,
                            src_stride,
                            a_size,
                            dst_p,
                            dst_stride,
                            res_size,
                            add_p,
                            n,
                            b,
                            active,
                            pad,
                            limb_offset,
                            lsh,
                            low,
                            boundary,
                            first,
                            t,
                        ),
                        (true, true, false) => normalize_tile::<true, true, false, 32>(
                            src_p,
                            src_stride,
                            a_size,
                            dst_p,
                            dst_stride,
                            res_size,
                            add_p,
                            n,
                            b,
                            active,
                            pad,
                            limb_offset,
                            lsh,
                            low,
                            boundary,
                            first,
                            t,
                        ),
                        (true, true, true) => normalize_tile::<true, true, true, 32>(
                            src_p,
                            src_stride,
                            a_size,
                            dst_p,
                            dst_stride,
                            res_size,
                            add_p,
                            n,
                            b,
                            active,
                            pad,
                            limb_offset,
                            lsh,
                            low,
                            boundary,
                            first,
                            t,
                        ),
                    }
                }
            }
        } else {
            for first in (start..start + count).step_by(8) {
                unsafe {
                    if ci {
                        normalize_tile::<true, true, true, 2>(
                            src_p,
                            src_stride,
                            a_size,
                            dst_p,
                            dst_stride,
                            res_size,
                            add_p,
                            n,
                            b,
                            active,
                            pad,
                            limb_offset,
                            lsh,
                            low,
                            boundary,
                            first,
                            t,
                        )
                    } else {
                        normalize_tile::<false, true, true, 2>(
                            src_p,
                            src_stride,
                            a_size,
                            dst_p,
                            dst_stride,
                            res_size,
                            add_p,
                            n,
                            b,
                            active,
                            pad,
                            limb_offset,
                            lsh,
                            low,
                            boundary,
                            first,
                            t,
                        )
                    }
                }
            }
        }
    };

    if n >= 1024 {
        E::for_each(n / 1024, |blk| run_range(blk * 1024, 1024));
    } else {
        run_range(0, n);
    }
}

// ---------------------------------------------------------------------------
// Fused last-butterfly CI unfold + carry for `ci_tail` outputs
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn ci_unfold_pair(x: V, y: V, a: V, b: V) -> V {
    unsafe {
        let q = prime();
        let red = |x: V, y: V| {
            let t = add64(mul(x, a), mul(y, b));
            add64(t, mul(mul(t, sub(q, repeat(2))), q))
        };
        fold(merge(red(x, y), red(hi(x), hi(y))), dup(q))
    }
}

/// Evaluates the fused final inverse layer `m = 1` + CI unfold + CRT lift for four coefficients at `2 * j`
/// and their upper-half partners at `n / 2 + 2 * j`.
#[inline(always)]
unsafe fn ci_paired_crt(base: *const V, j: usize, n: usize, tw: V, u: &[V; 4]) -> [(V, V); 2] {
    unsafe {
        let q = prime();
        let p = dup(add(q, q));
        let qtr = n / 4;
        let uv = |x: V, y: V| (fold(add(x, y), p), fold(sub(add(x, p), y), p));
        let unpack = |k: usize| {
            let (mut xl, xh) = uv(load(base.add(k)), load(base.add(k + qtr)));
            let mirror = |b: *const V| {
                let a = load(b.add((qtr - k) & (qtr - 1)));
                let c = load(b.add(qtr - 1 - k));
                _mm256_blend_epi32::<0xaa>(a, c)
            };
            let (mut yl, mut yh) = uv(mirror(base), mirror(base.add(qtr)));
            if k == 0 {
                xl = _mm256_blend_epi32::<0xaa>(add(xl, xl), xl);
                yl = _mm256_blend_epi32::<0xaa>(times(xh, tw, q), yl);
                yh = _mm256_blend_epi32::<0xaa>(_mm256_setzero_si256(), yh);
            }
            (ci_unfold_pair(xl, yh, u[0], u[1]), ci_unfold_pair(xh, yl, u[2], u[3]))
        };
        let (a, b) = unpack(j);
        let (c, d) = unpack(j + 1);
        [split_crt([a, hi(a), c, hi(c)]), split_crt([b, hi(b), d, hi(d)])]
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn ci_fused_tile<const T: usize, const EXACT: bool>(
    src: *const u32,
    stride: usize,
    dst: *mut i64,
    dstride: usize,
    n: usize,
    b: usize,
    total: usize,
    live: usize,
    shift: usize,
    pad: usize,
    first: usize,
    t: &PackedTable,
) {
    unsafe {
        let b_mask = repeat((1u128 << b) - 1);
        let bias = repeat(1u128 << (b - 1));
        let keep = repeat((1u128 << b) - (1u128 << pad));
        let b_vec = repeat(b as u128);
        let s_vec = repeat((60 - b) as u128);
        let t_vec = repeat((2 * b - 60) as u128);
        let sign63 = repeat(1u128 << 63);
        let sar_b_off = repeat(1u128 << (63 - b));
        let sar_t_off = repeat(1u128 << (63 - (2 * b - 60)));
        let lsh_vec = repeat(shift as u128);
        let rsh_vec = repeat((b - shift) as u128);
        let pad_vec = repeat(pad as u128);
        let pad_half_m1 = repeat(if pad > 0 { (1u128 << (pad - 1)) - 1 } else { 0 });
        let b_half_m1 = repeat((1u128 << (b - 1)) - 1);
        let zero = _mm256_setzero_si256();
        let one = repeat(1);
        let half = n / 2;

        let tw = load(t.inv.as_ptr().add(1).cast());
        let raw_u = &t.ci_unfold[n.ilog2() as usize];
        let u_vecs = [
            load(raw_u[0].as_ptr().cast()),
            load(raw_u[1].as_ptr().cast()),
            load(raw_u[2].as_ptr().cast()),
            load(raw_u[3].as_ptr().cast()),
        ];

        let mut lo = [[zero; T]; 2];
        let mut top = [[zero; T]; 2];
        let mut sticky = [[zero; T]; 2];
        let mut lower = [[zero; T]; 2];
        let mut small = [[zero; T]; 2];
        let mut cc = [[zero; T]; 2];

        for k in (0..total).rev() {
            let base = src.add(k * stride).cast::<V>();
            for j in 0..T {
                let idx = first + 4 * j;
                if T > 2 && k > 0 {
                    _mm_prefetch::<_MM_HINT_T0>(src.add((k - 1) * stride + 4 * idx).cast());
                    _mm_prefetch::<_MM_HINT_T0>(src.add((k - 1) * stride + 4 * (half - idx - 4)).cast());
                    _mm_prefetch::<_MM_HINT_T0>(src.add((k - 1) * stride + 4 * (n - idx - 4)).cast());
                    _mm_prefetch::<_MM_HINT_T0>(src.add((k - 1) * stride + 4 * (half + idx)).cast());
                }
                let both = ci_paired_crt(base, idx / 2, n, tw, &u_vecs);
                for side in 0..2 {
                    let (x, y) = both[side];
                    let out_idx = idx + side * half;
                    let a = add64(x, lo[side][j]);
                    let z = if EXACT { add64(a, bias) } else { a };
                    let z_sar = _mm256_sub_epi64(_mm256_srlv_epi64(add64(z, sign63), b_vec), sar_b_off);
                    let y_low = _mm256_and_si256(_mm256_sllv_epi64(y, s_vec), b_mask);
                    lo[side][j] = add64(y_low, add64(z_sar, top[side][j]));
                    top[side][j] = _mm256_sub_epi64(_mm256_srlv_epi64(add64(y, sign63), t_vec), sar_t_off);
                    let d = dst.add(out_idx);
                    if EXACT {
                        store(d.add(k * dstride).cast(), _mm256_sub_epi64(_mm256_and_si256(z, b_mask), bias));
                        continue;
                    }
                    let u_dig = _mm256_and_si256(z, b_mask);
                    let mut v = _mm256_or_si256(_mm256_and_si256(_mm256_sllv_epi64(u_dig, lsh_vec), b_mask), small[side][j]);
                    small[side][j] = _mm256_srlv_epi64(u_dig, rsh_vec);
                    if k >= live {
                        if k == live {
                            lower[side][j] = v;
                        } else {
                            sticky[side][j] = _mm256_or_si256(sticky[side][j], v);
                        }
                        continue;
                    }
                    if k + 1 == live {
                        if pad > 0 {
                            let st = _mm256_or_si256(sticky[side][j], lower[side][j]);
                            let odd = _mm256_srlv_epi64(v, pad_vec);
                            let inc = _mm256_and_si256(one, _mm256_or_si256(odd, _mm256_cmpgt_epi64(st, zero)));
                            v = add64(v, add64(inc, pad_half_m1));
                        } else {
                            let inc = _mm256_and_si256(one, _mm256_or_si256(v, _mm256_cmpgt_epi64(sticky[side][j], zero)));
                            v = add64(v, _mm256_srlv_epi64(add64(add64(inc, lower[side][j]), b_half_m1), b_vec));
                        }
                        let c = add64(v, bias);
                        cc[side][j] = _mm256_srlv_epi64(c, b_vec);
                        store(d.add(k * dstride).cast(), _mm256_sub_epi64(_mm256_and_si256(c, keep), bias));
                    } else {
                        let c = add64(add64(v, cc[side][j]), bias);
                        cc[side][j] = _mm256_srlv_epi64(c, b_vec);
                        store(d.add(k * dstride).cast(), _mm256_sub_epi64(_mm256_and_si256(c, b_mask), bias));
                    }
                }
            }
        }
    }
}

/// Completes the final inverse butterfly `m = 1`, CI unfold, CRT lift, shift (`0 <= shift < base2k`),
/// carry propagation, and ties-to-even rounding from [`ci_tail`] outputs into canonical base-`2^base2k` digits.
///
/// # Safety
///
/// `src` covers `total` limbs of `4 * n` `u32` at stride `stride`; `dst` covers `live` limbs of `n` `i64` at stride
/// `dstride` and does not alias `src`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn ci_carry_fused<E: poulpy_hal::execution::TaskExecutor>(
    t: &PackedTable,
    n: usize,
    b: usize,
    src: *const u32,
    stride: usize,
    dst: *mut i64,
    dstride: usize,
    total: usize,
    k: usize,
    shift: usize,
) {
    t.check(n);
    let live = k.div_ceil(b);
    let pad = live * b - k;
    assert!(t.ci && (32..=58).contains(&b) && (1..=total).contains(&live) && shift < b);
    let src_addr = src as usize;
    let dst_addr = dst as usize;
    let exact = live == total && pad == 0 && shift == 0;
    let half = n / 2;

    if n >= 1024 {
        // Each task handles two mirrored 256-coeff strips of the lower half (and their paired upper-half strips).
        E::for_each(n / 1024, |blk| unsafe {
            let src_p = src_addr as *const u32;
            let dst_p = dst_addr as *mut i64;
            for i in (0..256).step_by(64) {
                let one = |x: usize| {
                    if exact {
                        ci_fused_tile::<16, true>(src_p, stride, dst_p, dstride, n, b, total, live, shift, pad, x, t);
                    } else {
                        ci_fused_tile::<16, false>(src_p, stride, dst_p, dstride, n, b, total, live, shift, pad, x, t);
                    }
                };
                one(256 * blk + i);
                one(half - 256 * blk - i - 64);
            }
        });
    } else if n >= 128 {
        for x in (0..half).step_by(64) {
            unsafe {
                if exact {
                    ci_fused_tile::<16, true>(src, stride, dst, dstride, n, b, total, live, shift, pad, x, t);
                } else {
                    ci_fused_tile::<16, false>(src, stride, dst, dstride, n, b, total, live, shift, pad, x, t);
                }
            }
        }
    } else {
        for x in (0..half).step_by(8) {
            unsafe {
                if exact {
                    ci_fused_tile::<2, true>(src, stride, dst, dstride, n, b, total, live, shift, pad, x, t);
                } else {
                    ci_fused_tile::<2, false>(src, stride, dst, dstride, n, b, total, live, shift, pad, x, t);
                }
            }
        }
    }
}

/// Scales the `n / 2` registers of `src` by `n^-1` and the CRT weights, undoes the conjugate-invariant fold with `CI`,
/// and writes the `n` centred coefficients at `dst`.
///
/// # Safety
///
/// `src` holds `n / 2` registers of halves below `2q` and `dst` `n` i128, `n` a multiple of eight.
unsafe fn finish<const CI: bool>(dst: *mut i128, src: *const V, n: usize, t: &PackedTable) {
    unsafe {
        let q = prime();
        let (finish, constant) = &t.scales[n.ilog2() as usize];
        let w = load(finish.0.as_ptr().cast());
        let imag = load(t.imag.0.as_ptr().cast());
        let constant = load(constant.0.as_ptr().cast());
        for i in (0..n / 2).step_by(4) {
            let mut u = [_mm256_setzero_si256(); 4];
            for (j, uj) in u.iter_mut().enumerate() {
                let x = load(src.add(i + j));
                let r = if CI {
                    let a = load(src.add((n / 2 - i - j) & (n / 2 - 1)));
                    let b = load(src.add(n / 2 - i - j - 1));
                    let y = _mm256_blend_epi32::<0xaa>(a, b);
                    let z = add(x, times(y, imag, q));
                    if i + j == 0 {
                        merge(mont(x, constant, hi(constant), q), mont(hi(z), w, hi(w), q))
                    } else {
                        times(z, w, q)
                    }
                } else {
                    times(x, w, q)
                };
                *uj = fold(r, dup(q));
            }
            // Each register holds two coefficients per prime: the pairs of two registers make four coefficients.
            for j in 0..2 {
                let x = u[2 * j];
                let y = u[2 * j + 1];
                reconstruct4(dst.add(2 * i + 4 * j), [x, hi(x), y, hi(y)]);
            }
        }
    }
}

/// The `n` centred coefficients of the inverse output `tmp` of [`inverse`], into `dst`.
pub(super) fn reconstruct(t: &PackedTable, n: usize, tmp: &[u64], dst: &mut [i128]) {
    t.check(n);
    assert!(
        tmp.len() >= 2 * n && dst.len() >= n,
        "packed transform: 2n words and n coefficients required"
    );
    // SAFETY: `tmp` holds the n / 2 registers [`inverse`] wrote and `dst` n i128; n is a multiple of eight.
    unsafe {
        if t.ci {
            finish::<true>(dst.as_mut_ptr(), tmp.as_ptr().cast(), n, t)
        } else {
            finish::<false>(dst.as_mut_ptr(), tmp.as_ptr().cast(), n, t)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ntt4x30::{NTT4x30Avx, split_tables};
    use poulpy_cpu_portable::kernels::ntt4x30::fused::{self, lift as split_lift};
    use poulpy_hal::layouts::{ConjugateInvariant, Module, Ring, Standard};

    const EDGES: [i64; 8] = [0, 1, -1, i64::MIN, i64::MAX, 1 << 51, -(1 << 51), (1 << 32) - 1];

    fn parity<R: Ring>(module: &Module<NTT4x30Avx>, t: &PackedTable, n: usize, ci: bool) {
        let tables = split_tables(module);
        let mut rng = module.source([29; 32]);
        let mut a: Vec<i64> = (0..n).map(|_| rng.next_i64()).collect();
        for (k, &e) in EDGES.iter().enumerate().take(n / 2) {
            a[k] = e;
            a[n / 2 + k] = e;
            a[n - 1 - k] = e;
        }
        let (mut have, mut want) = (vec![0u32; 4 * n], vec![0u32; 4 * n]);
        let mut tmp = vec![0u64; 4 * n];
        forward(t, n, &a, &mut have);
        fused::dft_limb_with::<NTT4x30Avx, R>(tables, n, &mut want, &a, &mut tmp);
        assert!(have == want, "forward at n = {n}, ci = {ci}");

        let mut r: Vec<u32> = (0..4 * n).map(|i| (rng.next_i64() as u64 % Q[i % 4] as u64) as u32).collect();
        for k in 0..8.min(n) {
            r[4 * k..4 * k + 4].copy_from_slice(&if k % 2 == 0 { [0; 4] } else { Q.map(|q| q - 1) });
            r[4 * (n - 1 - k)..4 * (n - k)].copy_from_slice(&Q.map(|q| q - 1));
        }
        let (mut have, mut want) = (vec![0i128; n], vec![0i128; n]);
        inverse(t, n, &r, &mut tmp);
        reconstruct(t, n, &tmp, &mut have);
        fused::idft_limb::<NTT4x30Avx, R>(tables, n, &mut want, &r, &mut tmp);
        assert!(have == want, "inverse at n = {n}, ci = {ci}");
    }

    /// Forward and inverse against the split transform at every degree on both rings, from one table of the largest
    /// degree, on every i64 input and on canonical residues at both ends of their range.
    #[test]
    fn packed_parity_full_degree() {
        let module = Module::<NTT4x30Avx>::new(MAX_DEGREE as _);
        let (standard, invariant) = (PackedTable::new(MAX_DEGREE, false), PackedTable::new(MAX_DEGREE, true));
        for log_n in MIN_DEGREE.ilog2()..=MAX_DEGREE.ilog2() {
            parity::<Standard>(&module, &standard, 1 << log_n, false);
            parity::<ConjugateInvariant>(&module, &invariant, 1 << log_n, true);
        }
    }

    /// The CRT lift of `reconstruct4` against the split transform's around zero, `P / 2` and `P`.
    #[test]
    fn packed_reconstruct_boundaries() {
        for value in [0, 1, 2, P / 2 - 1, P / 2, P / 2 + 1, P / 2 + 2, P - 2, P - 1] {
            let residues: [u32; 4] = std::array::from_fn(|i| ((value % Q[i] as u128) * CRT[i] as u128 % Q[i] as u128) as u32);
            let mut out = [0i128; 4];
            // SAFETY: `out` holds four i128.
            unsafe {
                let x = _mm256_set_epi64x(residues[3] as i64, residues[2] as i64, residues[1] as i64, residues[0] as i64);
                reconstruct4(out.as_mut_ptr(), [x; 4]);
            }
            assert_eq!(out, [split_lift(value); 4], "value {value}");
        }
    }

    /// `ROOT` has order exactly `2^LOG_ROOT_ORDER` modulo each prime.
    #[test]
    fn packed_root_order() {
        for i in 0..4 {
            assert_eq!(pow(ROOT[i], 1 << LOG_ROOT_ORDER, Q[i]), 1);
            assert_eq!(pow(ROOT[i], 1 << (LOG_ROOT_ORDER - 1), Q[i]), Q[i] - 1);
        }
    }

    #[test]
    fn packed_automorphism_and_partial_parity() {
        let module = Module::<NTT4x30Avx>::new(4096);
        let t = PackedTable::new(4096, false);
        let mut rng = module.source([71; 32]);
        for n in [16usize, 64, 256, 2048, 4096] {
            let a: Vec<i64> = (0..n).map(|_| rng.next_i64() >> 12).collect();
            for &p in &[1i64, 5, -1, 13, (2 * n - 3) as i64] {
                let mut perm = vec![0i64; n];
                let p_mod = p.rem_euclid(2 * n as i64) as usize;
                for (i, &val) in a.iter().enumerate() {
                    let e = (i * p_mod) & (2 * n - 1);
                    perm[e & (n - 1)] = if e >= n { val.wrapping_neg() } else { val };
                }
                let mut want = vec![0u32; 4 * n];
                let mut got = vec![0u32; 4 * n];
                forward(&t, n, &perm, &mut want);
                forward_automorphism(&t, n, &a, &mut got, p);
                assert_eq!(got, want, "forward_automorphism mismatch n={n} p={p}");

                for m in [2usize, 4, 8, 16, 32, 64].into_iter().filter(|&m| m < n) {
                    let mut part = vec![0u32; 4 * n];
                    forward_partial(&t, n, m, &a, &mut part, p);
                    extend_partial(&t, n, m, &mut part);
                    assert_eq!(part, want, "partial+extend mismatch n={n} m={m} p={p}");
                }
            }

            // Verify partial inverse on subring-periodic multiplier g(X^(n/m)).
            for m in [2usize, 4, 16, 64].into_iter().filter(|&m| m < n) {
                let stride = n / m;
                let mut g = vec![0i64; n];
                for j in 0..m {
                    g[j * stride] = rng.next_i64() >> 40;
                }
                let mut fa = vec![0u32; 4 * n];
                let mut fg = vec![0u32; 4 * n];
                forward(&t, n, &a, &mut fa);
                forward(&t, n, &g, &mut fg);
                let mut prod_full = vec![0u32; 4 * n];
                for i in 0..n {
                    for r in 0..4 {
                        prod_full[4 * i + r] = ((fa[4 * i + r] as u64 * fg[4 * i + r] as u64) % Q[r] as u64) as u32;
                    }
                }
                let mut tmp = vec![0u64; 2 * n];
                let mut want_big = vec![0i128; n];
                inverse(&t, n, &prod_full, &mut tmp);
                reconstruct(&t, n, &tmp, &mut want_big);

                // Partial path: `g` is constant on each coset of size `stride`; scale by `stride = n / m`.
                let mut pa = vec![0u32; 4 * n];
                forward_partial(&t, n, m, &a, &mut pa, 1);
                for b in 0..m {
                    let g_coset = &fg[4 * b * stride..4 * b * stride + 4];
                    let g_scaled: [u64; 4] = std::array::from_fn(|r| (g_coset[r] as u64 * stride as u64) % Q[r] as u64);
                    for j in 0..stride {
                        let idx = 4 * (b * stride + j);
                        for r in 0..4 {
                            pa[idx + r] = ((pa[idx + r] as u64 * g_scaled[r]) % Q[r] as u64) as u32;
                        }
                    }
                }
                inverse_partial(&t, n, m, &mut pa);
                let mut got_big = vec![0i128; n];
                let tmp_view: &[u64] = bytemuck::cast_slice(&pa);
                reconstruct(&t, n, tmp_view, &mut got_big);
                assert_eq!(got_big, want_big, "inverse_partial mismatch n={n} m={m}");
            }
        }
    }

    #[test]
    fn packed_ci_split_head_leaf_tail_carry_parity() {
        use poulpy_hal::execution::SerialTaskExecutor;
        let module = Module::<NTT4x30Avx>::new(4096);
        let t = PackedTable::new(4096, true);
        let mut rng = module.source([83; 32]);
        for n in [256usize, 512, 1024, 2048, 4096] {
            for &base2k in &[36usize, 52, 58] {
                let half_lim = 1i64 << (base2k - 1);
                let a: Vec<i64> = (0..n).map(|_| (rng.next_i64() & (half_lim - 1)) - (half_lim / 2)).collect();
                let mut want_fwd = vec![0u32; 4 * n];
                forward(&t, n, &a, &mut want_fwd);

                let mut split_buf = vec![0u32; 4 * n];
                ci_head::<false, 128>(&t, n, &a, &mut split_buf);
                for b in 0..n / 128 {
                    ci_leaf::<false, 128>(&t, n, &mut split_buf[4 * 128 * b..4 * 128 * (b + 1)], b);
                }
                // Check `ci_head::<false>` output equals `want_fwd * 2^16 mod q`.
                for i in 0..n {
                    for r in 0..4 {
                        let exp = ((want_fwd[4 * i + r] as u64) << 16) % Q[r] as u64;
                        assert_eq!(
                            split_buf[4 * i + r] as u64,
                            exp,
                            "ci_head<false> mismatch n={n} base2k={base2k} i={i}"
                        );
                    }
                }

                // Check `ci_head::<true>` output equals `want_fwd * 2^32 mod q`.
                let mut gadget_buf = vec![0u32; 4 * n];
                ci_head::<true, 128>(&t, n, &a, &mut gadget_buf);
                for b in 0..n / 128 {
                    ci_leaf::<false, 128>(&t, n, &mut gadget_buf[4 * 128 * b..4 * 128 * (b + 1)], b);
                }
                for i in 0..n {
                    for r in 0..4 {
                        let exp = ((want_fwd[4 * i + r] as u64) << 32) % Q[r] as u64;
                        assert_eq!(
                            gadget_buf[4 * i + r] as u64,
                            exp,
                            "ci_head<true> mismatch n={n} base2k={base2k} i={i}"
                        );
                    }
                }

                // Check `ci_leaf::<true>` + `ci_tail` + `ci_carry_fused` against `inverse_in_place` + `carry_normalize_tiled`.
                let total = 3usize;
                let mut raw_a = vec![0u32; total * 4 * n];
                for i in 0..total * n {
                    for r in 0..4 {
                        raw_a[4 * i + r] = ((rng.next_i64() as u64) % Q[r] as u64) as u32;
                    }
                }
                let mut ref_a = raw_a.clone();
                for l in 0..total {
                    inverse_in_place(&t, n, &mut ref_a[l * 4 * n..(l + 1) * 4 * n]);
                }
                let mut fast_a = raw_a.clone();
                for l in 0..total {
                    let limb = &mut fast_a[l * 4 * n..(l + 1) * 4 * n];
                    for b in 0..n / 128 {
                        ci_leaf::<true, 128>(&t, n, &mut limb[4 * 128 * b..4 * 128 * (b + 1)], b);
                    }
                    ci_tail::<128>(&t, n, limb);
                }
                for &(k, shift) in &[
                    (total * base2k, 0usize),
                    (total * base2k - 7, 3),
                    (base2k, 0),
                    (base2k + 5, base2k - 1),
                ] {
                    let live = k.div_ceil(base2k);
                    let mut want = vec![0i64; live * n];
                    let mut got = vec![0i64; live * n];
                    unsafe {
                        carry_normalize_tiled::<SerialTaskExecutor>(
                            &t,
                            n,
                            base2k,
                            k,
                            shift as i64,
                            ref_a.as_ptr(),
                            4 * n,
                            total,
                            want.as_mut_ptr(),
                            n,
                            live,
                            None,
                        );
                        ci_carry_fused::<SerialTaskExecutor>(
                            &t,
                            n,
                            base2k,
                            fast_a.as_ptr(),
                            4 * n,
                            got.as_mut_ptr(),
                            n,
                            total,
                            k,
                            shift,
                        );
                    }
                    assert_eq!(got, want, "ci_carry_fused mismatch n={n} base2k={base2k} k={k} shift={shift}");
                }
            }
        }
    }
}
