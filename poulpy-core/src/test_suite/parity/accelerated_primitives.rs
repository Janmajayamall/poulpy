//! Cross-backend bit-exact parity tests for [`GLWEDirectLinear`], [`GLWEKeyswitchBatch`],
//! and [`GLWECIWeightedConversion`].

use std::io::Cursor;

use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    api::{MatZnxAlloc, ModuleNew, ModuleSource, ScalarZnxAlloc, VecZnxAlloc},
    layouts::{
        Backend, ConjugateInvariant, CopyFromHost, CopyToHost, DataView, DataViewMut, MatZnx, MatZnxToBackendRef, Module,
        ReaderFrom, Ring, ScalarZnx, ScalarZnxToBackendRef, Standard, VecZnx, VecZnxToBackendRef, WriterTo, ZnxView, ZnxViewMut,
        transfer_buf_into,
    },
    oep::{HalMatZnxImpl, HalScalarZnxImpl, HalVecZnxImpl},
    source::Source,
    test_suite::TestParams,
};

use super::poisoned_scratch;
use crate::{
    Distribution, GLWECIWeightedConversion, GLWEDirectLinear, GLWEKeyswitchBatch, GetDistributionMut,
    api::TransferInto,
    layouts::{
        Base2K, Degree, Dnum, GGLWEToBackendRef, GLWE, GLWEAlloc, GLWECIWeightedEmbedLayout, GLWECIWeightedTraceLayout,
        GLWEDirectLinearStage, GLWEDirectLinearStageLayout, GLWEInfos, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc,
        GLWEPlaintextLayout, GLWESecret, GLWESecretAlloc, GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWESwitchingKeyLayout,
        LWEInfos, ModuleCoreAlloc, Rank, SetK, TorusPrecision, galois_from_parts, galois_of_rotation,
    },
    oep::{EncryptionImpl, GLWECIWeightedConversionImpl, GLWEDirectLinearImpl, GLWEKeyswitchBatchImpl},
    security::{SecretDescription, ValidateSecurity},
};

fn fill_canonical_glwe<Rg: Ring>(glwe: &mut GLWE<AlignedBuf, i64, Rg>, base2k: usize, k: usize, rng: &mut Source) {
    let size = k.div_ceil(base2k);
    let pad = size * base2k - k;
    let half = 1i64 << (base2k - 1);
    let mask = (1u64 << base2k) - 1;
    let pad_mask = !((1i64 << pad) - 1);
    glwe.data_mut().raw_mut().fill(0);
    for col in 0..glwe.data().cols() {
        for limb in 0..size {
            for v in glwe.data_mut().at_mut(col, limb).iter_mut() {
                let raw = (((rng.next_i64() as u64) & mask) as i64) - half;
                *v = if limb + 1 == size && pad > 0 { raw & pad_mask } else { raw };
            }
        }
    }
    glwe.set_k(TorusPrecision(k as u32));
    glwe.set_canonical(true);
}

fn fill_small_poly(dst: &mut [i64], bound_bits: usize, rng: &mut Source) {
    let half = 1i64 << (bound_bits - 1);
    let mask = (1u64 << bound_bits) - 1;
    for v in dst.iter_mut() {
        *v = (((rng.next_i64() as u64) & mask) as i64) - half;
    }
}

fn transfer_glwe_to_host<BE, Rg>(src: &GLWE<BE::OwnedBuf, i64, Rg>) -> GLWE<AlignedBuf, i64, Rg>
where
    BE: Backend<ZnxWord = i64>,
    BE::OwnedBuf: CopyToHost,
    Rg: Ring,
{
    let layout = GLWELayout {
        n: src.n(),
        base2k: src.base2k(),
        k: src.max_k(),
        rank: src.rank(),
    };
    let mut host = GLWE::<AlignedBuf, i64, Rg>::alloc_from_infos(&layout);
    host.set_k(src.k());
    src.transfer_into(&mut host);
    host
}

fn alloc_host_mat_znx(n: usize, rows: usize, cols_in: usize, cols_out: usize, size: usize) -> MatZnx<AlignedBuf, i64, Standard> {
    let bytes = MatZnx::<AlignedBuf, i64, Standard>::bytes_of(n, rows, cols_in, cols_out, size);
    MatZnx::from_data(alloc_aligned(bytes), n, rows, cols_in, cols_out, size)
}

fn alloc_host_vec_znx(n: usize, cols: usize, size: usize) -> VecZnx<AlignedBuf, i64, Standard> {
    let bytes = VecZnx::<AlignedBuf, i64, Standard>::bytes_of(n, cols, size);
    VecZnx::from_data(alloc_aligned(bytes), n, cols, size)
}

fn alloc_host_scalar_znx(n: usize, cols: usize) -> ScalarZnx<AlignedBuf, i64, Standard> {
    let bytes = ScalarZnx::<AlignedBuf, i64, Standard>::bytes_of(n, cols);
    ScalarZnx::from_data(alloc_aligned(bytes), n, cols)
}

/// Bit-exact cross-backend parity + serialization + security validation for [`GLWEDirectLinear`].
pub fn test_glwe_direct_linear_parity<BRef, BTest>(params: &TestParams)
where
    BRef: Backend<ZnxWord = i64>
        + HalVecZnxImpl<Standard>
        + HalMatZnxImpl<Standard>
        + EncryptionImpl<Standard>
        + GLWEDirectLinearImpl,
    BTest: Backend<ZnxWord = i64>
        + HalVecZnxImpl<Standard>
        + HalMatZnxImpl<Standard>
        + EncryptionImpl<Standard>
        + GLWEDirectLinearImpl,
    BRef::OwnedBuf: CopyFromHost + CopyToHost,
    BTest::OwnedBuf: CopyFromHost + CopyToHost,
    Module<BRef>: ModuleNew<BRef>
        + ModuleSource
        + ModuleCoreAlloc<OwnedBuf = BRef::OwnedBuf, ZnxWord = i64>
        + GLWEDirectLinear<BRef>
        + MatZnxAlloc<BRef>,
    Module<BTest>: ModuleNew<BTest>
        + ModuleSource
        + ModuleCoreAlloc<OwnedBuf = BTest::OwnedBuf, ZnxWord = i64>
        + GLWEDirectLinear<BTest>
        + MatZnxAlloc<BTest>,
{
    let n = params.n;
    let base2k = params.base2k;
    let m_ref = Module::<BRef>::new(n as u64);
    let m_test = Module::<BTest>::new(n as u64);

    let mut rng = m_ref.source([0xD1; 32]);
    let mut sk_host = GLWESecret::<AlignedBuf, i64, Standard>::alloc(Degree(n as u32), Rank(1));
    fill_small_poly(sk_host.data_mut().at_mut(0, 0), 2, &mut rng);
    for v in sk_host.data_mut().at_mut(0, 0).iter_mut() {
        *v = (*v).clamp(-1, 1);
    }
    *sk_host.dist_mut() = Distribution::TernaryProb(0.5);

    let mut sk_ref = m_ref.glwe_secret_alloc::<Standard>(Rank(1));
    let mut sk_test = m_test.glwe_secret_alloc::<Standard>(Rank(1));
    sk_host.transfer_into(&mut sk_ref);
    sk_host.transfer_into(&mut sk_test);

    let diag_bits = (base2k.saturating_sub(12)).clamp(4, 24);
    // Cover fast-path (3,6), (3,5), (2,4) AND general (1,3), (4,7) shapes, including conjugating Galois elements.
    let shapes: &[(usize, usize, usize, usize)] = &[
        (3, 6, 11, 2 * base2k + (base2k / 2).max(1)),
        (3, 5, 7, 2 * base2k),
        (2, 4, 9, base2k + (base2k / 3).max(1)),
        (1, 3, 5, base2k - 1),
        (4, 7, 3, 3 * base2k + 3),
    ];

    for &(l, k, rows, res_k_bits) in shapes {
        let mut galois = Vec::with_capacity(rows);
        for r in 0..rows {
            if r % 3 == 2 {
                galois.push(galois_from_parts(true, (r as i64) * 3));
            } else {
                galois.push(galois_of_rotation((r as i64) * 5 - 3));
            }
        }
        let layout = GLWEDirectLinearStageLayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            rank: Rank(1),
            input_limbs: l,
            key_limbs: k,
            galois_elements: galois,
        };
        // Security validation contract.
        let secret_desc = SecretDescription::new(n, Distribution::TernaryProb(0.5));
        assert_eq!(layout.moduli(&secret_desc).len(), 1);

        let mut diag_host = alloc_host_mat_znx(n, rows, 1, 1, 1);
        for r in 0..rows {
            fill_small_poly(diag_host.at_mut(r, 0).at_mut(0, 0), diag_bits, &mut rng);
        }
        let mut diag_ref = m_ref.mat_znx_alloc::<Standard>(n, rows, 1, 1, 1);
        let mut diag_test = m_test.mat_znx_alloc::<Standard>(n, rows, 1, 1, 1);
        transfer_buf_into(diag_host.data(), diag_ref.data_mut());
        transfer_buf_into(diag_host.data(), diag_test.data_mut());

        // Encrypt on both backends with identical PRNG seeds -> bit-exact raw stage.
        let mut stage_ref = GLWEDirectLinearStage::<BRef::OwnedBuf, i64>::alloc_backend::<BRef>(&layout);
        let mut stage_test = GLWEDirectLinearStage::<BTest::OwnedBuf, i64>::alloc_backend::<BTest>(&layout);
        let mut s_ref = poisoned_scratch::<BRef>(m_ref.glwe_direct_linear_stage_encrypt_sk_tmp_bytes(&layout));
        let mut s_test = poisoned_scratch::<BTest>(m_test.glwe_direct_linear_stage_encrypt_sk_tmp_bytes(&layout));
        let (mut xe_ref, mut xa_ref) = (m_ref.source([0xA1; 32]), m_ref.source([0xB2; 32]));
        let (mut xe_test, mut xa_test) = (m_test.source([0xA1; 32]), m_test.source([0xB2; 32]));
        let diag_ref_view =
            <MatZnx<BRef::OwnedBuf, i64, Standard> as MatZnxToBackendRef<BRef, Standard>>::to_backend_ref(&diag_ref);
        let diag_test_view =
            <MatZnx<BTest::OwnedBuf, i64, Standard> as MatZnxToBackendRef<BTest, Standard>>::to_backend_ref(&diag_test);
        m_ref.glwe_direct_linear_stage_encrypt_sk(
            &mut stage_ref,
            &diag_ref_view,
            &sk_ref,
            &mut xe_ref,
            &mut xa_ref,
            &mut s_ref.borrow(),
        );
        m_test.glwe_direct_linear_stage_encrypt_sk(
            &mut stage_test,
            &diag_test_view,
            &sk_test,
            &mut xe_test,
            &mut xa_test,
            &mut s_test.borrow(),
        );
        let mut host_ref = GLWEDirectLinearStage::<AlignedBuf, i64>::alloc_from_infos(&layout);
        let mut host_test = GLWEDirectLinearStage::<AlignedBuf, i64>::alloc_from_infos(&layout);
        stage_ref.transfer_into(&mut host_ref);
        stage_test.transfer_into(&mut host_test);
        assert_eq!(
            host_ref, host_test,
            "direct linear encrypt_sk parity failed (L={l}, K={k}, R={rows})"
        );

        // Serialization roundtrip check.
        let mut wire = Vec::new();
        host_test.write_to(&mut wire).expect("write_to");
        let mut decoded = GLWEDirectLinearStage::<AlignedBuf, i64>::alloc_from_infos(&layout);
        decoded.read_from(&mut Cursor::new(&wire)).expect("read_from");
        assert_eq!(host_test, decoded, "direct linear stage WriterTo/ReaderFrom roundtrip failed");

        // Prepare stage and diagonals independently on each backend.
        let mut stage_prep_ref = m_ref.glwe_direct_linear_stage_prepared_alloc(&layout);
        let mut stage_prep_test = m_test.glwe_direct_linear_stage_prepared_alloc(&layout);
        let mut s_ref = poisoned_scratch::<BRef>(m_ref.glwe_direct_linear_stage_prepare_tmp_bytes(&layout));
        let mut s_test = poisoned_scratch::<BTest>(m_test.glwe_direct_linear_stage_prepare_tmp_bytes(&layout));
        m_ref.glwe_direct_linear_stage_prepare(&mut stage_prep_ref, &stage_ref.to_backend_ref(), &mut s_ref.borrow());
        m_test.glwe_direct_linear_stage_prepare(&mut stage_prep_test, &stage_test.to_backend_ref(), &mut s_test.borrow());

        let mut diag_prep_ref =
            m_ref.glwe_direct_linear_diagonals_prepared_alloc(layout.n, layout.base2k, layout.galois_elements.clone());
        let mut diag_prep_test =
            m_test.glwe_direct_linear_diagonals_prepared_alloc(layout.n, layout.base2k, layout.galois_elements.clone());
        let mut s_ref = poisoned_scratch::<BRef>(m_ref.glwe_direct_linear_diagonals_prepare_tmp_bytes(n, rows));
        let mut s_test = poisoned_scratch::<BTest>(m_test.glwe_direct_linear_diagonals_prepare_tmp_bytes(n, rows));
        m_ref.glwe_direct_linear_diagonals_prepare(&mut diag_prep_ref, &diag_ref_view, &mut s_ref.borrow());
        m_test.glwe_direct_linear_diagonals_prepare(&mut diag_prep_test, &diag_test_view, &mut s_test.borrow());

        // Evaluate with both full input (`a_k = l * base2k - 3`) and partial input (`a_k = (l - 1).max(1) * base2k - 2`).
        let a_cases = [l * base2k - 3, (l.saturating_sub(1)).max(1) * base2k - 2];
        for a_k in a_cases {
            let a_layout = GLWELayout {
                n: Degree(n as u32),
                base2k: Base2K(base2k as u32),
                k: TorusPrecision((l * base2k) as u32),
                rank: Rank(1),
            };
            let res_layout = GLWELayout {
                n: Degree(n as u32),
                base2k: Base2K(base2k as u32),
                k: TorusPrecision((k * base2k) as u32),
                rank: Rank(1),
            };
            let mut a_host = GLWE::<AlignedBuf, i64, Standard>::alloc_from_infos(&a_layout);
            fill_canonical_glwe(&mut a_host, base2k, a_k, &mut rng);

            let mut a_ref = m_ref.glwe_alloc_from_infos::<_, Standard>(&a_layout);
            let mut a_test = m_test.glwe_alloc_from_infos::<_, Standard>(&a_layout);
            a_ref.set_k(a_host.k());
            a_test.set_k(a_host.k());
            a_host.transfer_into(&mut a_ref);
            a_host.transfer_into(&mut a_test);

            let mut res_host_poison = GLWE::<AlignedBuf, i64, Standard>::alloc_from_infos(&res_layout);
            fill_canonical_glwe(&mut res_host_poison, base2k, k * base2k, &mut rng);
            let mut res_ref = m_ref.glwe_alloc_from_infos::<_, Standard>(&res_layout);
            let mut res_test = m_test.glwe_alloc_from_infos::<_, Standard>(&res_layout);
            res_host_poison.transfer_into(&mut res_ref);
            res_host_poison.transfer_into(&mut res_test);

            let mut s_ref = poisoned_scratch::<BRef>(m_ref.glwe_direct_linear_stage_eval_tmp_bytes(&res_ref, &a_ref, &layout));
            let mut s_test =
                poisoned_scratch::<BTest>(m_test.glwe_direct_linear_stage_eval_tmp_bytes(&res_test, &a_test, &layout));
            let rk = TorusPrecision(res_k_bits as u32);
            m_ref.glwe_direct_linear_stage_eval(&mut res_ref, rk, &a_ref, &diag_prep_ref, &stage_prep_ref, &mut s_ref.borrow());
            m_test.glwe_direct_linear_stage_eval(
                &mut res_test,
                rk,
                &a_test,
                &diag_prep_test,
                &stage_prep_test,
                &mut s_test.borrow(),
            );
            let want = transfer_glwe_to_host::<BRef, Standard>(&res_ref);
            let have = transfer_glwe_to_host::<BTest, Standard>(&res_test);
            assert_glwe_eq!(
                want,
                have,
                "direct linear eval parity failed (n={n}, base2k={base2k}, L={l}, K={k}, R={rows}, a_k={a_k}, res_k={res_k_bits})"
            );
        }
    }
}

/// Bit-exact cross-backend parity for [`GLWEKeyswitchBatch`].
pub fn test_glwe_keyswitch_batch_parity<BRef, BTest>(params: &TestParams)
where
    BRef: Backend<ZnxWord = i64>
        + HalVecZnxImpl<Standard>
        + HalMatZnxImpl<Standard>
        + EncryptionImpl<Standard>
        + GLWEKeyswitchBatchImpl,
    BTest: Backend<ZnxWord = i64>
        + HalVecZnxImpl<Standard>
        + HalMatZnxImpl<Standard>
        + EncryptionImpl<Standard>
        + GLWEKeyswitchBatchImpl,
    BRef::OwnedBuf: CopyFromHost + CopyToHost,
    BTest::OwnedBuf: CopyFromHost + CopyToHost,
    Module<BRef>: ModuleNew<BRef>
        + ModuleSource
        + ModuleCoreAlloc<OwnedBuf = BRef::OwnedBuf, ZnxWord = i64>
        + GLWEKeyswitchBatch<BRef>
        + VecZnxAlloc<BRef>,
    Module<BTest>: ModuleNew<BTest>
        + ModuleSource
        + ModuleCoreAlloc<OwnedBuf = BTest::OwnedBuf, ZnxWord = i64>
        + GLWEKeyswitchBatch<BTest>
        + VecZnxAlloc<BTest>,
{
    let n = params.n;
    let base2k = params.base2k;
    let m_ref = Module::<BRef>::new(n as u64);
    let m_test = Module::<BTest>::new(n as u64);
    let mut rng = m_ref.source([0xB5; 32]);

    let key_limbs = 5usize;
    let key_layout = GLWESwitchingKeyLayout {
        n: Degree(n as u32),
        base2k: Base2K(base2k as u32),
        dnum: Dnum(1),
        k_digit: TorusPrecision(base2k as u32),
        k_aux: TorusPrecision(((key_limbs - 1) * base2k) as u32),
        rank_in: Rank(1),
        rank_out: Rank(1),
        k_offset: TorusPrecision(0),
    };

    // Cover num_keys = 64 (specialized fast path), 17 (<=64 general), and 70 (>64 chunked).
    for num_keys in [64usize, 17, 70] {
        let mut batch_ref = m_ref.glwe_keyswitch_batch_prepared_alloc(&key_layout, num_keys);
        let mut batch_test = m_test.glwe_keyswitch_batch_prepared_alloc(&key_layout, num_keys);
        let mut s_prep_ref = poisoned_scratch::<BRef>(m_ref.glwe_keyswitch_batch_prepare_row_tmp_bytes(&key_layout));
        let mut s_prep_test = poisoned_scratch::<BTest>(m_test.glwe_keyswitch_batch_prepare_row_tmp_bytes(&key_layout));

        let mut key_host = GLWESwitchingKey::<AlignedBuf, i64, Standard>::alloc_from_infos(&key_layout);
        let mut key_ref = m_ref.glwe_switching_key_alloc_from_infos::<_, Standard>(&key_layout);
        let mut key_test = m_test.glwe_switching_key_alloc_from_infos::<_, Standard>(&key_layout);
        for r in 0..num_keys {
            for col in 0..2 {
                for limb in 0..key_limbs {
                    fill_small_poly(key_host.key.data_mut().at_mut(0, 0).at_mut(col, limb), base2k, &mut rng);
                }
            }
            key_host.transfer_into(&mut key_ref);
            key_host.transfer_into(&mut key_test);
            m_ref.glwe_keyswitch_batch_prepare_row(&mut batch_ref, r, &key_ref.to_backend_ref(), &mut s_prep_ref.borrow());
            m_test.glwe_keyswitch_batch_prepare_row(&mut batch_test, r, &key_test.to_backend_ref(), &mut s_prep_test.borrow());
        }

        let mut masks_host = alloc_host_vec_znx(n, num_keys, 1);
        for r in 0..num_keys {
            fill_small_poly(masks_host.at_mut(r, 0), base2k.min(48), &mut rng);
        }
        let mut masks_ref = m_ref.vec_znx_alloc::<Standard>(n, num_keys, 1);
        let mut masks_test = m_test.vec_znx_alloc::<Standard>(n, num_keys, 1);
        transfer_buf_into(masks_host.data(), masks_ref.data_mut());
        transfer_buf_into(masks_host.data(), masks_test.data_mut());

        let mut add_host = alloc_host_vec_znx(n, 1, key_limbs - 1);
        for limb in 0..key_limbs - 1 {
            fill_small_poly(add_host.at_mut(0, limb), base2k, &mut rng);
        }
        let mut add_ref = m_ref.vec_znx_alloc::<Standard>(n, 1, key_limbs - 1);
        let mut add_test = m_test.vec_znx_alloc::<Standard>(n, 1, key_limbs - 1);
        transfer_buf_into(add_host.data(), add_ref.data_mut());
        transfer_buf_into(add_host.data(), add_test.data_mut());

        let res_layout = GLWELayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            k: TorusPrecision((key_limbs * base2k) as u32),
            rank: Rank(1),
        };
        let res_k = TorusPrecision(((key_limbs - 1) * base2k - 5) as u32);
        for with_addend in [false, true] {
            let mut poison = GLWE::<AlignedBuf, i64, Standard>::alloc_from_infos(&res_layout);
            fill_canonical_glwe(&mut poison, base2k, key_limbs * base2k, &mut rng);
            let mut res_ref = m_ref.glwe_alloc_from_infos::<_, Standard>(&res_layout);
            let mut res_test = m_test.glwe_alloc_from_infos::<_, Standard>(&res_layout);
            poison.transfer_into(&mut res_ref);
            poison.transfer_into(&mut res_test);

            let mut s_ref = poisoned_scratch::<BRef>(m_ref.glwe_keyswitch_batch_eval_tmp_bytes(&res_ref, &key_layout, num_keys));
            let mut s_test =
                poisoned_scratch::<BTest>(m_test.glwe_keyswitch_batch_eval_tmp_bytes(&res_test, &key_layout, num_keys));
            let m_ref_view =
                <VecZnx<BRef::OwnedBuf, i64, Standard> as VecZnxToBackendRef<BRef, Standard>>::to_backend_ref(&masks_ref);
            let m_test_view =
                <VecZnx<BTest::OwnedBuf, i64, Standard> as VecZnxToBackendRef<BTest, Standard>>::to_backend_ref(&masks_test);
            let a_ref_view =
                <VecZnx<BRef::OwnedBuf, i64, Standard> as VecZnxToBackendRef<BRef, Standard>>::to_backend_ref(&add_ref);
            let a_test_view =
                <VecZnx<BTest::OwnedBuf, i64, Standard> as VecZnxToBackendRef<BTest, Standard>>::to_backend_ref(&add_test);
            m_ref.glwe_keyswitch_batch_eval(
                &mut res_ref,
                res_k,
                &m_ref_view,
                with_addend.then_some(&a_ref_view),
                &batch_ref,
                &mut s_ref.borrow(),
            );
            m_test.glwe_keyswitch_batch_eval(
                &mut res_test,
                res_k,
                &m_test_view,
                with_addend.then_some(&a_test_view),
                &batch_test,
                &mut s_test.borrow(),
            );
            let want = transfer_glwe_to_host::<BRef, Standard>(&res_ref);
            let have = transfer_glwe_to_host::<BTest, Standard>(&res_test);
            assert_glwe_eq!(
                want,
                have,
                "keyswitch batch eval parity failed (n={n}, base2k={base2k}, num_keys={num_keys}, addend={with_addend})"
            );
        }
    }
}

/// Bit-exact cross-backend parity for [`GLWECIWeightedConversion`] (both trace and embed).
pub fn test_glwe_ci_weighted_conversion_parity<BRef, BTest>(params: &TestParams)
where
    BRef: Backend<ZnxWord = i64>
        + HalVecZnxImpl<Standard>
        + HalVecZnxImpl<ConjugateInvariant>
        + HalScalarZnxImpl<Standard>
        + HalMatZnxImpl<Standard>
        + EncryptionImpl<Standard>
        + GLWECIWeightedConversionImpl,
    BTest: Backend<ZnxWord = i64>
        + HalVecZnxImpl<Standard>
        + HalVecZnxImpl<ConjugateInvariant>
        + HalScalarZnxImpl<Standard>
        + HalMatZnxImpl<Standard>
        + EncryptionImpl<Standard>
        + GLWECIWeightedConversionImpl,
    BRef::OwnedBuf: CopyFromHost + CopyToHost,
    BTest::OwnedBuf: CopyFromHost + CopyToHost,
    Module<BRef>: ModuleNew<BRef>
        + ModuleSource
        + ModuleCoreAlloc<OwnedBuf = BRef::OwnedBuf, ZnxWord = i64>
        + GLWECIWeightedConversion<BRef>
        + ScalarZnxAlloc<BRef>,
    Module<BTest>: ModuleNew<BTest>
        + ModuleSource
        + ModuleCoreAlloc<OwnedBuf = BTest::OwnedBuf, ZnxWord = i64>
        + GLWECIWeightedConversion<BTest>
        + ScalarZnxAlloc<BTest>,
{
    let n = params.n;
    let n2 = 2 * n;
    let base2k = params.base2k;
    let m_ref = Module::<BRef>::new(n2 as u64);
    let m_test = Module::<BTest>::new(n2 as u64);
    let mut rng = m_ref.source([0xC7; 32]);

    let weight_bits = (base2k.saturating_sub(8)).clamp(4, 24);
    let encoded_k = weight_bits + 2;

    // 1. Trace parity: cover fast (dnum=3, dsize=8) AND general (dnum=2, dsize=3), including conjugating p.
    for &(dnum, dsize, a_limbs, extra_limbs, res_k_bits) in &[
        (3usize, 8usize, 6usize, 8usize, 5 * base2k + 3),
        (2usize, 3usize, 5usize, 4usize, 4 * base2k - 2),
    ] {
        let key_limbs = dnum * dsize + extra_limbs;
        let key_layout = GLWESwitchingKeyLayout {
            n: Degree(n2 as u32),
            base2k: Base2K(base2k as u32),
            dnum: Dnum(dnum as u32),
            k_digit: TorusPrecision((dsize * base2k) as u32),
            k_aux: TorusPrecision((extra_limbs * base2k) as u32),
            rank_in: Rank(1),
            rank_out: Rank(1),
            k_offset: TorusPrecision(0),
        };
        let trace_layout = GLWECIWeightedTraceLayout {
            key_layout,
            galois_elements: vec![1, galois_of_rotation(1), galois_of_rotation(-1), galois_from_parts(true, 0)],
        };
        let mut prep_ref = m_ref.glwe_ci_weighted_trace_prepared_alloc(&trace_layout);
        let mut prep_test = m_test.glwe_ci_weighted_trace_prepared_alloc(&trace_layout);
        let mut s_ref = poisoned_scratch::<BRef>(m_ref.glwe_ci_weighted_trace_prepare_term_tmp_bytes(&key_layout));
        let mut s_test = poisoned_scratch::<BTest>(m_test.glwe_ci_weighted_trace_prepare_term_tmp_bytes(&key_layout));

        let pt_layout = GLWEPlaintextLayout {
            n: Degree(n2 as u32),
            base2k: Base2K(base2k as u32),
            k: TorusPrecision(base2k as u32),
        };

        for term in 0..trace_layout.num_terms() {
            let mut key_host = GLWESwitchingKey::<AlignedBuf, i64, Standard>::alloc_from_infos(&key_layout);
            for row in 0..dnum {
                for col in 0..2 {
                    for limb in 0..key_limbs {
                        fill_small_poly(key_host.key.data_mut().at_mut(row, 0).at_mut(col, limb), base2k, &mut rng);
                    }
                }
            }
            let mut key_ref = m_ref.glwe_switching_key_alloc_from_infos::<_, Standard>(&key_layout);
            let mut key_test = m_test.glwe_switching_key_alloc_from_infos::<_, Standard>(&key_layout);
            key_host.transfer_into(&mut key_ref);
            key_host.transfer_into(&mut key_test);

            // Weight as both GLWEPlaintext (scaled by 2^(base2k - encoded_k)) and raw integer ScalarZnx.
            let mut w_int_host = alloc_host_scalar_znx(n2, 1);
            fill_small_poly(w_int_host.at_mut(0, 0), weight_bits, &mut rng);
            let mut w_pt_host = GLWEPlaintext::<AlignedBuf, i64, Standard>::alloc_from_infos(&pt_layout);
            let shift = base2k - encoded_k;
            for (dst, &src) in w_pt_host.data_mut().at_mut(0, 0).iter_mut().zip(w_int_host.at(0, 0)) {
                *dst = src << shift;
            }

            let mut w_int_ref = m_ref.scalar_znx_alloc::<Standard>(n2, 1);
            let mut w_int_test = m_test.scalar_znx_alloc::<Standard>(n2, 1);
            transfer_buf_into(w_int_host.data(), w_int_ref.data_mut());
            transfer_buf_into(w_int_host.data(), w_int_test.data_mut());

            let mut w_pt_ref = m_ref.glwe_plaintext_alloc_from_infos::<_, Standard>(&pt_layout);
            let mut w_pt_test = m_test.glwe_plaintext_alloc_from_infos::<_, Standard>(&pt_layout);
            w_pt_host.transfer_into(&mut w_pt_ref);
            w_pt_host.transfer_into(&mut w_pt_test);

            let w_int_ref_view =
                <ScalarZnx<BRef::OwnedBuf, i64, Standard> as ScalarZnxToBackendRef<BRef, Standard>>::to_backend_ref(&w_int_ref);
            let w_int_test_view =
                <ScalarZnx<BTest::OwnedBuf, i64, Standard> as ScalarZnxToBackendRef<BTest, Standard>>::to_backend_ref(
                    &w_int_test,
                );

            m_ref.glwe_ci_weighted_trace_prepare_term(
                &mut prep_ref,
                term,
                &key_ref.to_backend_ref(),
                &w_pt_ref,
                &w_int_ref_view,
                encoded_k,
                &mut s_ref.borrow(),
            );
            m_test.glwe_ci_weighted_trace_prepare_term(
                &mut prep_test,
                term,
                &key_test.to_backend_ref(),
                &w_pt_test,
                &w_int_test_view,
                encoded_k,
                &mut s_test.borrow(),
            );
        }

        let a_layout = GLWELayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            k: TorusPrecision((a_limbs * base2k) as u32),
            rank: Rank(1),
        };
        let res_layout = GLWELayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            k: TorusPrecision((a_limbs * base2k) as u32),
            rank: Rank(1),
        };
        let mut a_host = GLWE::<AlignedBuf, i64, Standard>::alloc_from_infos(&a_layout);
        fill_canonical_glwe(&mut a_host, base2k, a_limbs * base2k - 3, &mut rng);
        let mut a_ref = m_ref.glwe_alloc_from_infos::<_, Standard>(&a_layout);
        let mut a_test = m_test.glwe_alloc_from_infos::<_, Standard>(&a_layout);
        a_ref.set_k(a_host.k());
        a_test.set_k(a_host.k());
        a_host.transfer_into(&mut a_ref);
        a_host.transfer_into(&mut a_test);

        let mut poison = GLWE::<AlignedBuf, i64, ConjugateInvariant>::alloc_from_infos(&res_layout);
        fill_canonical_glwe(&mut poison, base2k, a_limbs * base2k, &mut rng);
        let mut res_ref = m_ref.glwe_alloc_from_infos::<_, ConjugateInvariant>(&res_layout);
        let mut res_test = m_test.glwe_alloc_from_infos::<_, ConjugateInvariant>(&res_layout);
        poison.transfer_into(&mut res_ref);
        poison.transfer_into(&mut res_test);

        let mut s_ref = poisoned_scratch::<BRef>(m_ref.glwe_ci_weighted_trace_eval_tmp_bytes(&res_ref, &a_ref, &trace_layout));
        let mut s_test =
            poisoned_scratch::<BTest>(m_test.glwe_ci_weighted_trace_eval_tmp_bytes(&res_test, &a_test, &trace_layout));
        let rk = TorusPrecision(res_k_bits as u32);
        m_ref.glwe_ci_weighted_trace_eval(&mut res_ref, rk, &a_ref, &prep_ref, &mut s_ref.borrow());
        m_test.glwe_ci_weighted_trace_eval(&mut res_test, rk, &a_test, &prep_test, &mut s_test.borrow());
        let want = transfer_glwe_to_host::<BRef, ConjugateInvariant>(&res_ref);
        let have = transfer_glwe_to_host::<BTest, ConjugateInvariant>(&res_test);
        assert_glwe_eq!(
            want,
            have,
            "weighted CI trace parity failed (n={n}, base2k={base2k}, dnum={dnum}, dsize={dsize})"
        );
    }

    // 2. Embed parity: cover (dnum=1, dsize=6) AND (dnum=2, dsize=4).
    for &(dnum, dsize, a_limbs, extra_limbs, res_k_bits) in &[
        (1usize, 6usize, 5usize, 7usize, 4 * base2k + 3),
        (2usize, 4usize, 6usize, 6usize, 5 * base2k - 3),
    ] {
        let key_limbs = dnum * dsize + extra_limbs;
        let key_layout = GLWESwitchingKeyLayout {
            n: Degree(n2 as u32),
            base2k: Base2K(base2k as u32),
            dnum: Dnum(dnum as u32),
            k_digit: TorusPrecision((dsize * base2k) as u32),
            k_aux: TorusPrecision((extra_limbs * base2k) as u32),
            rank_in: Rank(1),
            rank_out: Rank(1),
            k_offset: TorusPrecision(0),
        };
        let embed_layout = GLWECIWeightedEmbedLayout { key_layout };

        let mut key_host = GLWESwitchingKey::<AlignedBuf, i64, Standard>::alloc_from_infos(&key_layout);
        for row in 0..dnum {
            for col in 0..2 {
                for limb in 0..key_limbs {
                    fill_small_poly(key_host.key.data_mut().at_mut(row, 0).at_mut(col, limb), base2k, &mut rng);
                }
            }
        }
        let mut key_ref = m_ref.glwe_switching_key_alloc_from_infos::<_, Standard>(&key_layout);
        let mut key_test = m_test.glwe_switching_key_alloc_from_infos::<_, Standard>(&key_layout);
        key_host.transfer_into(&mut key_ref);
        key_host.transfer_into(&mut key_test);

        let pt_layout = GLWEPlaintextLayout {
            n: Degree(n2 as u32),
            base2k: Base2K(base2k as u32),
            k: TorusPrecision(base2k as u32),
        };
        let mut w_int_host = alloc_host_scalar_znx(n2, 1);
        fill_small_poly(w_int_host.at_mut(0, 0), weight_bits, &mut rng);
        let mut w_pt_host = GLWEPlaintext::<AlignedBuf, i64, Standard>::alloc_from_infos(&pt_layout);
        let shift = base2k - encoded_k;
        for (dst, &src) in w_pt_host.data_mut().at_mut(0, 0).iter_mut().zip(w_int_host.at(0, 0)) {
            *dst = src << shift;
        }

        let mut w_int_ref = m_ref.scalar_znx_alloc::<Standard>(n2, 1);
        let mut w_int_test = m_test.scalar_znx_alloc::<Standard>(n2, 1);
        transfer_buf_into(w_int_host.data(), w_int_ref.data_mut());
        transfer_buf_into(w_int_host.data(), w_int_test.data_mut());
        let mut w_pt_ref = m_ref.glwe_plaintext_alloc_from_infos::<_, Standard>(&pt_layout);
        let mut w_pt_test = m_test.glwe_plaintext_alloc_from_infos::<_, Standard>(&pt_layout);
        w_pt_host.transfer_into(&mut w_pt_ref);
        w_pt_host.transfer_into(&mut w_pt_test);

        let mut prep_ref = m_ref.glwe_ci_weighted_embed_prepared_alloc(&embed_layout);
        let mut prep_test = m_test.glwe_ci_weighted_embed_prepared_alloc(&embed_layout);
        let mut s_ref = poisoned_scratch::<BRef>(m_ref.glwe_ci_weighted_embed_prepare_tmp_bytes(&key_layout));
        let mut s_test = poisoned_scratch::<BTest>(m_test.glwe_ci_weighted_embed_prepare_tmp_bytes(&key_layout));
        let w_int_ref_view =
            <ScalarZnx<BRef::OwnedBuf, i64, Standard> as ScalarZnxToBackendRef<BRef, Standard>>::to_backend_ref(&w_int_ref);
        let w_int_test_view =
            <ScalarZnx<BTest::OwnedBuf, i64, Standard> as ScalarZnxToBackendRef<BTest, Standard>>::to_backend_ref(&w_int_test);
        m_ref.glwe_ci_weighted_embed_prepare(
            &mut prep_ref,
            &key_ref.to_backend_ref(),
            &w_pt_ref,
            &w_int_ref_view,
            encoded_k,
            &mut s_ref.borrow(),
        );
        m_test.glwe_ci_weighted_embed_prepare(
            &mut prep_test,
            &key_test.to_backend_ref(),
            &w_pt_test,
            &w_int_test_view,
            encoded_k,
            &mut s_test.borrow(),
        );

        let a_layout = GLWELayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            k: TorusPrecision((a_limbs * base2k) as u32),
            rank: Rank(1),
        };
        let res_layout = GLWELayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            k: TorusPrecision((a_limbs * base2k) as u32),
            rank: Rank(1),
        };
        let mut a_host = GLWE::<AlignedBuf, i64, ConjugateInvariant>::alloc_from_infos(&a_layout);
        fill_canonical_glwe(&mut a_host, base2k, a_limbs * base2k - 2, &mut rng);
        let mut a_ref = m_ref.glwe_alloc_from_infos::<_, ConjugateInvariant>(&a_layout);
        let mut a_test = m_test.glwe_alloc_from_infos::<_, ConjugateInvariant>(&a_layout);
        a_ref.set_k(a_host.k());
        a_test.set_k(a_host.k());
        a_host.transfer_into(&mut a_ref);
        a_host.transfer_into(&mut a_test);

        let mut poison = GLWE::<AlignedBuf, i64, Standard>::alloc_from_infos(&res_layout);
        fill_canonical_glwe(&mut poison, base2k, a_limbs * base2k, &mut rng);
        let mut res_ref = m_ref.glwe_alloc_from_infos::<_, Standard>(&res_layout);
        let mut res_test = m_test.glwe_alloc_from_infos::<_, Standard>(&res_layout);
        poison.transfer_into(&mut res_ref);
        poison.transfer_into(&mut res_test);

        let mut s_ref = poisoned_scratch::<BRef>(m_ref.glwe_ci_weighted_embed_eval_tmp_bytes(&res_ref, &a_ref, &embed_layout));
        let mut s_test =
            poisoned_scratch::<BTest>(m_test.glwe_ci_weighted_embed_eval_tmp_bytes(&res_test, &a_test, &embed_layout));
        let rk = TorusPrecision(res_k_bits as u32);
        m_ref.glwe_ci_weighted_embed_eval(&mut res_ref, rk, &a_ref, &prep_ref, &mut s_ref.borrow());
        m_test.glwe_ci_weighted_embed_eval(&mut res_test, rk, &a_test, &prep_test, &mut s_test.borrow());
        let want = transfer_glwe_to_host::<BRef, Standard>(&res_ref);
        let have = transfer_glwe_to_host::<BTest, Standard>(&res_test);
        assert_glwe_eq!(
            want,
            have,
            "weighted CI embed parity failed (n={n}, base2k={base2k}, dnum={dnum}, dsize={dsize})"
        );
    }
}
