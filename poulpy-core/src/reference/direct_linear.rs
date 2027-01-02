//! Portable reference implementation of [`GLWEDirectLinear`](crate::api::GLWEDirectLinear).

use poulpy_hal::{
    api::{
        ScratchArenaTakeScalarZnx, ScratchArenaTakeSvpPPol, ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxDft, SvpApplyDft,
        SvpApplyDftTmpBytes, SvpApplyDftToDft, SvpPPolBytesOf, SvpPPolPrepare, VecZnxAutomorphism, VecZnxDftAddAssign,
        VecZnxDftApply, VecZnxDftBytesOf, VecZnxDftCopy, VecZnxDftZero, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes,
        VecZnxZero, VmpApplyDftToDftAdd, VmpApplyDftToDftAddTmpBytes, VmpPMatBytesOf, VmpPMatPrepare, VmpPMatPrepareTmpBytes,
    },
    layouts::{
        Backend, CyclotomicOrder, DataView, MatZnx, MatZnxBackendRef, Module, PrepareHint, ScalarZnx, ScalarZnxToBackendMut,
        ScalarZnxToBackendRef, ScratchArena, Standard, SvpPPol, SvpPPolToBackendMut, SvpPPolToBackendRef, VecZnxDftToBackendMut,
        VecZnxDftToBackendRef, VecZnxToBackendMut, VecZnxToBackendRef, VmpPMat, mat_znx_at_backend_ref_from_ref,
        scalar_znx_as_vec_znx_backend_mut_from_mut, scalar_znx_as_vec_znx_backend_ref_from_ref, vec_znx_backend_ref_from_ref,
    },
    source::Source,
};

use crate::{
    GLWEEncryptSk, GLWESecretPreparedFactory, GetDistribution, ScratchArenaTakeGLWEPlaintext, ScratchArenaTakeGLWESecretPrepared,
    layouts::{
        GLWEDirectLinearDiagonalsPrepared, GLWEDirectLinearStage, GLWEDirectLinearStageBackendRef, GLWEDirectLinearStageLayout,
        GLWEDirectLinearStagePrepared, GLWEInfos, GLWEPlaintextLayout, GLWESecretToBackendRef, GLWEToBackendMut,
        GLWEToBackendRef, LWEInfos, Rank, SetK, TorusPrecision, galois_at,
    },
};

/// Reference bodies of [`GLWEDirectLinearImpl`](crate::oep::GLWEDirectLinearImpl).
pub trait GLWEDirectLinearReference<BE: Backend> {
    fn glwe_direct_linear_stage_encrypt_sk_tmp_bytes_reference(&self, layout: &GLWEDirectLinearStageLayout) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn glwe_direct_linear_stage_encrypt_sk_reference<S>(
        &self,
        res: &mut GLWEDirectLinearStage<BE::OwnedBuf, BE::ZnxWord>,
        diagonals: &MatZnxBackendRef<'_, BE, Standard>,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S: GLWESecretToBackendRef<BE, Standard> + GetDistribution;

    fn glwe_direct_linear_stage_prepared_bytes_of_reference(&self, layout: &GLWEDirectLinearStageLayout) -> usize;

    fn glwe_direct_linear_stage_prepare_tmp_bytes_reference(&self, layout: &GLWEDirectLinearStageLayout) -> usize;

    fn glwe_direct_linear_stage_prepare_reference(
        &self,
        res: &mut GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE>,
        stage: &GLWEDirectLinearStageBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    );

    fn glwe_direct_linear_diagonals_prepared_bytes_of_reference(&self, n: usize, num_rows: usize) -> usize;

    fn glwe_direct_linear_diagonals_prepare_tmp_bytes_reference(&self, n: usize, num_rows: usize) -> usize;

    fn glwe_direct_linear_diagonals_prepare_reference(
        &self,
        res: &mut GLWEDirectLinearDiagonalsPrepared<BE::OwnedBuf, BE>,
        diagonals: &MatZnxBackendRef<'_, BE, Standard>,
        scratch: &mut ScratchArena<'_, BE>,
    );

    fn glwe_direct_linear_stage_eval_tmp_bytes_reference<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWEDirectLinearStageLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    #[allow(clippy::too_many_arguments)]
    fn glwe_direct_linear_stage_eval_reference<R, A>(
        &self,
        res: &mut R,
        res_k: TorusPrecision,
        a: &A,
        diagonals: &GLWEDirectLinearDiagonalsPrepared<BE::OwnedBuf, BE>,
        stage: &GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Standard> + GLWEInfos + SetK,
        A: GLWEToBackendRef<BE, Standard> + GLWEInfos;
}

impl<BE: Backend> GLWEDirectLinearReference<BE> for Module<BE>
where
    Module<BE>: CyclotomicOrder
        + GLWEEncryptSk<BE, Standard>
        + GLWESecretPreparedFactory<BE, Standard>
        + SvpPPolBytesOf
        + SvpPPolPrepare<BE, Standard>
        + SvpApplyDftTmpBytes
        + SvpApplyDft<BE, Standard>
        + SvpApplyDftToDft<BE, Standard>
        + VmpPMatBytesOf
        + VmpPMatPrepareTmpBytes
        + VmpPMatPrepare<BE, Standard>
        + VmpApplyDftToDftAddTmpBytes
        + VmpApplyDftToDftAdd<BE, Standard>
        + VecZnxAutomorphism<BE, Standard>
        + VecZnxZero<BE, Standard>
        + VecZnxDftBytesOf
        + VecZnxDftApply<BE, Standard>
        + VecZnxDftCopy<BE, Standard>
        + VecZnxDftZero<BE, Standard>
        + VecZnxDftAddAssign<BE, Standard>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxIdftNormalize<BE, Standard>,
{
    fn glwe_direct_linear_stage_encrypt_sk_tmp_bytes_reference(&self, layout: &GLWEDirectLinearStageLayout) -> usize {
        let n = layout.n.as_usize();
        let k = layout.key_limbs;
        let row_layout = layout.row_layout();
        let sk_prep = BE::scratch_aligned(self.glwe_secret_prepared_bytes_of(layout.rank));
        let sk_rot = BE::scratch_aligned(BE::scalar_znx_bytes_of(n, 1));
        let sk_svp = BE::scratch_aligned(self.svp_ppol_bytes_of(n, 1, PrepareHint::OneShot));
        let prod_1 = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n, 1, 1));
        let msg_pt = BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, k));
        let work = self
            .svp_apply_dft_tmp_bytes(1)
            .max(self.vec_znx_idft_normalize_tmp_bytes(k, 1))
            .max(self.glwe_encrypt_sk_tmp_bytes(&row_layout));
        sk_prep + sk_rot + sk_svp + prod_1 + msg_pt + work
    }

    fn glwe_direct_linear_stage_encrypt_sk_reference<S>(
        &self,
        res: &mut GLWEDirectLinearStage<BE::OwnedBuf, BE::ZnxWord>,
        diagonals: &MatZnxBackendRef<'_, BE, Standard>,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S: GLWESecretToBackendRef<BE, Standard> + GetDistribution,
    {
        let sk_ref = sk.to_backend_ref();
        let layout = res.layout().clone();
        let n = layout.n.as_usize();
        let base2k = layout.base2k.as_usize();
        let l = layout.input_limbs;
        let k = layout.key_limbs;
        let rows = layout.num_rows();
        assert_eq!(layout.rank, Rank(1), "direct linear stage currently requires rank 1");
        assert_eq!(sk_ref.n(), layout.n);
        assert_eq!(sk_ref.rank(), Rank(1));
        assert_eq!(diagonals.n(), n);
        assert_eq!(diagonals.rows(), rows);
        assert_eq!(diagonals.cols_in(), 1);
        assert_eq!(diagonals.cols_out(), 1);
        assert_eq!(diagonals.size(), 1);
        assert!(
            scratch.available() >= self.glwe_direct_linear_stage_encrypt_sk_tmp_bytes_reference(&layout),
            "glwe_direct_linear_stage_encrypt_sk: insufficient scratch"
        );

        let order = 2 * n as i64;
        let msg_layout = GLWEPlaintextLayout {
            n: layout.n,
            base2k: layout.base2k,
            k: TorusPrecision((k * base2k) as u32),
        };
        scratch.scope(|scratch| {
            let (mut sk_prep, scratch) = scratch.take_glwe_secret_prepared_scratch(layout.n, layout.rank);
            self.glwe_secret_prepare(&mut sk_prep, sk);
            let (mut sk_rot, scratch) = scratch.take_scalar_znx_scratch::<Standard>(n, 1);
            let (mut sk_svp, scratch) = scratch.take_svp_ppol_scratch::<Standard>(n, 1, PrepareHint::OneShot);
            let (mut prod_1, scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n, 1, 1);
            let (mut msg_pt, mut scratch) = scratch.take_glwe_plaintext_scratch::<_, Standard>(&msg_layout);
            let res_offset = -(((l - 1) * base2k) as i64);

            for (r, &g) in layout.galois_elements.iter().enumerate() {
                let p = galois_at(g, order);
                {
                    let sk_vec = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Standard>(sk_ref.data());
                    let mut sk_rot_mut = sk_rot.to_backend_mut();
                    let mut rot_vec = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(&mut sk_rot_mut);
                    self.vec_znx_automorphism(p, &mut rot_vec, 0, &sk_vec, 0);
                }
                self.svp_ppol_prepare(&mut sk_svp.to_backend_mut(), 0, &sk_rot.to_backend_ref(), 0);
                let diag_r = mat_znx_at_backend_ref_from_ref::<BE, Standard>(diagonals, r, 0);

                self.svp_apply_dft(
                    &mut prod_1.to_backend_mut(),
                    0,
                    &sk_svp.to_backend_ref(),
                    0,
                    &diag_r,
                    0,
                    &mut scratch.borrow(),
                );
                self.vec_znx_zero(msg_pt.to_backend_mut().data_mut(), 0);
                self.vec_znx_idft_normalize(
                    msg_pt.to_backend_mut().data_mut(),
                    base2k,
                    l * base2k,
                    res_offset,
                    0,
                    &mut prod_1.to_backend_mut(),
                    0,
                    base2k,
                    None,
                    None,
                    &mut scratch.borrow(),
                );
                let mut row_val = res.at_backend_mut::<BE>(r);
                let mut row_ct = &mut row_val;
                self.glwe_encrypt_sk(&mut row_ct, &msg_pt, &sk_prep, source_xe, source_xa, &mut scratch.borrow());
            }
        });
    }

    fn glwe_direct_linear_stage_prepared_bytes_of_reference(&self, layout: &GLWEDirectLinearStageLayout) -> usize {
        let row_bytes = self.vmp_pmat_bytes_of(
            layout.n.as_usize(),
            1,
            1,
            layout.rank.as_usize() + 1,
            layout.key_limbs,
            PrepareHint::Reuse,
        );
        layout
            .num_rows()
            .checked_mul(row_bytes)
            .expect("glwe_direct_linear_stage_prepared_bytes_of overflow")
    }

    fn glwe_direct_linear_stage_prepare_tmp_bytes_reference(&self, layout: &GLWEDirectLinearStageLayout) -> usize {
        self.vmp_pmat_prepare_tmp_bytes(1, 1, layout.rank.as_usize() + 1, layout.key_limbs)
    }

    fn glwe_direct_linear_stage_prepare_reference(
        &self,
        res: &mut GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE>,
        stage: &GLWEDirectLinearStageBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        assert_eq!(res.layout(), stage.layout());
        let layout = res.layout().clone();
        let n = layout.n.as_usize();
        let cols_out = layout.rank.as_usize() + 1;
        let k = layout.key_limbs;
        let rows = layout.num_rows();
        let row_pmat_bytes = self.vmp_pmat_bytes_of(n, 1, 1, cols_out, k, PrepareHint::Reuse);
        let row_mat_bytes = BE::vec_znx_bytes_of(n, cols_out, k);
        assert!(
            scratch.available() >= self.glwe_direct_linear_stage_prepare_tmp_bytes_reference(&layout),
            "glwe_direct_linear_stage_prepare: insufficient scratch"
        );
        for r in 0..rows {
            let src_row = MatZnx::<BE::BufRef<'_>, BE::ZnxWord, Standard>::from_data(
                BE::region_ref(stage.data().data(), r * row_mat_bytes, row_mat_bytes),
                n,
                1,
                1,
                cols_out,
                k,
            );
            let mut dst_row = VmpPMat::<BE::BufMut<'_>, BE::DftWord, BE, Standard>::from_data(
                BE::region_mut(res.data_mut(), r * row_pmat_bytes, row_pmat_bytes),
                n,
                1,
                1,
                cols_out,
                k,
                PrepareHint::Reuse,
            );
            self.vmp_pmat_prepare(&mut dst_row, &src_row, scratch);
        }
    }

    fn glwe_direct_linear_diagonals_prepared_bytes_of_reference(&self, n: usize, num_rows: usize) -> usize {
        self.svp_ppol_bytes_of(n, num_rows, PrepareHint::Reuse)
    }

    fn glwe_direct_linear_diagonals_prepare_tmp_bytes_reference(&self, _n: usize, _num_rows: usize) -> usize {
        0
    }

    fn glwe_direct_linear_diagonals_prepare_reference(
        &self,
        res: &mut GLWEDirectLinearDiagonalsPrepared<BE::OwnedBuf, BE>,
        diagonals: &MatZnxBackendRef<'_, BE, Standard>,
        _scratch: &mut ScratchArena<'_, BE>,
    ) {
        let n = res.n().as_usize();
        let rows = res.num_rows();
        assert_eq!(diagonals.n(), n);
        assert_eq!(diagonals.rows(), rows);
        assert_eq!(diagonals.cols_in(), 1);
        assert_eq!(diagonals.cols_out(), 1);
        assert_eq!(diagonals.size(), 1);
        let row_bytes = BE::scalar_znx_bytes_of(n, 1);
        let mut svp = SvpPPol::<BE::BufMut<'_>, BE::DftWord, BE, Standard>::from_data(
            BE::view_mut(res.data_mut()),
            n,
            rows,
            PrepareHint::Reuse,
        );
        for r in 0..rows {
            let scalar = ScalarZnx::<BE::BufRef<'_>, BE::ZnxWord, Standard>::from_data(
                BE::region_ref(diagonals.data(), r * row_bytes, row_bytes),
                n,
                1,
            );
            self.svp_ppol_prepare(&mut svp, r, &scalar, 0);
        }
    }

    fn glwe_direct_linear_stage_eval_tmp_bytes_reference<R, A>(
        &self,
        res_infos: &R,
        _a_infos: &A,
        layout: &GLWEDirectLinearStageLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        let n = layout.n.as_usize();
        let l = layout.input_limbs;
        let k = layout.key_limbs;
        let cols_out = layout.rank.as_usize() + 1;
        let acc = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n, cols_out, k));
        let rot = BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, l));
        let rot_dft = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n, 1, l));
        let body_tmp = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n, 1, l));
        let limb_1 = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n, 1, 1));
        let work = self
            .vmp_apply_dft_to_dft_add_tmp_bytes(k, 1, 1, 1, cols_out, k)
            .max(self.vec_znx_idft_normalize_tmp_bytes(res_infos.max_size(), k));
        acc + rot + rot_dft + body_tmp + limb_1 + work
    }

    fn glwe_direct_linear_stage_eval_reference<R, A>(
        &self,
        res: &mut R,
        res_k: TorusPrecision,
        a: &A,
        diagonals: &GLWEDirectLinearDiagonalsPrepared<BE::OwnedBuf, BE>,
        stage: &GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Standard> + GLWEInfos + SetK,
        A: GLWEToBackendRef<BE, Standard> + GLWEInfos,
    {
        let layout = stage.layout();
        let n = layout.n.as_usize();
        let base2k = layout.base2k.as_usize();
        let l = layout.input_limbs;
        let k = layout.key_limbs;
        let rows = layout.num_rows();
        let cols_out = layout.rank.as_usize() + 1;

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
        assert!(
            a.to_backend_ref().is_canonical(),
            "direct linear stage input must be canonical"
        );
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
            scratch.available() >= self.glwe_direct_linear_stage_eval_tmp_bytes_reference(res, a, layout),
            "glwe_direct_linear_stage_eval: insufficient scratch"
        );

        let order = 2 * n as i64;
        let row_pmat_bytes = self.vmp_pmat_bytes_of(n, 1, 1, cols_out, k, PrepareHint::Reuse);
        let diag_svp = SvpPPol::<BE::BufRef<'_>, BE::DftWord, BE, Standard>::from_data(
            BE::view(diagonals.data()),
            n,
            rows,
            PrepareHint::Reuse,
        );
        let a_ref = a.to_backend_ref();
        let a_data = a_ref.data();

        scratch.scope(|scratch| {
            let (mut acc, scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n, cols_out, k);
            let (mut rot, scratch) = scratch.take_vec_znx_scratch::<Standard>(n, 1, l);
            let (mut rot_dft, scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n, 1, l);
            let (mut body_tmp, scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n, 1, l);
            let (mut limb_1, mut scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n, 1, 1);

            for c in 0..cols_out {
                self.vec_znx_dft_zero(&mut acc.to_backend_mut(), c);
            }

            for (r, &g) in layout.galois_elements.iter().enumerate() {
                let p = galois_at(g, order);
                // Body: `acc[0][0..a_size] += D_r * phi_p(b[0..a_size])`.
                self.vec_znx_zero(&mut rot.to_backend_mut(), 0);
                if a_size > 0 {
                    let a_active = vec_znx_backend_ref_from_ref::<BE, Standard>(a_data).window_limbs(0, 1, a_size);
                    let mut rot_active = rot.to_backend_mut().window_limbs(0, 1, a_size);
                    self.vec_znx_automorphism(p, &mut rot_active, 0, &a_active, 0);
                }
                self.vec_znx_dft_apply(1, 0, &mut rot_dft.to_backend_mut(), 0, &rot.to_backend_ref(), 0);
                self.svp_apply_dft_to_dft(&mut body_tmp.to_backend_mut(), 0, &diag_svp, r, &rot_dft.to_backend_ref(), 0);
                self.vec_znx_dft_add_assign(&mut acc.to_backend_mut(), 0, &body_tmp.to_backend_ref(), 0);

                // Mask: `acc[c][h] += sum_{di=0..L} phi_p(a_{L - 1 - di}) * row_r[c][h + di]`.
                self.vec_znx_zero(&mut rot.to_backend_mut(), 0);
                if a_size > 0 {
                    let a_active = vec_znx_backend_ref_from_ref::<BE, Standard>(a_data).window_limbs(0, 1, a_size);
                    let mut rot_active = rot.to_backend_mut().window_limbs(0, 1, a_size);
                    self.vec_znx_automorphism(p, &mut rot_active, 0, &a_active, 1);
                }
                self.vec_znx_dft_apply(1, 0, &mut rot_dft.to_backend_mut(), 0, &rot.to_backend_ref(), 0);

                let row_pmat = VmpPMat::<BE::BufRef<'_>, BE::DftWord, BE, Standard>::from_data(
                    BE::region(stage.data(), r * row_pmat_bytes, row_pmat_bytes),
                    n,
                    1,
                    1,
                    cols_out,
                    k,
                    PrepareHint::Reuse,
                );
                for di in 0..l {
                    let j = l - 1 - di;
                    if j >= a_size {
                        continue;
                    }
                    self.vec_znx_dft_copy(l, j, &mut limb_1.to_backend_mut(), 0, &rot_dft.to_backend_ref(), 0);
                    self.vmp_apply_dft_to_dft_add(
                        &mut acc.to_backend_mut(),
                        &limb_1.to_backend_ref(),
                        &row_pmat,
                        di,
                        &mut scratch.borrow(),
                    );
                }
            }

            res.set_k(res_k);
            {
                let mut res_mut = res.to_backend_mut();
                for c in 0..cols_out {
                    self.vec_znx_idft_normalize(
                        res_mut.data_mut(),
                        base2k,
                        res_k.as_usize(),
                        0,
                        c,
                        &mut acc.to_backend_mut(),
                        c,
                        base2k,
                        None,
                        None,
                        &mut scratch.borrow(),
                    );
                }
            }
            res.set_canonical(true);
            res.set_noise(None);
        });
    }
}
