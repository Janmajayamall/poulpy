//! Portable reference implementation of [`GLWECIWeightedConversion`](crate::api::GLWECIWeightedConversion).

use poulpy_hal::{
    api::{
        ModuleN, ScratchArenaTakeMatZnx, ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxDft, SvpApplyDft, SvpApplyDftTmpBytes,
        SvpPPolBytesOf, SvpPPolPrepare, VecZnxAutomorphism, VecZnxCIEmbed, VecZnxCITrace, VecZnxCopy, VecZnxDftAddAssign,
        VecZnxDftApply, VecZnxDftBytesOf, VecZnxDftCopy, VecZnxDftZero, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes,
        VecZnxNormalize, VecZnxNormalizeTmpBytes, VecZnxSwitchRing, VmpApplyDftToDftAdd, VmpApplyDftToDftAddTmpBytes,
        VmpPMatBytesOf, VmpPMatPrepare, VmpPMatPrepareTmpBytes,
    },
    layouts::{
        Backend, ConjugateInvariant, CyclotomicOrder, MatZnxToBackendMut, MatZnxToBackendRef, Module, PrepareHint,
        ScalarZnxBackendRef, ScratchArena, Standard, SvpPPol, VecZnxDftReborrowBackendRef, VecZnxDftToBackendMut,
        VecZnxDftToBackendRef, VecZnxToBackendMut, VecZnxToBackendRef, VmpPMat, mat_znx_at_backend_mut_from_mut,
        vec_znx_backend_ref_from_ref,
    },
};

use crate::{
    GLWEMulPlain, ScratchArenaTakeGLWE,
    layouts::{
        GGLWEBackendRef, GGLWEInfos, GLWECIWeightedEmbedLayout, GLWECIWeightedEmbedPrepared, GLWECIWeightedTraceLayout,
        GLWECIWeightedTracePrepared, GLWEInfos, GLWELayout, GLWESwitchingKeyLayout, GLWEToBackendMut, GLWEToBackendRef,
        IntPolyInfos, LWEInfos, Rank, SetK, TorusPrecision, ci_weighted_acc_limbs, digits_aligned, galois_at,
        gglwe_at_backend_ref_from_ref,
    },
};

/// Reference bodies of [`GLWECIWeightedConversionImpl`](crate::oep::GLWECIWeightedConversionImpl).
pub trait GLWECIWeightedConversionReference<BE: Backend> {
    fn glwe_ci_weighted_trace_prepared_bytes_of_reference(&self, layout: &GLWECIWeightedTraceLayout) -> (usize, usize);

    fn glwe_ci_weighted_trace_prepare_term_tmp_bytes_reference(&self, key_layout: &GLWESwitchingKeyLayout) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn glwe_ci_weighted_trace_prepare_term_reference<P>(
        &self,
        res: &mut GLWECIWeightedTracePrepared<BE::OwnedBuf, BE>,
        term: usize,
        key: &GGLWEBackendRef<'_, BE, Standard>,
        weight_pt: &P,
        weight_int: &ScalarZnxBackendRef<'_, BE, Standard>,
        encoded_k: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        P: GLWEToBackendRef<BE, Standard> + IntPolyInfos + GLWEInfos;

    fn glwe_ci_weighted_trace_eval_tmp_bytes_reference<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWECIWeightedTraceLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    fn glwe_ci_weighted_trace_eval_reference<R, A>(
        &self,
        res: &mut R,
        res_k: TorusPrecision,
        a: &A,
        prep: &GLWECIWeightedTracePrepared<BE::OwnedBuf, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, ConjugateInvariant> + GLWEInfos + SetK,
        A: GLWEToBackendRef<BE, Standard> + GLWEInfos;

    fn glwe_ci_weighted_embed_prepared_bytes_of_reference(&self, layout: &GLWECIWeightedEmbedLayout) -> (usize, usize);

    fn glwe_ci_weighted_embed_prepare_tmp_bytes_reference(&self, key_layout: &GLWESwitchingKeyLayout) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn glwe_ci_weighted_embed_prepare_reference<P>(
        &self,
        res: &mut GLWECIWeightedEmbedPrepared<BE::OwnedBuf, BE>,
        key: &GGLWEBackendRef<'_, BE, Standard>,
        weight_pt: &P,
        weight_int: &ScalarZnxBackendRef<'_, BE, Standard>,
        encoded_k: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        P: GLWEToBackendRef<BE, Standard> + IntPolyInfos + GLWEInfos;

    fn glwe_ci_weighted_embed_eval_tmp_bytes_reference<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWECIWeightedEmbedLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    fn glwe_ci_weighted_embed_eval_reference<R, A>(
        &self,
        res: &mut R,
        res_k: TorusPrecision,
        a: &A,
        prep: &GLWECIWeightedEmbedPrepared<BE::OwnedBuf, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Standard> + GLWEInfos + SetK,
        A: GLWEToBackendRef<BE, ConjugateInvariant> + GLWEInfos;
}

fn prepare_weighted_key_pmat<BE: Backend, P>(
    module: &Module<BE>,
    key_layout: &GLWESwitchingKeyLayout,
    dst_pmat_buf: BE::BufMut<'_>,
    key: &GGLWEBackendRef<'_, BE, Standard>,
    weight_pt: &P,
    encoded_k: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    P: GLWEToBackendRef<BE, Standard> + IntPolyInfos + GLWEInfos,
    Module<BE>: GLWEMulPlain<BE, Standard> + VecZnxCopy<BE, Standard> + VmpPMatPrepare<BE, Standard>,
{
    let n2 = key_layout.n().as_usize();
    let dnum = key_layout.dnum().as_usize();
    let limbs = key_layout.size();
    let row_layout = GLWELayout {
        n: key_layout.n(),
        base2k: key_layout.base2k(),
        k: key_layout.k(),
        rank: Rank(1),
    };
    scratch.scope(|scratch| {
        let (mut mat, scratch) = scratch.take_mat_znx_scratch::<Standard>(n2, dnum, 1, 2, limbs);
        let (mut weighted_row, mut scratch) = scratch.take_glwe_scratch::<_, Standard>(&row_layout);
        for row in 0..dnum {
            let src_row = gglwe_at_backend_ref_from_ref::<BE, Standard>(key, row, 0);
            let src_row_ref = &src_row;
            module.glwe_mul_plain(encoded_k, &mut weighted_row, &src_row_ref, weight_pt, &mut scratch.borrow());
            let mut mat_mut = mat.to_backend_mut();
            let mut dst_row = mat_znx_at_backend_mut_from_mut::<BE, Standard>(&mut mat_mut, row, 0);
            let src_ref = weighted_row.to_backend_ref();
            for c in 0..2 {
                module.vec_znx_copy(&mut dst_row, c, src_ref.data(), c);
            }
        }
        let mut pmat = VmpPMat::<BE::BufMut<'_>, BE::DftWord, BE, Standard>::from_data(
            dst_pmat_buf,
            n2,
            dnum,
            1,
            2,
            limbs,
            PrepareHint::Reuse,
        );
        module.vmp_pmat_prepare(&mut pmat, &mat.to_backend_ref(), &mut scratch.borrow());
    });
}

fn prepare_weighted_tmp_bytes<BE: Backend>(module: &Module<BE>, key_layout: &GLWESwitchingKeyLayout) -> usize
where
    Module<BE>: GLWEMulPlain<BE, Standard> + VmpPMatPrepareTmpBytes,
{
    let n2 = key_layout.n().as_usize();
    let dnum = key_layout.dnum().as_usize();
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
    let mat = BE::scratch_aligned(BE::mat_znx_bytes_of(n2, dnum, 1, 2, limbs));
    let row = BE::scratch_aligned(BE::vec_znx_bytes_of(n2, 2, limbs));
    let work = module
        .glwe_mul_plain_tmp_bytes(&row_layout, &row_layout, &pt_layout)
        .max(module.vmp_pmat_prepare_tmp_bytes(dnum, 1, 2, limbs));
    mat + row + work
}

impl<BE: Backend> GLWECIWeightedConversionReference<BE> for Module<BE>
where
    Module<BE>: ModuleN
        + CyclotomicOrder
        + GLWEMulPlain<BE, Standard>
        + SvpPPolBytesOf
        + SvpPPolPrepare<BE, Standard>
        + SvpApplyDftTmpBytes
        + SvpApplyDft<BE, Standard>
        + VmpPMatBytesOf
        + VmpPMatPrepareTmpBytes
        + VmpPMatPrepare<BE, Standard>
        + VmpApplyDftToDftAddTmpBytes
        + VmpApplyDftToDftAdd<BE, Standard>
        + VecZnxAutomorphism<BE, Standard>
        + VecZnxCopy<BE, Standard>
        + VecZnxSwitchRing<BE, Standard>
        + VecZnxCIEmbed<BE>
        + VecZnxCITrace<BE>
        + VecZnxNormalizeTmpBytes
        + VecZnxNormalize<BE, Standard>
        + VecZnxNormalize<BE, ConjugateInvariant>
        + VecZnxDftBytesOf
        + VecZnxDftApply<BE, Standard>
        + VecZnxDftCopy<BE, Standard>
        + VecZnxDftZero<BE, Standard>
        + VecZnxDftAddAssign<BE, Standard>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxIdftNormalize<BE, Standard>,
{
    fn glwe_ci_weighted_trace_prepared_bytes_of_reference(&self, layout: &GLWECIWeightedTraceLayout) -> (usize, usize) {
        let kl = &layout.key_layout;
        let term_bytes = self.vmp_pmat_bytes_of(kl.n().as_usize(), kl.dnum().as_usize(), 1, 2, kl.size(), PrepareHint::Reuse);
        let mat_bytes = layout
            .num_terms()
            .checked_mul(term_bytes)
            .expect("glwe_ci_weighted_trace_prepared_bytes_of overflow");
        let body_bytes = self.svp_ppol_bytes_of(kl.n().as_usize(), layout.num_terms(), PrepareHint::Reuse);
        (mat_bytes, body_bytes)
    }

    fn glwe_ci_weighted_trace_prepare_term_tmp_bytes_reference(&self, key_layout: &GLWESwitchingKeyLayout) -> usize {
        prepare_weighted_tmp_bytes(self, key_layout)
    }

    fn glwe_ci_weighted_trace_prepare_term_reference<P>(
        &self,
        res: &mut GLWECIWeightedTracePrepared<BE::OwnedBuf, BE>,
        term: usize,
        key: &GGLWEBackendRef<'_, BE, Standard>,
        weight_pt: &P,
        weight_int: &ScalarZnxBackendRef<'_, BE, Standard>,
        encoded_k: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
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
            scratch.available() >= self.glwe_ci_weighted_trace_prepare_term_tmp_bytes_reference(&kl),
            "glwe_ci_weighted_trace_prepare_term: insufficient scratch"
        );

        let n2 = kl.n().as_usize();
        let term_bytes = self.vmp_pmat_bytes_of(n2, kl.dnum().as_usize(), 1, 2, kl.size(), PrepareHint::Reuse);
        prepare_weighted_key_pmat(
            self,
            &kl,
            BE::region_mut(res.matrix_data_mut(), term * term_bytes, term_bytes),
            key,
            weight_pt,
            encoded_k,
            scratch,
        );
        let mut svp = SvpPPol::<BE::BufMut<'_>, BE::DftWord, BE, Standard>::from_data(
            BE::view_mut(res.body_data_mut()),
            n2,
            num_terms,
            PrepareHint::Reuse,
        );
        self.svp_ppol_prepare(&mut svp, term, weight_int, 0);
    }

    fn glwe_ci_weighted_trace_eval_tmp_bytes_reference<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWECIWeightedTraceLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        let kl = &layout.key_layout;
        let n2 = kl.n().as_usize();
        let n = n2 / 2;
        let a_size = a_infos.max_size();
        let dnum = kl.dnum().as_usize();
        let dsize = kl.dsize().as_usize();
        let out_limbs = ci_weighted_acc_limbs(a_size, res_infos.max_k().as_usize(), kl).max(a_size + 1);
        let acc = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n2, 2, out_limbs));
        let a_rot = BE::scratch_aligned(BE::vec_znx_bytes_of(n, 2, a_size));
        let a_2n = BE::scratch_aligned(BE::vec_znx_bytes_of(n2, 2, a_size));
        let body_dft = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n2, 1, a_size));
        let mask_dft = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n2, 1, a_size));
        let digit = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n2, 1, dnum));
        let tmp_2n = BE::scratch_aligned(BE::vec_znx_bytes_of(n2, 2, out_limbs));
        let tr_n = BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, out_limbs));
        let work = self
            .svp_apply_dft_tmp_bytes(a_size)
            .max(self.vmp_apply_dft_to_dft_add_tmp_bytes(out_limbs, dnum, dnum, 1, 2, kl.size()))
            .max(self.vec_znx_idft_normalize_tmp_bytes(out_limbs, out_limbs))
            .max(VecZnxNormalizeTmpBytes::vec_znx_normalize_tmp_bytes(self));
        let _ = dsize;
        acc + (a_rot + a_2n + body_dft + mask_dft + digit).max(tmp_2n + tr_n) + work
    }

    fn glwe_ci_weighted_trace_eval_reference<R, A>(
        &self,
        res: &mut R,
        res_k: TorusPrecision,
        a: &A,
        prep: &GLWECIWeightedTracePrepared<BE::OwnedBuf, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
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
        let num_terms = layout.num_terms();
        let a_size = a.k().as_usize().div_ceil(base2k);
        let out_limbs = ci_weighted_acc_limbs(a_size, res_k.as_usize(), kl);

        assert!(num_terms > 0);
        assert_eq!(a.n().as_usize(), n);
        assert_eq!(res.n().as_usize(), n);
        assert_eq!(a.base2k(), kl.base2k());
        assert_eq!(res.base2k(), kl.base2k());
        assert_eq!(a.rank(), Rank(1));
        assert_eq!(res.rank(), Rank(1));
        assert!(a.to_backend_ref().is_canonical(), "weighted CI trace input must be canonical");
        assert!(a_size > 0 && a_size <= dnum * dsize);
        assert!(res_k.as_usize() > 0 && res_k.as_usize() <= res.max_k().as_usize());
        assert!(out_limbs + dsize - 1 <= kl.size());
        assert!(
            scratch.available() >= self.glwe_ci_weighted_trace_eval_tmp_bytes_reference(res, a, layout),
            "glwe_ci_weighted_trace_eval: insufficient scratch"
        );

        let order = 2 * n as i64;
        let term_bytes = self.vmp_pmat_bytes_of(n2, dnum, 1, 2, kl.size(), PrepareHint::Reuse);
        let body_svp = SvpPPol::<BE::BufRef<'_>, BE::DftWord, BE, Standard>::from_data(
            BE::view(prep.body_data()),
            n2,
            num_terms,
            PrepareHint::Reuse,
        );
        let a_ref = a.to_backend_ref();
        let a_active = vec_znx_backend_ref_from_ref::<BE, Standard>(a_ref.data()).window_limbs(0, 1, a_size);

        scratch.scope(|scratch| {
            let (mut acc, mut scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n2, 2, out_limbs);
            self.vec_znx_dft_zero(&mut acc.to_backend_mut(), 0);
            self.vec_znx_dft_zero(&mut acc.to_backend_mut(), 1);

            scratch.scope(|scratch| {
                let (mut a_rot, scratch) = scratch.take_vec_znx_scratch::<Standard>(n, 2, a_size);
                let (mut a_2n, scratch) = scratch.take_vec_znx_scratch::<Standard>(n2, 2, a_size);
                let (mut body_dft, scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n2, 1, a_size);
                let (mut mask_dft, scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n2, 1, a_size);
                let (mut digit, mut scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n2, 1, dnum);

                for (term, &g) in layout.galois_elements.iter().enumerate() {
                    let p = galois_at(g, order);
                    for c in 0..2 {
                        self.vec_znx_automorphism(p, &mut a_rot.to_backend_mut(), c, &a_active, c);
                        self.vec_znx_switch_ring(&mut a_2n.to_backend_mut(), c, &a_rot.to_backend_ref(), c);
                    }
                    self.svp_apply_dft(
                        &mut body_dft.to_backend_mut(),
                        0,
                        &body_svp,
                        term,
                        &a_2n.to_backend_ref(),
                        0,
                        &mut scratch.borrow(),
                    );
                    self.vec_znx_dft_add_assign(&mut acc.to_backend_mut(), 0, &body_dft.to_backend_ref(), 0);

                    self.vec_znx_dft_apply(1, 0, &mut mask_dft.to_backend_mut(), 0, &a_2n.to_backend_ref(), 1);
                    let pmat = VmpPMat::<BE::BufRef<'_>, BE::DftWord, BE, Standard>::from_data(
                        BE::region(prep.matrix_data(), term * term_bytes, term_bytes),
                        n2,
                        dnum,
                        1,
                        2,
                        kl.size(),
                        PrepareHint::Reuse,
                    );
                    for di in 0..dsize {
                        let digit_size = ((a_size + di) / dsize).min(dnum);
                        if digit_size == 0 {
                            continue;
                        }
                        let mut digit_mut = digit.to_backend_mut();
                        let mut digit_view = digit_mut.with_size_mut(digit_size);
                        self.vec_znx_dft_copy(dsize, dsize - 1 - di, &mut digit_view, 0, &mask_dft.to_backend_ref(), 0);
                        let digit_ref = digit_view.reborrow_backend_ref();
                        self.vmp_apply_dft_to_dft_add(&mut acc.to_backend_mut(), &digit_ref, &pmat, di, &mut scratch.borrow());
                    }
                }
            });

            // Exact lossless carry propagation at degree 2N (`res_k = out_limbs * base2k`), then
            // exact CI trace and single ties-to-even normalization at `res_k` bits.
            let (mut tmp_2n, scratch) = scratch.take_vec_znx_scratch::<Standard>(n2, 2, out_limbs);
            let (mut tr_n, mut scratch) = scratch.take_vec_znx_scratch::<ConjugateInvariant>(n, 1, out_limbs);
            res.set_k(res_k);
            {
                let mut res_mut = res.to_backend_mut();
                for c in 0..2 {
                    self.vec_znx_idft_normalize(
                        &mut tmp_2n.to_backend_mut(),
                        base2k,
                        out_limbs * base2k,
                        0,
                        c,
                        &mut acc.to_backend_mut(),
                        c,
                        base2k,
                        None,
                        None,
                        &mut scratch.borrow(),
                    );
                    self.vec_znx_ci_trace(&mut tr_n.to_backend_mut(), 0, &tmp_2n.to_backend_ref(), c);
                    self.vec_znx_normalize(
                        res_mut.data_mut(),
                        base2k,
                        res_k.as_usize(),
                        0,
                        c,
                        &tr_n.to_backend_ref(),
                        base2k,
                        0,
                        &mut scratch.borrow(),
                    );
                }
            }
            res.set_canonical(true);
            res.set_noise(None);
        });
    }

    fn glwe_ci_weighted_embed_prepared_bytes_of_reference(&self, layout: &GLWECIWeightedEmbedLayout) -> (usize, usize) {
        let kl = &layout.key_layout;
        let mat_bytes = self.vmp_pmat_bytes_of(kl.n().as_usize(), kl.dnum().as_usize(), 1, 2, kl.size(), PrepareHint::Reuse);
        let body_bytes = self.svp_ppol_bytes_of(kl.n().as_usize(), 1, PrepareHint::Reuse);
        (mat_bytes, body_bytes)
    }

    fn glwe_ci_weighted_embed_prepare_tmp_bytes_reference(&self, key_layout: &GLWESwitchingKeyLayout) -> usize {
        prepare_weighted_tmp_bytes(self, key_layout)
    }

    fn glwe_ci_weighted_embed_prepare_reference<P>(
        &self,
        res: &mut GLWECIWeightedEmbedPrepared<BE::OwnedBuf, BE>,
        key: &GGLWEBackendRef<'_, BE, Standard>,
        weight_pt: &P,
        weight_int: &ScalarZnxBackendRef<'_, BE, Standard>,
        encoded_k: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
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
            scratch.available() >= self.glwe_ci_weighted_embed_prepare_tmp_bytes_reference(&kl),
            "glwe_ci_weighted_embed_prepare: insufficient scratch"
        );

        let n2 = kl.n().as_usize();
        prepare_weighted_key_pmat(
            self,
            &kl,
            BE::view_mut(res.matrix_data_mut()),
            key,
            weight_pt,
            encoded_k,
            scratch,
        );
        let mut svp = SvpPPol::<BE::BufMut<'_>, BE::DftWord, BE, Standard>::from_data(
            BE::view_mut(res.body_data_mut()),
            n2,
            1,
            PrepareHint::Reuse,
        );
        self.svp_ppol_prepare(&mut svp, 0, weight_int, 0);
    }

    fn glwe_ci_weighted_embed_eval_tmp_bytes_reference<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWECIWeightedEmbedLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        let kl = &layout.key_layout;
        let n2 = kl.n().as_usize();
        let n = n2 / 2;
        let a_size = a_infos.max_size();
        let dnum = kl.dnum().as_usize();
        let out_limbs = ci_weighted_acc_limbs(a_size, res_infos.max_k().as_usize(), kl).max(a_size + 1);
        let acc = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n2, 2, out_limbs));
        let a_2n = BE::scratch_aligned(BE::vec_znx_bytes_of(n2, 2, a_size));
        let mask_dft = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n2, 1, a_size));
        let digit = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n2, 1, dnum));
        let tmp_2n = BE::scratch_aligned(BE::vec_znx_bytes_of(n2, 2, out_limbs));
        let ev_n = BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, out_limbs));
        let work = self
            .svp_apply_dft_tmp_bytes(a_size)
            .max(self.vmp_apply_dft_to_dft_add_tmp_bytes(out_limbs, dnum, dnum, 1, 2, kl.size()))
            .max(self.vec_znx_idft_normalize_tmp_bytes(out_limbs, out_limbs))
            .max(VecZnxNormalizeTmpBytes::vec_znx_normalize_tmp_bytes(self));
        acc + (a_2n + mask_dft + digit).max(tmp_2n + ev_n) + work
    }

    fn glwe_ci_weighted_embed_eval_reference<R, A>(
        &self,
        res: &mut R,
        res_k: TorusPrecision,
        a: &A,
        prep: &GLWECIWeightedEmbedPrepared<BE::OwnedBuf, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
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
        let a_size = a.k().as_usize().div_ceil(base2k);
        let out_limbs = ci_weighted_acc_limbs(a_size, res_k.as_usize(), kl);

        assert_eq!(a.n().as_usize(), n);
        assert_eq!(res.n().as_usize(), n);
        assert_eq!(a.base2k(), kl.base2k());
        assert_eq!(res.base2k(), kl.base2k());
        assert_eq!(a.rank(), Rank(1));
        assert_eq!(res.rank(), Rank(1));
        assert!(a.to_backend_ref().is_canonical(), "weighted CI embed input must be canonical");
        assert!(a_size > 0 && a_size <= dnum * dsize);
        assert!(res_k.as_usize() > 0 && res_k.as_usize() <= res.max_k().as_usize());
        assert!(out_limbs + dsize - 1 <= kl.size());
        assert!(
            scratch.available() >= self.glwe_ci_weighted_embed_eval_tmp_bytes_reference(res, a, layout),
            "glwe_ci_weighted_embed_eval: insufficient scratch"
        );

        let body_svp = SvpPPol::<BE::BufRef<'_>, BE::DftWord, BE, Standard>::from_data(
            BE::view(prep.body_data()),
            n2,
            1,
            PrepareHint::Reuse,
        );
        let pmat = VmpPMat::<BE::BufRef<'_>, BE::DftWord, BE, Standard>::from_data(
            BE::view(prep.matrix_data()),
            n2,
            dnum,
            1,
            2,
            kl.size(),
            PrepareHint::Reuse,
        );
        let a_ref = a.to_backend_ref();
        let a_active = vec_znx_backend_ref_from_ref::<BE, ConjugateInvariant>(a_ref.data()).window_limbs(0, 1, a_size);

        scratch.scope(|scratch| {
            let (mut acc, mut scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n2, 2, out_limbs);
            self.vec_znx_dft_zero(&mut acc.to_backend_mut(), 0);
            self.vec_znx_dft_zero(&mut acc.to_backend_mut(), 1);

            scratch.scope(|scratch| {
                let (mut a_2n, scratch) = scratch.take_vec_znx_scratch::<Standard>(n2, 2, a_size);
                let (mut mask_dft, scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n2, 1, a_size);
                let (mut digit, mut scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n2, 1, dnum);

                for c in 0..2 {
                    self.vec_znx_ci_embed(&mut a_2n.to_backend_mut(), c, &a_active, c);
                }
                self.svp_apply_dft(
                    &mut acc.to_backend_mut(),
                    0,
                    &body_svp,
                    0,
                    &a_2n.to_backend_ref(),
                    0,
                    &mut scratch.borrow(),
                );
                self.vec_znx_dft_apply(1, 0, &mut mask_dft.to_backend_mut(), 0, &a_2n.to_backend_ref(), 1);
                for di in 0..dsize {
                    let digit_size = ((a_size + di) / dsize).min(dnum);
                    if digit_size == 0 {
                        continue;
                    }
                    let mut digit_mut = digit.to_backend_mut();
                    let mut digit_view = digit_mut.with_size_mut(digit_size);
                    self.vec_znx_dft_copy(dsize, dsize - 1 - di, &mut digit_view, 0, &mask_dft.to_backend_ref(), 0);
                    let digit_ref = digit_view.reborrow_backend_ref();
                    self.vmp_apply_dft_to_dft_add(&mut acc.to_backend_mut(), &digit_ref, &pmat, di, &mut scratch.borrow());
                }
            });

            let (mut tmp_2n, scratch) = scratch.take_vec_znx_scratch::<Standard>(n2, 2, out_limbs);
            let (mut ev_n, mut scratch) = scratch.take_vec_znx_scratch::<Standard>(n, 1, out_limbs);
            res.set_k(res_k);
            {
                let mut res_mut = res.to_backend_mut();
                for c in 0..2 {
                    self.vec_znx_idft_normalize(
                        &mut tmp_2n.to_backend_mut(),
                        base2k,
                        out_limbs * base2k,
                        0,
                        c,
                        &mut acc.to_backend_mut(),
                        c,
                        base2k,
                        None,
                        None,
                        &mut scratch.borrow(),
                    );
                    self.vec_znx_switch_ring(&mut ev_n.to_backend_mut(), 0, &tmp_2n.to_backend_ref(), c);
                    self.vec_znx_normalize(
                        res_mut.data_mut(),
                        base2k,
                        res_k.as_usize(),
                        0,
                        c,
                        &ev_n.to_backend_ref(),
                        base2k,
                        0,
                        &mut scratch.borrow(),
                    );
                }
            }
            res.set_canonical(true);
            res.set_noise(None);
        });
    }
}
