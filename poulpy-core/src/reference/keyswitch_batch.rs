//! Portable reference implementation of [`GLWEKeyswitchBatch`](crate::api::GLWEKeyswitchBatch).

use poulpy_hal::{
    api::{
        ScratchArenaTakeVecZnxDft, VecZnxDftApply, VecZnxDftBytesOf, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes,
        VmpApplyDftToDft, VmpApplyDftToDftAdd, VmpApplyDftToDftAddTmpBytes, VmpApplyDftToDftTmpBytes, VmpPMatBytesOf,
        VmpPMatPrepare, VmpPMatPrepareTmpBytes,
    },
    layouts::{
        Backend, Module, PrepareHint, ScratchArena, Standard, VecZnxBackendRef, VecZnxDftToBackendMut, VecZnxDftToBackendRef,
        VmpPMat,
    },
};

use crate::layouts::{
    GGLWEBackendRef, GGLWEInfos, GLWEInfos, GLWEKeyswitchBatchPrepared, GLWESwitchingKeyLayout, GLWEToBackendMut, LWEInfos, Rank,
    SetK, TorusPrecision,
};

/// Reference bodies of [`GLWEKeyswitchBatchImpl`](crate::oep::GLWEKeyswitchBatchImpl).
pub trait GLWEKeyswitchBatchReference<BE: Backend> {
    fn glwe_keyswitch_batch_prepared_bytes_of_reference(&self, key_layout: &GLWESwitchingKeyLayout, num_keys: usize) -> usize;

    fn glwe_keyswitch_batch_prepare_row_tmp_bytes_reference(&self, key_layout: &GLWESwitchingKeyLayout) -> usize;

    fn glwe_keyswitch_batch_prepare_row_reference(
        &self,
        res: &mut GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE>,
        row: usize,
        key: &GGLWEBackendRef<'_, BE, Standard>,
        scratch: &mut ScratchArena<'_, BE>,
    );

    fn glwe_keyswitch_batch_eval_tmp_bytes_reference<R>(
        &self,
        res_infos: &R,
        key_layout: &GLWESwitchingKeyLayout,
        num_keys: usize,
    ) -> usize
    where
        R: GLWEInfos;

    #[allow(clippy::too_many_arguments)]
    fn glwe_keyswitch_batch_eval_reference<R>(
        &self,
        res: &mut R,
        res_k: TorusPrecision,
        masks: &VecZnxBackendRef<'_, BE, Standard>,
        addend_body: Option<&VecZnxBackendRef<'_, BE, Standard>>,
        batch: &GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Standard> + GLWEInfos + SetK;
}

impl<BE: Backend> GLWEKeyswitchBatchReference<BE> for Module<BE>
where
    Module<BE>: VmpPMatBytesOf
        + VmpPMatPrepareTmpBytes
        + VmpPMatPrepare<BE, Standard>
        + VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDft<BE, Standard>
        + VmpApplyDftToDftAddTmpBytes
        + VmpApplyDftToDftAdd<BE, Standard>
        + VecZnxDftBytesOf
        + VecZnxDftApply<BE, Standard>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxIdftNormalize<BE, Standard>,
{
    fn glwe_keyswitch_batch_prepared_bytes_of_reference(&self, key_layout: &GLWESwitchingKeyLayout, num_keys: usize) -> usize {
        assert_eq!(key_layout.dnum().as_usize(), 1, "keyswitch batch requires dnum == 1");
        assert_eq!(key_layout.rank_in(), Rank(1), "keyswitch batch requires rank_in == 1");
        assert_eq!(key_layout.rank_out(), Rank(1), "keyswitch batch requires rank_out == 1");
        let row_bytes = self.vmp_pmat_bytes_of(key_layout.n().as_usize(), 1, 1, 2, key_layout.size(), PrepareHint::Reuse);
        num_keys
            .checked_mul(row_bytes)
            .expect("glwe_keyswitch_batch_prepared_bytes_of overflow")
    }

    fn glwe_keyswitch_batch_prepare_row_tmp_bytes_reference(&self, key_layout: &GLWESwitchingKeyLayout) -> usize {
        self.vmp_pmat_prepare_tmp_bytes(1, 1, 2, key_layout.size())
    }

    fn glwe_keyswitch_batch_prepare_row_reference(
        &self,
        res: &mut GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE>,
        row: usize,
        key: &GGLWEBackendRef<'_, BE, Standard>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        let layout = *res.key_layout();
        assert!(row < res.num_keys(), "row ({row}) >= num_keys ({})", res.num_keys());
        assert_eq!(key.n(), layout.n());
        assert_eq!(key.base2k(), layout.base2k());
        assert_eq!(key.dnum().as_usize(), 1);
        assert_eq!(key.rank_in(), Rank(1));
        assert_eq!(key.rank_out(), Rank(1));
        assert_eq!(key.size(), layout.size());
        assert!(
            scratch.available() >= self.glwe_keyswitch_batch_prepare_row_tmp_bytes_reference(&layout),
            "glwe_keyswitch_batch_prepare_row: insufficient scratch"
        );
        let n = layout.n().as_usize();
        let size = layout.size();
        let row_bytes = self.vmp_pmat_bytes_of(n, 1, 1, 2, size, PrepareHint::Reuse);
        let mut pmat = VmpPMat::<BE::BufMut<'_>, BE::DftWord, BE, Standard>::from_data(
            BE::region_mut(res.data_mut(), row * row_bytes, row_bytes),
            n,
            1,
            1,
            2,
            size,
            PrepareHint::Reuse,
        );
        self.vmp_pmat_prepare(&mut pmat, key.data(), scratch);
    }

    fn glwe_keyswitch_batch_eval_tmp_bytes_reference<R>(
        &self,
        res_infos: &R,
        key_layout: &GLWESwitchingKeyLayout,
        _num_keys: usize,
    ) -> usize
    where
        R: GLWEInfos,
    {
        let n = key_layout.n().as_usize();
        let key_size = key_layout.size();
        let acc = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n, 2, key_size));
        let mask = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n, 1, 1));
        let work = self
            .vmp_apply_dft_to_dft_tmp_bytes(key_size, 1, 1, 1, 2, key_size)
            .max(self.vmp_apply_dft_to_dft_add_tmp_bytes(key_size, 1, 1, 1, 2, key_size))
            .max(self.vec_znx_idft_normalize_tmp_bytes(res_infos.max_size(), key_size));
        acc + mask + work
    }

    fn glwe_keyswitch_batch_eval_reference<R>(
        &self,
        res: &mut R,
        res_k: TorusPrecision,
        masks: &VecZnxBackendRef<'_, BE, Standard>,
        addend_body: Option<&VecZnxBackendRef<'_, BE, Standard>>,
        batch: &GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Standard> + GLWEInfos + SetK,
    {
        let layout = batch.key_layout();
        let n = layout.n().as_usize();
        let base2k = layout.base2k().as_usize();
        let key_size = layout.size();
        let num_keys = batch.num_keys();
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
        }
        assert!(res_k.as_usize() > 0 && res_k.as_usize() <= res.max_k().as_usize());
        assert!(res_k.as_usize().div_ceil(base2k) <= key_size);
        assert!(
            scratch.available() >= self.glwe_keyswitch_batch_eval_tmp_bytes_reference(res, layout, num_keys),
            "glwe_keyswitch_batch_eval: insufficient scratch"
        );

        let row_bytes = self.vmp_pmat_bytes_of(n, 1, 1, 2, key_size, PrepareHint::Reuse);
        scratch.scope(|scratch| {
            let (mut acc, scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n, 2, key_size);
            let (mut mask_dft, mut scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n, 1, 1);

            for r in 0..num_keys {
                self.vec_znx_dft_apply(1, 0, &mut mask_dft.to_backend_mut(), 0, masks, r);
                let pmat = VmpPMat::<BE::BufRef<'_>, BE::DftWord, BE, Standard>::from_data(
                    BE::region(batch.data(), r * row_bytes, row_bytes),
                    n,
                    1,
                    1,
                    2,
                    key_size,
                    PrepareHint::Reuse,
                );
                if r == 0 {
                    self.vmp_apply_dft_to_dft(
                        &mut acc.to_backend_mut(),
                        &mask_dft.to_backend_ref(),
                        &pmat,
                        0,
                        &mut scratch.borrow(),
                    );
                } else {
                    self.vmp_apply_dft_to_dft_add(
                        &mut acc.to_backend_mut(),
                        &mask_dft.to_backend_ref(),
                        &pmat,
                        0,
                        &mut scratch.borrow(),
                    );
                }
            }

            res.set_k(res_k);
            {
                let mut res_mut = res.to_backend_mut();
                for c in 0..2 {
                    self.vec_znx_idft_normalize(
                        res_mut.data_mut(),
                        base2k,
                        res_k.as_usize(),
                        0,
                        c,
                        &mut acc.to_backend_mut(),
                        c,
                        base2k,
                        if c == 0 { addend_body.map(|b| (b, 0)) } else { None },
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
