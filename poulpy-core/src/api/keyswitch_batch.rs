use poulpy_hal::layouts::{Backend, ScratchArena, Standard, VecZnxBackendRef};

use crate::layouts::{
    GGLWEBackendRef, GLWEInfos, GLWEKeyswitchBatchPrepared, GLWESwitchingKeyLayout, GLWEToBackendMut, SetK, TorusPrecision,
};

/// Batched single-digit (`dnum == 1`) rank-1 GLWE key-switching dot product.
///
/// Evaluates `Σ_r DFT(masks_r) * K_r` (with an optional body addend) and normalizes once
/// into `res` at `res_k` bits.
pub trait GLWEKeyswitchBatch<BE: Backend> {
    /// Opaque prepared byte size for [`GLWEKeyswitchBatchPrepared`].
    fn glwe_keyswitch_batch_prepared_bytes_of(&self, key_layout: &GLWESwitchingKeyLayout, num_keys: usize) -> usize;

    /// Allocates an uninitialized backend-owned [`GLWEKeyswitchBatchPrepared`].
    fn glwe_keyswitch_batch_prepared_alloc(
        &self,
        key_layout: &GLWESwitchingKeyLayout,
        num_keys: usize,
    ) -> GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE> {
        let bytes = self.glwe_keyswitch_batch_prepared_bytes_of(key_layout, num_keys);
        GLWEKeyswitchBatchPrepared::from_data(*key_layout, num_keys, BE::alloc_zeroed_bytes(bytes))
    }

    /// Scratch bytes required by [`Self::glwe_keyswitch_batch_prepare_row`].
    fn glwe_keyswitch_batch_prepare_row_tmp_bytes(&self, key_layout: &GLWESwitchingKeyLayout) -> usize;

    /// Prepares a single `dnum == 1` switching key into row `row` of `res`.
    fn glwe_keyswitch_batch_prepare_row(
        &self,
        res: &mut GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE>,
        row: usize,
        key: &GGLWEBackendRef<'_, BE, Standard>,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Scratch bytes required by [`Self::glwe_keyswitch_batch_eval`].
    fn glwe_keyswitch_batch_eval_tmp_bytes<R>(
        &self,
        res_infos: &R,
        key_layout: &GLWESwitchingKeyLayout,
        num_keys: usize,
    ) -> usize
    where
        R: GLWEInfos;

    /// Evaluates the batched single-digit keyswitch dot product on `masks`
    /// (`VecZnx` of `cols = num_keys`, `size = 1`), adding optional `addend_body` (`cols = 1`)
    /// to column 0 before rounding once to `res_k` bits into `res`.
    #[allow(clippy::too_many_arguments)]
    fn glwe_keyswitch_batch_eval<R>(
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
