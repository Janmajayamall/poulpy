use poulpy_hal::layouts::{Backend, Module, ScratchArena, Standard, VecZnxBackendRef};

use crate::{
    api::GLWEKeyswitchBatch,
    layouts::{
        GGLWEBackendRef, GLWEInfos, GLWEKeyswitchBatchPrepared, GLWESwitchingKeyLayout, GLWEToBackendMut, SetK, TorusPrecision,
    },
    oep::GLWEKeyswitchBatchImpl,
};

impl<BE: Backend + GLWEKeyswitchBatchImpl> GLWEKeyswitchBatch<BE> for Module<BE> {
    fn glwe_keyswitch_batch_prepared_bytes_of(&self, key_layout: &GLWESwitchingKeyLayout, num_keys: usize) -> usize {
        BE::glwe_keyswitch_batch_prepared_bytes_of(self, key_layout, num_keys)
    }

    fn glwe_keyswitch_batch_prepare_row_tmp_bytes(&self, key_layout: &GLWESwitchingKeyLayout) -> usize {
        BE::glwe_keyswitch_batch_prepare_row_tmp_bytes(self, key_layout)
    }

    fn glwe_keyswitch_batch_prepare_row(
        &self,
        res: &mut GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE>,
        row: usize,
        key: &GGLWEBackendRef<'_, BE, Standard>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::glwe_keyswitch_batch_prepare_row(self, res, row, key, scratch)
    }

    fn glwe_keyswitch_batch_eval_tmp_bytes<R>(&self, res_infos: &R, key_layout: &GLWESwitchingKeyLayout, num_keys: usize) -> usize
    where
        R: GLWEInfos,
    {
        BE::glwe_keyswitch_batch_eval_tmp_bytes(self, res_infos, key_layout, num_keys)
    }

    fn glwe_keyswitch_batch_eval<R>(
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
        BE::glwe_keyswitch_batch_eval(self, res, res_k, masks, addend_body, batch, scratch)
    }
}
