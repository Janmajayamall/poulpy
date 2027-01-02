use poulpy_hal::layouts::{Backend, Module, ScratchArena, Standard, VecZnxBackendRef};

use crate::layouts::{
    GGLWEBackendRef, GLWEInfos, GLWEKeyswitchBatchPrepared, GLWESwitchingKeyLayout, GLWEToBackendMut, SetK, TorusPrecision,
};

/// Backend override hook for [`GLWEKeyswitchBatch`](crate::api::GLWEKeyswitchBatch).
///
/// # Safety
/// Implementations reproduce [`GLWEKeyswitchBatchReference`](crate::reference::keyswitch_batch::GLWEKeyswitchBatchReference)
/// bit for bit, report scratch bounds covering their bodies, keep prepared storage opaque,
/// and check preconditions before mutating outputs.
pub unsafe trait GLWEKeyswitchBatchImpl: Backend {
    fn glwe_keyswitch_batch_prepared_bytes_of(
        module: &Module<Self>,
        key_layout: &GLWESwitchingKeyLayout,
        num_keys: usize,
    ) -> usize;

    fn glwe_keyswitch_batch_prepare_row_tmp_bytes(module: &Module<Self>, key_layout: &GLWESwitchingKeyLayout) -> usize;

    fn glwe_keyswitch_batch_prepare_row(
        module: &Module<Self>,
        res: &mut GLWEKeyswitchBatchPrepared<Self::OwnedBuf, Self>,
        row: usize,
        key: &GGLWEBackendRef<'_, Self, Standard>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    fn glwe_keyswitch_batch_eval_tmp_bytes<R>(
        module: &Module<Self>,
        res_infos: &R,
        key_layout: &GLWESwitchingKeyLayout,
        num_keys: usize,
    ) -> usize
    where
        R: GLWEInfos;

    #[allow(clippy::too_many_arguments)]
    fn glwe_keyswitch_batch_eval<R>(
        module: &Module<Self>,
        res: &mut R,
        res_k: TorusPrecision,
        masks: &VecZnxBackendRef<'_, Self, Standard>,
        addend_body: Option<&VecZnxBackendRef<'_, Self, Standard>>,
        batch: &GLWEKeyswitchBatchPrepared<Self::OwnedBuf, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Standard> + GLWEInfos + SetK;
}

/// Registers the portable reference implementation of [`GLWEKeyswitchBatchImpl`] for `$be`.
#[macro_export]
macro_rules! impl_glwe_keyswitch_batch_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GLWEKeyswitchBatchImpl for $be {
            fn glwe_keyswitch_batch_prepared_bytes_of(
                module: &::poulpy_hal::layouts::Module<$be>,
                key_layout: &$crate::layouts::GLWESwitchingKeyLayout,
                num_keys: usize,
            ) -> usize {
                $crate::reference::keyswitch_batch::GLWEKeyswitchBatchReference::glwe_keyswitch_batch_prepared_bytes_of_reference(
                    module, key_layout, num_keys,
                )
            }

            fn glwe_keyswitch_batch_prepare_row_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<$be>,
                key_layout: &$crate::layouts::GLWESwitchingKeyLayout,
            ) -> usize {
                $crate::reference::keyswitch_batch::GLWEKeyswitchBatchReference::glwe_keyswitch_batch_prepare_row_tmp_bytes_reference(
                    module, key_layout,
                )
            }

            fn glwe_keyswitch_batch_prepare_row(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut $crate::layouts::GLWEKeyswitchBatchPrepared<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    $be,
                >,
                row: usize,
                key: &$crate::layouts::GGLWEBackendRef<'_, $be, ::poulpy_hal::layouts::Standard>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                $crate::reference::keyswitch_batch::GLWEKeyswitchBatchReference::glwe_keyswitch_batch_prepare_row_reference(
                    module, res, row, key, scratch,
                )
            }

            fn glwe_keyswitch_batch_eval_tmp_bytes<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_infos: &R,
                key_layout: &$crate::layouts::GLWESwitchingKeyLayout,
                num_keys: usize,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
            {
                $crate::reference::keyswitch_batch::GLWEKeyswitchBatchReference::glwe_keyswitch_batch_eval_tmp_bytes_reference(
                    module, res_infos, key_layout, num_keys,
                )
            }

            fn glwe_keyswitch_batch_eval<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                masks: &::poulpy_hal::layouts::VecZnxBackendRef<'_, $be, ::poulpy_hal::layouts::Standard>,
                addend_body: Option<&::poulpy_hal::layouts::VecZnxBackendRef<'_, $be, ::poulpy_hal::layouts::Standard>>,
                batch: &$crate::layouts::GLWEKeyswitchBatchPrepared<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    $be,
                >,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, ::poulpy_hal::layouts::Standard>
                    + $crate::layouts::GLWEInfos
                    + $crate::layouts::SetK,
            {
                $crate::reference::keyswitch_batch::GLWEKeyswitchBatchReference::glwe_keyswitch_batch_eval_reference(
                    module, res, res_k, masks, addend_body, batch, scratch,
                )
            }
        }
    };
}
