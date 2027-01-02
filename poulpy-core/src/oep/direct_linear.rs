use poulpy_hal::{
    layouts::{Backend, MatZnxBackendRef, Module, ScratchArena, Standard},
    source::Source,
};

use crate::{
    GetDistribution,
    layouts::{
        GLWEDirectLinearDiagonalsPrepared, GLWEDirectLinearStage, GLWEDirectLinearStageBackendRef, GLWEDirectLinearStageLayout,
        GLWEDirectLinearStagePrepared, GLWEInfos, GLWESecretToBackendRef, GLWEToBackendMut, GLWEToBackendRef, SetK,
        TorusPrecision,
    },
};

/// Backend override hook for [`GLWEDirectLinear`](crate::api::GLWEDirectLinear).
///
/// # Safety
/// Implementations reproduce [`GLWEDirectLinearReference`](crate::reference::direct_linear::GLWEDirectLinearReference)
/// bit for bit, report scratch bounds covering their bodies, keep prepared storage opaque,
/// and check preconditions before mutating outputs.
pub unsafe trait GLWEDirectLinearImpl: Backend {
    fn glwe_direct_linear_stage_encrypt_sk_tmp_bytes(module: &Module<Self>, layout: &GLWEDirectLinearStageLayout) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn glwe_direct_linear_stage_encrypt_sk<S>(
        module: &Module<Self>,
        res: &mut GLWEDirectLinearStage<Self::OwnedBuf, Self::ZnxWord>,
        diagonals: &MatZnxBackendRef<'_, Self, Standard>,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        S: GLWESecretToBackendRef<Self, Standard> + GetDistribution;

    fn glwe_direct_linear_stage_prepared_bytes_of(module: &Module<Self>, layout: &GLWEDirectLinearStageLayout) -> usize;

    fn glwe_direct_linear_stage_prepare_tmp_bytes(module: &Module<Self>, layout: &GLWEDirectLinearStageLayout) -> usize;

    fn glwe_direct_linear_stage_prepare(
        module: &Module<Self>,
        res: &mut GLWEDirectLinearStagePrepared<Self::OwnedBuf, Self>,
        stage: &GLWEDirectLinearStageBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    fn glwe_direct_linear_diagonals_prepared_bytes_of(module: &Module<Self>, n: usize, num_rows: usize) -> usize;

    fn glwe_direct_linear_diagonals_prepare_tmp_bytes(module: &Module<Self>, n: usize, num_rows: usize) -> usize;

    fn glwe_direct_linear_diagonals_prepare(
        module: &Module<Self>,
        res: &mut GLWEDirectLinearDiagonalsPrepared<Self::OwnedBuf, Self>,
        diagonals: &MatZnxBackendRef<'_, Self, Standard>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    fn glwe_direct_linear_stage_eval_tmp_bytes<R, A>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWEDirectLinearStageLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    #[allow(clippy::too_many_arguments)]
    fn glwe_direct_linear_stage_eval<R, A>(
        module: &Module<Self>,
        res: &mut R,
        res_k: TorusPrecision,
        a: &A,
        diagonals: &GLWEDirectLinearDiagonalsPrepared<Self::OwnedBuf, Self>,
        stage: &GLWEDirectLinearStagePrepared<Self::OwnedBuf, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Standard> + GLWEInfos + SetK,
        A: GLWEToBackendRef<Self, Standard> + GLWEInfos;
}

/// Registers the portable reference implementation of [`GLWEDirectLinearImpl`] for `$be`.
#[macro_export]
macro_rules! impl_glwe_direct_linear_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GLWEDirectLinearImpl for $be {
            fn glwe_direct_linear_stage_encrypt_sk_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<$be>,
                layout: &$crate::layouts::GLWEDirectLinearStageLayout,
            ) -> usize {
                $crate::reference::direct_linear::GLWEDirectLinearReference::glwe_direct_linear_stage_encrypt_sk_tmp_bytes_reference(
                    module, layout,
                )
            }

            fn glwe_direct_linear_stage_encrypt_sk<S>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut $crate::layouts::GLWEDirectLinearStage<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    <$be as ::poulpy_hal::layouts::Backend>::ZnxWord,
                >,
                diagonals: &::poulpy_hal::layouts::MatZnxBackendRef<'_, $be, ::poulpy_hal::layouts::Standard>,
                sk: &S,
                source_xe: &mut ::poulpy_hal::source::Source,
                source_xa: &mut ::poulpy_hal::source::Source,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                S: $crate::layouts::GLWESecretToBackendRef<$be, ::poulpy_hal::layouts::Standard> + $crate::GetDistribution,
            {
                $crate::reference::direct_linear::GLWEDirectLinearReference::glwe_direct_linear_stage_encrypt_sk_reference(
                    module, res, diagonals, sk, source_xe, source_xa, scratch,
                )
            }

            fn glwe_direct_linear_stage_prepared_bytes_of(
                module: &::poulpy_hal::layouts::Module<$be>,
                layout: &$crate::layouts::GLWEDirectLinearStageLayout,
            ) -> usize {
                $crate::reference::direct_linear::GLWEDirectLinearReference::glwe_direct_linear_stage_prepared_bytes_of_reference(
                    module, layout,
                )
            }

            fn glwe_direct_linear_stage_prepare_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<$be>,
                layout: &$crate::layouts::GLWEDirectLinearStageLayout,
            ) -> usize {
                $crate::reference::direct_linear::GLWEDirectLinearReference::glwe_direct_linear_stage_prepare_tmp_bytes_reference(
                    module, layout,
                )
            }

            fn glwe_direct_linear_stage_prepare(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut $crate::layouts::GLWEDirectLinearStagePrepared<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    $be,
                >,
                stage: &$crate::layouts::GLWEDirectLinearStageBackendRef<'_, $be>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                $crate::reference::direct_linear::GLWEDirectLinearReference::glwe_direct_linear_stage_prepare_reference(
                    module, res, stage, scratch,
                )
            }

            fn glwe_direct_linear_diagonals_prepared_bytes_of(
                module: &::poulpy_hal::layouts::Module<$be>,
                n: usize,
                num_rows: usize,
            ) -> usize {
                $crate::reference::direct_linear::GLWEDirectLinearReference::glwe_direct_linear_diagonals_prepared_bytes_of_reference(
                    module, n, num_rows,
                )
            }

            fn glwe_direct_linear_diagonals_prepare_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<$be>,
                n: usize,
                num_rows: usize,
            ) -> usize {
                $crate::reference::direct_linear::GLWEDirectLinearReference::glwe_direct_linear_diagonals_prepare_tmp_bytes_reference(
                    module, n, num_rows,
                )
            }

            fn glwe_direct_linear_diagonals_prepare(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut $crate::layouts::GLWEDirectLinearDiagonalsPrepared<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    $be,
                >,
                diagonals: &::poulpy_hal::layouts::MatZnxBackendRef<'_, $be, ::poulpy_hal::layouts::Standard>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                $crate::reference::direct_linear::GLWEDirectLinearReference::glwe_direct_linear_diagonals_prepare_reference(
                    module, res, diagonals, scratch,
                )
            }

            fn glwe_direct_linear_stage_eval_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_infos: &R,
                a_infos: &A,
                layout: &$crate::layouts::GLWEDirectLinearStageLayout,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEInfos,
            {
                $crate::reference::direct_linear::GLWEDirectLinearReference::glwe_direct_linear_stage_eval_tmp_bytes_reference(
                    module, res_infos, a_infos, layout,
                )
            }

            fn glwe_direct_linear_stage_eval<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                a: &A,
                diagonals: &$crate::layouts::GLWEDirectLinearDiagonalsPrepared<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    $be,
                >,
                stage: &$crate::layouts::GLWEDirectLinearStagePrepared<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    $be,
                >,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, ::poulpy_hal::layouts::Standard>
                    + $crate::layouts::GLWEInfos
                    + $crate::layouts::SetK,
                A: $crate::layouts::GLWEToBackendRef<$be, ::poulpy_hal::layouts::Standard> + $crate::layouts::GLWEInfos,
            {
                $crate::reference::direct_linear::GLWEDirectLinearReference::glwe_direct_linear_stage_eval_reference(
                    module, res, res_k, a, diagonals, stage, scratch,
                )
            }
        }
    };
}
