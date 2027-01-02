use poulpy_hal::layouts::{Backend, ConjugateInvariant, Module, ScalarZnxBackendRef, ScratchArena, Standard};

use crate::layouts::{
    GGLWEBackendRef, GLWECIWeightedEmbedLayout, GLWECIWeightedEmbedPrepared, GLWECIWeightedTraceLayout,
    GLWECIWeightedTracePrepared, GLWEInfos, GLWESwitchingKeyLayout, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, SetK,
    TorusPrecision,
};

/// Backend override hook for [`GLWECIWeightedConversion`](crate::api::GLWECIWeightedConversion).
///
/// # Safety
/// Implementations reproduce
/// [`GLWECIWeightedConversionReference`](crate::reference::ci_weighted::GLWECIWeightedConversionReference)
/// bit for bit, report scratch bounds covering their bodies, keep prepared storage opaque,
/// and check preconditions before mutating outputs.
pub unsafe trait GLWECIWeightedConversionImpl: Backend {
    fn glwe_ci_weighted_trace_prepared_bytes_of(module: &Module<Self>, layout: &GLWECIWeightedTraceLayout) -> (usize, usize);

    fn glwe_ci_weighted_trace_prepare_term_tmp_bytes(module: &Module<Self>, key_layout: &GLWESwitchingKeyLayout) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn glwe_ci_weighted_trace_prepare_term<P>(
        module: &Module<Self>,
        res: &mut GLWECIWeightedTracePrepared<Self::OwnedBuf, Self>,
        term: usize,
        key: &GGLWEBackendRef<'_, Self, Standard>,
        weight_pt: &P,
        weight_int: &ScalarZnxBackendRef<'_, Self, Standard>,
        encoded_k: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        P: GLWEToBackendRef<Self, Standard> + IntPolyInfos + GLWEInfos;

    fn glwe_ci_weighted_trace_eval_tmp_bytes<R, A>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWECIWeightedTraceLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    fn glwe_ci_weighted_trace_eval<R, A>(
        module: &Module<Self>,
        res: &mut R,
        res_k: TorusPrecision,
        a: &A,
        prep: &GLWECIWeightedTracePrepared<Self::OwnedBuf, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, ConjugateInvariant> + GLWEInfos + SetK,
        A: GLWEToBackendRef<Self, Standard> + GLWEInfos;

    fn glwe_ci_weighted_embed_prepared_bytes_of(module: &Module<Self>, layout: &GLWECIWeightedEmbedLayout) -> (usize, usize);

    fn glwe_ci_weighted_embed_prepare_tmp_bytes(module: &Module<Self>, key_layout: &GLWESwitchingKeyLayout) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn glwe_ci_weighted_embed_prepare<P>(
        module: &Module<Self>,
        res: &mut GLWECIWeightedEmbedPrepared<Self::OwnedBuf, Self>,
        key: &GGLWEBackendRef<'_, Self, Standard>,
        weight_pt: &P,
        weight_int: &ScalarZnxBackendRef<'_, Self, Standard>,
        encoded_k: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        P: GLWEToBackendRef<Self, Standard> + IntPolyInfos + GLWEInfos;

    fn glwe_ci_weighted_embed_eval_tmp_bytes<R, A>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWECIWeightedEmbedLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    fn glwe_ci_weighted_embed_eval<R, A>(
        module: &Module<Self>,
        res: &mut R,
        res_k: TorusPrecision,
        a: &A,
        prep: &GLWECIWeightedEmbedPrepared<Self::OwnedBuf, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Standard> + GLWEInfos + SetK,
        A: GLWEToBackendRef<Self, ConjugateInvariant> + GLWEInfos;
}

/// Registers the portable reference implementation of [`GLWECIWeightedConversionImpl`] for `$be`.
#[macro_export]
macro_rules! impl_glwe_ci_weighted_conversion_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GLWECIWeightedConversionImpl for $be {
            fn glwe_ci_weighted_trace_prepared_bytes_of(
                module: &::poulpy_hal::layouts::Module<$be>,
                layout: &$crate::layouts::GLWECIWeightedTraceLayout,
            ) -> (usize, usize) {
                $crate::reference::ci_weighted::GLWECIWeightedConversionReference::glwe_ci_weighted_trace_prepared_bytes_of_reference(
                    module, layout,
                )
            }

            fn glwe_ci_weighted_trace_prepare_term_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<$be>,
                key_layout: &$crate::layouts::GLWESwitchingKeyLayout,
            ) -> usize {
                $crate::reference::ci_weighted::GLWECIWeightedConversionReference::glwe_ci_weighted_trace_prepare_term_tmp_bytes_reference(
                    module, key_layout,
                )
            }

            fn glwe_ci_weighted_trace_prepare_term<P>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut $crate::layouts::GLWECIWeightedTracePrepared<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    $be,
                >,
                term: usize,
                key: &$crate::layouts::GGLWEBackendRef<'_, $be, ::poulpy_hal::layouts::Standard>,
                weight_pt: &P,
                weight_int: &::poulpy_hal::layouts::ScalarZnxBackendRef<'_, $be, ::poulpy_hal::layouts::Standard>,
                encoded_k: usize,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                P: $crate::layouts::GLWEToBackendRef<$be, ::poulpy_hal::layouts::Standard>
                    + $crate::layouts::IntPolyInfos
                    + $crate::layouts::GLWEInfos,
            {
                $crate::reference::ci_weighted::GLWECIWeightedConversionReference::glwe_ci_weighted_trace_prepare_term_reference(
                    module, res, term, key, weight_pt, weight_int, encoded_k, scratch,
                )
            }

            fn glwe_ci_weighted_trace_eval_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_infos: &R,
                a_infos: &A,
                layout: &$crate::layouts::GLWECIWeightedTraceLayout,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEInfos,
            {
                $crate::reference::ci_weighted::GLWECIWeightedConversionReference::glwe_ci_weighted_trace_eval_tmp_bytes_reference(
                    module, res_infos, a_infos, layout,
                )
            }

            fn glwe_ci_weighted_trace_eval<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                a: &A,
                prep: &$crate::layouts::GLWECIWeightedTracePrepared<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    $be,
                >,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, ::poulpy_hal::layouts::ConjugateInvariant>
                    + $crate::layouts::GLWEInfos
                    + $crate::layouts::SetK,
                A: $crate::layouts::GLWEToBackendRef<$be, ::poulpy_hal::layouts::Standard> + $crate::layouts::GLWEInfos,
            {
                $crate::reference::ci_weighted::GLWECIWeightedConversionReference::glwe_ci_weighted_trace_eval_reference(
                    module, res, res_k, a, prep, scratch,
                )
            }

            fn glwe_ci_weighted_embed_prepared_bytes_of(
                module: &::poulpy_hal::layouts::Module<$be>,
                layout: &$crate::layouts::GLWECIWeightedEmbedLayout,
            ) -> (usize, usize) {
                $crate::reference::ci_weighted::GLWECIWeightedConversionReference::glwe_ci_weighted_embed_prepared_bytes_of_reference(
                    module, layout,
                )
            }

            fn glwe_ci_weighted_embed_prepare_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<$be>,
                key_layout: &$crate::layouts::GLWESwitchingKeyLayout,
            ) -> usize {
                $crate::reference::ci_weighted::GLWECIWeightedConversionReference::glwe_ci_weighted_embed_prepare_tmp_bytes_reference(
                    module, key_layout,
                )
            }

            fn glwe_ci_weighted_embed_prepare<P>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut $crate::layouts::GLWECIWeightedEmbedPrepared<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    $be,
                >,
                key: &$crate::layouts::GGLWEBackendRef<'_, $be, ::poulpy_hal::layouts::Standard>,
                weight_pt: &P,
                weight_int: &::poulpy_hal::layouts::ScalarZnxBackendRef<'_, $be, ::poulpy_hal::layouts::Standard>,
                encoded_k: usize,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                P: $crate::layouts::GLWEToBackendRef<$be, ::poulpy_hal::layouts::Standard>
                    + $crate::layouts::IntPolyInfos
                    + $crate::layouts::GLWEInfos,
            {
                $crate::reference::ci_weighted::GLWECIWeightedConversionReference::glwe_ci_weighted_embed_prepare_reference(
                    module, res, key, weight_pt, weight_int, encoded_k, scratch,
                )
            }

            fn glwe_ci_weighted_embed_eval_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_infos: &R,
                a_infos: &A,
                layout: &$crate::layouts::GLWECIWeightedEmbedLayout,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEInfos,
            {
                $crate::reference::ci_weighted::GLWECIWeightedConversionReference::glwe_ci_weighted_embed_eval_tmp_bytes_reference(
                    module, res_infos, a_infos, layout,
                )
            }

            fn glwe_ci_weighted_embed_eval<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                a: &A,
                prep: &$crate::layouts::GLWECIWeightedEmbedPrepared<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    $be,
                >,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, ::poulpy_hal::layouts::Standard>
                    + $crate::layouts::GLWEInfos
                    + $crate::layouts::SetK,
                A: $crate::layouts::GLWEToBackendRef<$be, ::poulpy_hal::layouts::ConjugateInvariant>
                    + $crate::layouts::GLWEInfos,
            {
                $crate::reference::ci_weighted::GLWECIWeightedConversionReference::glwe_ci_weighted_embed_eval_reference(
                    module, res, res_k, a, prep, scratch,
                )
            }
        }
    };
}
