use poulpy_hal::layouts::{Backend, ConjugateInvariant, Module, ScalarZnxBackendRef, ScratchArena, Standard};

use crate::{
    api::GLWECIWeightedConversion,
    layouts::{
        GGLWEBackendRef, GLWECIWeightedEmbedLayout, GLWECIWeightedEmbedPrepared, GLWECIWeightedTraceLayout,
        GLWECIWeightedTracePrepared, GLWEInfos, GLWESwitchingKeyLayout, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, SetK,
        TorusPrecision,
    },
    oep::GLWECIWeightedConversionImpl,
};

impl<BE: Backend + GLWECIWeightedConversionImpl> GLWECIWeightedConversion<BE> for Module<BE> {
    fn glwe_ci_weighted_trace_prepared_bytes_of(&self, layout: &GLWECIWeightedTraceLayout) -> (usize, usize) {
        BE::glwe_ci_weighted_trace_prepared_bytes_of(self, layout)
    }

    fn glwe_ci_weighted_trace_prepare_term_tmp_bytes(&self, key_layout: &GLWESwitchingKeyLayout) -> usize {
        BE::glwe_ci_weighted_trace_prepare_term_tmp_bytes(self, key_layout)
    }

    fn glwe_ci_weighted_trace_prepare_term<P>(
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
        BE::glwe_ci_weighted_trace_prepare_term(self, res, term, key, weight_pt, weight_int, encoded_k, scratch)
    }

    fn glwe_ci_weighted_trace_eval_tmp_bytes<R, A>(&self, res_infos: &R, a_infos: &A, layout: &GLWECIWeightedTraceLayout) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::glwe_ci_weighted_trace_eval_tmp_bytes(self, res_infos, a_infos, layout)
    }

    fn glwe_ci_weighted_trace_eval<R, A>(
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
        BE::glwe_ci_weighted_trace_eval(self, res, res_k, a, prep, scratch)
    }

    fn glwe_ci_weighted_embed_prepared_bytes_of(&self, layout: &GLWECIWeightedEmbedLayout) -> (usize, usize) {
        BE::glwe_ci_weighted_embed_prepared_bytes_of(self, layout)
    }

    fn glwe_ci_weighted_embed_prepare_tmp_bytes(&self, key_layout: &GLWESwitchingKeyLayout) -> usize {
        BE::glwe_ci_weighted_embed_prepare_tmp_bytes(self, key_layout)
    }

    fn glwe_ci_weighted_embed_prepare<P>(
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
        BE::glwe_ci_weighted_embed_prepare(self, res, key, weight_pt, weight_int, encoded_k, scratch)
    }

    fn glwe_ci_weighted_embed_eval_tmp_bytes<R, A>(&self, res_infos: &R, a_infos: &A, layout: &GLWECIWeightedEmbedLayout) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::glwe_ci_weighted_embed_eval_tmp_bytes(self, res_infos, a_infos, layout)
    }

    fn glwe_ci_weighted_embed_eval<R, A>(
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
        BE::glwe_ci_weighted_embed_eval(self, res, res_k, a, prep, scratch)
    }
}
