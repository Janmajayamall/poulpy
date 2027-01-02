use poulpy_hal::layouts::{Backend, ConjugateInvariant, ScalarZnxBackendRef, ScratchArena, Standard};

use crate::layouts::{
    GGLWEBackendRef, GLWECIWeightedEmbedLayout, GLWECIWeightedEmbedPrepared, GLWECIWeightedTraceLayout,
    GLWECIWeightedTracePrepared, GLWEInfos, GLWESwitchingKeyLayout, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, SetK,
    TorusPrecision,
};

/// Fused weighted conversions between degree-`N` standard and conjugate-invariant GLWE ciphertexts
/// via pre-weighted degree-`2N` trace and embedding keys.
pub trait GLWECIWeightedConversion<BE: Backend> {
    /// Opaque prepared `(matrix_bytes, body_bytes)` for [`GLWECIWeightedTracePrepared`].
    fn glwe_ci_weighted_trace_prepared_bytes_of(&self, layout: &GLWECIWeightedTraceLayout) -> (usize, usize);

    /// Allocates an uninitialized backend-owned [`GLWECIWeightedTracePrepared`].
    fn glwe_ci_weighted_trace_prepared_alloc(
        &self,
        layout: &GLWECIWeightedTraceLayout,
    ) -> GLWECIWeightedTracePrepared<BE::OwnedBuf, BE> {
        let (mat_bytes, body_bytes) = self.glwe_ci_weighted_trace_prepared_bytes_of(layout);
        GLWECIWeightedTracePrepared::from_data(
            layout.clone(),
            BE::alloc_zeroed_bytes(mat_bytes),
            BE::alloc_zeroed_bytes(body_bytes),
        )
    }

    /// Scratch bytes required by [`Self::glwe_ci_weighted_trace_prepare_term`].
    fn glwe_ci_weighted_trace_prepare_term_tmp_bytes(&self, key_layout: &GLWESwitchingKeyLayout) -> usize;

    /// Pre-multiplies `key` by `weight_pt` (at `encoded_k` bits) and stores term `term` together
    /// with the integer polynomial `weight_int` (`cols = 1, size = 1`) in `res`.
    #[allow(clippy::too_many_arguments)]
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
        P: GLWEToBackendRef<BE, Standard> + IntPolyInfos + GLWEInfos;

    /// Scratch bytes required by [`Self::glwe_ci_weighted_trace_eval`].
    fn glwe_ci_weighted_trace_eval_tmp_bytes<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWECIWeightedTraceLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Evaluates the fused weighted trace on canonical degree-`N` standard `a`, writing the
    /// conjugate-invariant output rounded to `res_k` bits into `res`.
    fn glwe_ci_weighted_trace_eval<R, A>(
        &self,
        res: &mut R,
        res_k: TorusPrecision,
        a: &A,
        prep: &GLWECIWeightedTracePrepared<BE::OwnedBuf, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, ConjugateInvariant> + GLWEInfos + SetK,
        A: GLWEToBackendRef<BE, Standard> + GLWEInfos;

    /// Opaque prepared `(matrix_bytes, body_bytes)` for [`GLWECIWeightedEmbedPrepared`].
    fn glwe_ci_weighted_embed_prepared_bytes_of(&self, layout: &GLWECIWeightedEmbedLayout) -> (usize, usize);

    /// Allocates an uninitialized backend-owned [`GLWECIWeightedEmbedPrepared`].
    fn glwe_ci_weighted_embed_prepared_alloc(
        &self,
        layout: &GLWECIWeightedEmbedLayout,
    ) -> GLWECIWeightedEmbedPrepared<BE::OwnedBuf, BE> {
        let (mat_bytes, body_bytes) = self.glwe_ci_weighted_embed_prepared_bytes_of(layout);
        GLWECIWeightedEmbedPrepared::from_data(*layout, BE::alloc_zeroed_bytes(mat_bytes), BE::alloc_zeroed_bytes(body_bytes))
    }

    /// Scratch bytes required by [`Self::glwe_ci_weighted_embed_prepare`].
    fn glwe_ci_weighted_embed_prepare_tmp_bytes(&self, key_layout: &GLWESwitchingKeyLayout) -> usize;

    /// Pre-multiplies `key` by `weight_pt` (at `encoded_k` bits) and stores the weighted embed key
    /// and integer polynomial `weight_int` (`cols = 1, size = 1`) in `res`.
    #[allow(clippy::too_many_arguments)]
    fn glwe_ci_weighted_embed_prepare<P>(
        &self,
        res: &mut GLWECIWeightedEmbedPrepared<BE::OwnedBuf, BE>,
        key: &GGLWEBackendRef<'_, BE, Standard>,
        weight_pt: &P,
        weight_int: &ScalarZnxBackendRef<'_, BE, Standard>,
        encoded_k: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        P: GLWEToBackendRef<BE, Standard> + IntPolyInfos + GLWEInfos;

    /// Scratch bytes required by [`Self::glwe_ci_weighted_embed_eval`].
    fn glwe_ci_weighted_embed_eval_tmp_bytes<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWECIWeightedEmbedLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Evaluates the fused weighted return embedding on canonical degree-`N` conjugate-invariant `a`,
    /// writing the even-projected standard output rounded to `res_k` bits into `res`.
    fn glwe_ci_weighted_embed_eval<R, A>(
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
