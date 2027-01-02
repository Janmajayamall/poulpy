use poulpy_hal::{
    layouts::{Backend, MatZnxBackendRef, ScratchArena, Standard},
    source::Source,
};

use crate::{
    GetDistribution,
    layouts::{
        Base2K, Degree, GLWEDirectLinearDiagonalsPrepared, GLWEDirectLinearStage, GLWEDirectLinearStageBackendRef,
        GLWEDirectLinearStageLayout, GLWEDirectLinearStagePrepared, GLWEInfos, GLWESecretToBackendRef, GLWEToBackendMut,
        GLWEToBackendRef, SetK, TorusPrecision,
    },
};

/// Direct weighted-key linear transformation stage on rank-1 standard GLWE ciphertexts.
///
/// Encrypts one weighted RLWE row per diagonal (`D_r * phi_{p_r}(s) / 2^(L * base2k)`) and
/// evaluates the entire stage in one transform-domain dot product and a single normalization.
pub trait GLWEDirectLinear<BE: Backend> {
    /// Scratch bytes required by [`Self::glwe_direct_linear_stage_encrypt_sk`].
    fn glwe_direct_linear_stage_encrypt_sk_tmp_bytes(&self, layout: &GLWEDirectLinearStageLayout) -> usize;

    /// Encrypts the weighted rows of `res` under `sk` for the integer diagonals `diagonals`
    /// (`MatZnx` of shape `(n, num_rows, 1, 1, 1)`).
    #[allow(clippy::too_many_arguments)]
    fn glwe_direct_linear_stage_encrypt_sk<S>(
        &self,
        res: &mut GLWEDirectLinearStage<BE::OwnedBuf, BE::ZnxWord>,
        diagonals: &MatZnxBackendRef<'_, BE, Standard>,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S: GLWESecretToBackendRef<BE, Standard> + GetDistribution;

    /// Opaque prepared byte size for [`GLWEDirectLinearStagePrepared`].
    fn glwe_direct_linear_stage_prepared_bytes_of(&self, layout: &GLWEDirectLinearStageLayout) -> usize;

    /// Allocates an uninitialized backend-owned [`GLWEDirectLinearStagePrepared`].
    fn glwe_direct_linear_stage_prepared_alloc(
        &self,
        layout: &GLWEDirectLinearStageLayout,
    ) -> GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE> {
        let bytes = self.glwe_direct_linear_stage_prepared_bytes_of(layout);
        GLWEDirectLinearStagePrepared::from_data(layout.clone(), BE::alloc_zeroed_bytes(bytes))
    }

    /// Scratch bytes required by [`Self::glwe_direct_linear_stage_prepare`].
    fn glwe_direct_linear_stage_prepare_tmp_bytes(&self, layout: &GLWEDirectLinearStageLayout) -> usize;

    /// Prepares `stage` into the opaque backend representation `res`.
    fn glwe_direct_linear_stage_prepare(
        &self,
        res: &mut GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE>,
        stage: &GLWEDirectLinearStageBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Opaque prepared byte size for [`GLWEDirectLinearDiagonalsPrepared`].
    fn glwe_direct_linear_diagonals_prepared_bytes_of(&self, n: usize, num_rows: usize) -> usize;

    /// Allocates an uninitialized backend-owned [`GLWEDirectLinearDiagonalsPrepared`].
    fn glwe_direct_linear_diagonals_prepared_alloc(
        &self,
        n: Degree,
        base2k: Base2K,
        galois_elements: Vec<i64>,
    ) -> GLWEDirectLinearDiagonalsPrepared<BE::OwnedBuf, BE> {
        let bytes = self.glwe_direct_linear_diagonals_prepared_bytes_of(n.as_usize(), galois_elements.len());
        GLWEDirectLinearDiagonalsPrepared::from_data(n, base2k, galois_elements, BE::alloc_zeroed_bytes(bytes))
    }

    /// Scratch bytes required by [`Self::glwe_direct_linear_diagonals_prepare`].
    fn glwe_direct_linear_diagonals_prepare_tmp_bytes(&self, n: usize, num_rows: usize) -> usize;

    /// Prepares public integer diagonals (`MatZnx` of shape `(n, num_rows, 1, 1, 1)`) into `res`.
    fn glwe_direct_linear_diagonals_prepare(
        &self,
        res: &mut GLWEDirectLinearDiagonalsPrepared<BE::OwnedBuf, BE>,
        diagonals: &MatZnxBackendRef<'_, BE, Standard>,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Scratch bytes required by [`Self::glwe_direct_linear_stage_eval`].
    fn glwe_direct_linear_stage_eval_tmp_bytes<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWEDirectLinearStageLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Evaluates the direct linear stage on canonical rank-1 `a`, writing the result rounded to
    /// `res_k` bits into `res`.
    #[allow(clippy::too_many_arguments)]
    fn glwe_direct_linear_stage_eval<R, A>(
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
