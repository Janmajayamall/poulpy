use poulpy_hal::{
    layouts::{Backend, MatZnxBackendRef, Module, ScratchArena, Standard},
    source::Source,
};

use crate::{
    GetDistribution,
    api::GLWEDirectLinear,
    layouts::{
        GLWEDirectLinearDiagonalsPrepared, GLWEDirectLinearStage, GLWEDirectLinearStageBackendRef, GLWEDirectLinearStageLayout,
        GLWEDirectLinearStagePrepared, GLWEInfos, GLWESecretToBackendRef, GLWEToBackendMut, GLWEToBackendRef, SetK,
        TorusPrecision,
    },
    oep::GLWEDirectLinearImpl,
};

impl<BE: Backend + GLWEDirectLinearImpl> GLWEDirectLinear<BE> for Module<BE> {
    fn glwe_direct_linear_stage_encrypt_sk_tmp_bytes(&self, layout: &GLWEDirectLinearStageLayout) -> usize {
        BE::glwe_direct_linear_stage_encrypt_sk_tmp_bytes(self, layout)
    }

    fn glwe_direct_linear_stage_encrypt_sk<S>(
        &self,
        res: &mut GLWEDirectLinearStage<BE::OwnedBuf, BE::ZnxWord>,
        diagonals: &MatZnxBackendRef<'_, BE, Standard>,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S: GLWESecretToBackendRef<BE, Standard> + GetDistribution,
    {
        BE::glwe_direct_linear_stage_encrypt_sk(self, res, diagonals, sk, source_xe, source_xa, scratch)
    }

    fn glwe_direct_linear_stage_prepared_bytes_of(&self, layout: &GLWEDirectLinearStageLayout) -> usize {
        BE::glwe_direct_linear_stage_prepared_bytes_of(self, layout)
    }

    fn glwe_direct_linear_stage_prepare_tmp_bytes(&self, layout: &GLWEDirectLinearStageLayout) -> usize {
        BE::glwe_direct_linear_stage_prepare_tmp_bytes(self, layout)
    }

    fn glwe_direct_linear_stage_prepare(
        &self,
        res: &mut GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE>,
        stage: &GLWEDirectLinearStageBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::glwe_direct_linear_stage_prepare(self, res, stage, scratch)
    }

    fn glwe_direct_linear_diagonals_prepared_bytes_of(&self, n: usize, num_rows: usize) -> usize {
        BE::glwe_direct_linear_diagonals_prepared_bytes_of(self, n, num_rows)
    }

    fn glwe_direct_linear_diagonals_prepare_tmp_bytes(&self, n: usize, num_rows: usize) -> usize {
        BE::glwe_direct_linear_diagonals_prepare_tmp_bytes(self, n, num_rows)
    }

    fn glwe_direct_linear_diagonals_prepare(
        &self,
        res: &mut GLWEDirectLinearDiagonalsPrepared<BE::OwnedBuf, BE>,
        diagonals: &MatZnxBackendRef<'_, BE, Standard>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::glwe_direct_linear_diagonals_prepare(self, res, diagonals, scratch)
    }

    fn glwe_direct_linear_stage_eval_tmp_bytes<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        layout: &GLWEDirectLinearStageLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::glwe_direct_linear_stage_eval_tmp_bytes(self, res_infos, a_infos, layout)
    }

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
        A: GLWEToBackendRef<BE, Standard> + GLWEInfos,
    {
        BE::glwe_direct_linear_stage_eval(self, res, res_k, a, diagonals, stage, scratch)
    }
}
