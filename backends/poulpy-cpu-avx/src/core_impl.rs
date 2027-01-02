use super::{FFT64Avx, NTT4x30Avx};
#[cfg(feature = "enable-rayon")]
use super::{FFT64AvxRayon, NTT4x30AvxRayon};
use poulpy_core::{
    impl_gglwe_product_digits_strided_reference_full, impl_glwe_tensoring_reference_full, oep::GGLWEProductDigitsStridedImpl,
};
use poulpy_cpu_portable::{
    impl_ntt4x30_gadget_product,
    kernels::{
        ntt4x30::{
            NttDFTExecute,
            ntt::{NttTable, NttTableInv},
            primes::Primes30,
        },
        znx::ZnxAutomorphism,
    },
};
use poulpy_hal::{execution::SerialTaskExecutor, layouts::Ring};

impl_glwe_tensoring_reference_full!(FFT64Avx);
impl_glwe_tensoring_reference_full!(
    NTT4x30Avx,
    poulpy_hal::layouts::Standard,
    square: crate::ntt4x30::square::prepare,
    crate::ntt4x30::square::columns
);
impl_glwe_tensoring_reference_full!(
    NTT4x30Avx,
    poulpy_hal::layouts::ConjugateInvariant,
    square: crate::ntt4x30::square::prepare,
    crate::ntt4x30::square::columns,
    one_pass: crate::ntt4x30::tensor_fused::glwe_mul_relinearize_ci,
    crate::ntt4x30::tensor_fused::glwe_mul_relinearize_assign_ci,
    crate::ntt4x30::tensor_fused::glwe_square_relinearize_ci,
    crate::ntt4x30::tensor_fused::glwe_square_relinearize_assign_ci
);
#[cfg(feature = "enable-rayon")]
impl_glwe_tensoring_reference_full!(FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_glwe_tensoring_reference_full!(
    NTT4x30AvxRayon,
    poulpy_hal::layouts::Standard,
    square: crate::ntt4x30::square::prepare,
    crate::ntt4x30::square::columns
);
#[cfg(feature = "enable-rayon")]
impl_glwe_tensoring_reference_full!(
    NTT4x30AvxRayon,
    poulpy_hal::layouts::ConjugateInvariant,
    square: crate::ntt4x30::square::prepare,
    crate::ntt4x30::square::columns,
    one_pass: crate::ntt4x30::tensor_fused::glwe_mul_relinearize_ci,
    crate::ntt4x30::tensor_fused::glwe_mul_relinearize_assign_ci,
    crate::ntt4x30::tensor_fused::glwe_square_relinearize_ci,
    crate::ntt4x30::tensor_fused::glwe_square_relinearize_assign_ci
);
impl_gglwe_product_digits_strided_reference_full!(FFT64Avx);
#[cfg(feature = "enable-rayon")]
impl_gglwe_product_digits_strided_reference_full!(FFT64AvxRayon);

// SAFETY: the shared drivers reproduce the reference product and its scratch checks,
// and the packed NTT kernels validate their operand spans before writing.
unsafe impl<Rg: Ring> GGLWEProductDigitsStridedImpl<Rg> for NTT4x30Avx
where
    Self: NttDFTExecute<NttTable<Primes30, Rg>> + NttDFTExecute<NttTableInv<Primes30, Rg>> + ZnxAutomorphism<Rg>,
{
    impl_ntt4x30_gadget_product!(Rg, NTT4x30Avx, SerialTaskExecutor, 1);
}

poulpy_cpu_portable::impl_cpu_core_defaults!(super::FFT64Avx);
::poulpy_core::impl_conversion_reference_full!(super::FFT64Avx);
::poulpy_core::impl_lwe_keyswitch_reference_full!(super::FFT64Avx);
::poulpy_core::impl_lwe_key_encryption_reference_full!(super::FFT64Avx);
::poulpy_core::impl_lwe_key_preparation_derived_full!(super::FFT64Avx);
::poulpy_core::impl_lwe_key_decompression_derived_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_pack_derived_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_rotate_reference_full!(super::FFT64Avx);
::poulpy_core::impl_ggsw_rotate_derived_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_mul_monomial_sum_derived_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_ci_conversion_reference_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_direct_linear_reference_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_keyswitch_batch_reference_full!(super::FFT64Avx);
::poulpy_core::impl_glwe_ci_weighted_conversion_reference_full!(super::FFT64Avx);
poulpy_cpu_portable::impl_cpu_core_defaults!(super::NTT4x30Avx);
::poulpy_core::impl_conversion_reference_full!(super::NTT4x30Avx);
::poulpy_core::impl_lwe_keyswitch_reference_full!(super::NTT4x30Avx);
::poulpy_core::impl_lwe_key_encryption_reference_full!(super::NTT4x30Avx);
::poulpy_core::impl_lwe_key_preparation_derived_full!(super::NTT4x30Avx);
::poulpy_core::impl_lwe_key_decompression_derived_full!(super::NTT4x30Avx);
::poulpy_core::impl_glwe_pack_derived_full!(super::NTT4x30Avx);
::poulpy_core::impl_glwe_rotate_reference_full!(super::NTT4x30Avx);
::poulpy_core::impl_ggsw_rotate_derived_full!(super::NTT4x30Avx);
::poulpy_core::impl_glwe_mul_monomial_sum_derived_full!(super::NTT4x30Avx);
::poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(super::NTT4x30Avx);
::poulpy_core::impl_glwe_ci_conversion_reference_full!(super::NTT4x30Avx);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_core_defaults!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_conversion_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_keyswitch_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_encryption_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_preparation_derived_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_decompression_derived_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_pack_derived_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_rotate_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_ggsw_rotate_derived_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_mul_monomial_sum_derived_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_ci_conversion_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_direct_linear_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_keyswitch_batch_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_ci_weighted_conversion_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_core_defaults!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_conversion_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_keyswitch_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_encryption_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_preparation_derived_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_lwe_key_decompression_derived_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_pack_derived_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_rotate_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_ggsw_rotate_derived_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_mul_monomial_sum_derived_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
::poulpy_core::impl_glwe_ci_conversion_reference_full!(super::NTT4x30AvxRayon);

macro_rules! impl_ntt4x30_avx_core_overrides {
    ($be:ty, $exec:ty) => {
        // SAFETY: the AVX2 direct-linear override validates all preconditions before writing
        // and reproduces `GLWEDirectLinearReference` bit for bit.
        unsafe impl ::poulpy_core::oep::GLWEDirectLinearImpl for $be {
            fn glwe_direct_linear_stage_encrypt_sk_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<Self>,
                layout: &::poulpy_core::layouts::GLWEDirectLinearStageLayout,
            ) -> usize {
                crate::ntt4x30::direct_linear::stage_encrypt_sk_tmp_bytes(module, layout)
            }

            fn glwe_direct_linear_stage_encrypt_sk<S>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut ::poulpy_core::layouts::GLWEDirectLinearStage<Self::OwnedBuf, Self::ZnxWord>,
                diagonals: &::poulpy_hal::layouts::MatZnxBackendRef<'_, Self, ::poulpy_hal::layouts::Standard>,
                sk: &S,
                source_xe: &mut ::poulpy_hal::source::Source,
                source_xa: &mut ::poulpy_hal::source::Source,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) where
                S: ::poulpy_core::layouts::GLWESecretToBackendRef<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::GetDistribution,
            {
                crate::ntt4x30::direct_linear::stage_encrypt_sk(module, res, diagonals, sk, source_xe, source_xa, scratch);
            }

            fn glwe_direct_linear_stage_prepared_bytes_of(
                module: &::poulpy_hal::layouts::Module<Self>,
                layout: &::poulpy_core::layouts::GLWEDirectLinearStageLayout,
            ) -> usize {
                crate::ntt4x30::direct_linear::stage_prepared_bytes_of(module, layout)
            }

            fn glwe_direct_linear_stage_prepare_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<Self>,
                layout: &::poulpy_core::layouts::GLWEDirectLinearStageLayout,
            ) -> usize {
                crate::ntt4x30::direct_linear::stage_prepare_tmp_bytes(module, layout)
            }

            fn glwe_direct_linear_stage_prepare(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut ::poulpy_core::layouts::GLWEDirectLinearStagePrepared<Self::OwnedBuf, Self>,
                stage: &::poulpy_core::layouts::GLWEDirectLinearStageBackendRef<'_, Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) {
                crate::ntt4x30::direct_linear::stage_prepare::<Self, $exec>(module, res, stage, scratch);
            }

            fn glwe_direct_linear_diagonals_prepared_bytes_of(
                module: &::poulpy_hal::layouts::Module<Self>,
                n: usize,
                num_rows: usize,
            ) -> usize {
                crate::ntt4x30::direct_linear::diagonals_prepared_bytes_of(module, n, num_rows)
            }

            fn glwe_direct_linear_diagonals_prepare_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<Self>,
                n: usize,
                num_rows: usize,
            ) -> usize {
                crate::ntt4x30::direct_linear::diagonals_prepare_tmp_bytes(module, n, num_rows)
            }

            fn glwe_direct_linear_diagonals_prepare(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut ::poulpy_core::layouts::GLWEDirectLinearDiagonalsPrepared<Self::OwnedBuf, Self>,
                diagonals: &::poulpy_hal::layouts::MatZnxBackendRef<'_, Self, ::poulpy_hal::layouts::Standard>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) {
                crate::ntt4x30::direct_linear::diagonals_prepare::<Self, $exec>(module, res, diagonals, scratch);
            }

            fn glwe_direct_linear_stage_eval_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                layout: &::poulpy_core::layouts::GLWEDirectLinearStageLayout,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                crate::ntt4x30::direct_linear::stage_eval_tmp_bytes(module, res_infos, a_infos, layout)
            }

            fn glwe_direct_linear_stage_eval<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                a: &A,
                diagonals: &::poulpy_core::layouts::GLWEDirectLinearDiagonalsPrepared<Self::OwnedBuf, Self>,
                stage: &::poulpy_core::layouts::GLWEDirectLinearStagePrepared<Self::OwnedBuf, Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GLWEInfos
                    + ::poulpy_core::layouts::SetK,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GLWEInfos,
            {
                crate::ntt4x30::direct_linear::stage_eval::<Self, $exec, R, A>(module, res, res_k, a, diagonals, stage, scratch);
            }
        }

        // SAFETY: the AVX2 keyswitch-batch override validates all preconditions before writing
        // and reproduces `GLWEKeyswitchBatchReference` bit for bit.
        unsafe impl ::poulpy_core::oep::GLWEKeyswitchBatchImpl for $be {
            fn glwe_keyswitch_batch_prepared_bytes_of(
                module: &::poulpy_hal::layouts::Module<Self>,
                key_layout: &::poulpy_core::layouts::GLWESwitchingKeyLayout,
                num_keys: usize,
            ) -> usize {
                crate::ntt4x30::keyswitch_batch::prepared_bytes_of(module, key_layout, num_keys)
            }

            fn glwe_keyswitch_batch_prepare_row_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<Self>,
                key_layout: &::poulpy_core::layouts::GLWESwitchingKeyLayout,
            ) -> usize {
                crate::ntt4x30::keyswitch_batch::prepare_row_tmp_bytes(module, key_layout)
            }

            fn glwe_keyswitch_batch_prepare_row(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut ::poulpy_core::layouts::GLWEKeyswitchBatchPrepared<Self::OwnedBuf, Self>,
                row: usize,
                key: &::poulpy_core::layouts::GGLWEBackendRef<'_, Self, ::poulpy_hal::layouts::Standard>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) {
                crate::ntt4x30::keyswitch_batch::prepare_row::<Self, $exec>(module, res, row, key, scratch);
            }

            fn glwe_keyswitch_batch_eval_tmp_bytes<R>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                key_layout: &::poulpy_core::layouts::GLWESwitchingKeyLayout,
                num_keys: usize,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
            {
                crate::ntt4x30::keyswitch_batch::eval_tmp_bytes(module, res_infos, key_layout, num_keys)
            }

            fn glwe_keyswitch_batch_eval<R>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                masks: &::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, ::poulpy_hal::layouts::Standard>,
                addend_body: Option<&::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, ::poulpy_hal::layouts::Standard>>,
                batch: &::poulpy_core::layouts::GLWEKeyswitchBatchPrepared<Self::OwnedBuf, Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GLWEInfos
                    + ::poulpy_core::layouts::SetK,
            {
                crate::ntt4x30::keyswitch_batch::eval::<Self, $exec, R>(module, res, res_k, masks, addend_body, batch, scratch);
            }
        }

        // SAFETY: the AVX2 weighted CI conversion override validates all preconditions before
        // writing and reproduces `GLWECIWeightedConversionReference` bit for bit.
        unsafe impl ::poulpy_core::oep::GLWECIWeightedConversionImpl for $be {
            fn glwe_ci_weighted_trace_prepared_bytes_of(
                module: &::poulpy_hal::layouts::Module<Self>,
                layout: &::poulpy_core::layouts::GLWECIWeightedTraceLayout,
            ) -> (usize, usize) {
                crate::ntt4x30::ci_weighted::trace_prepared_bytes_of(module, layout)
            }

            fn glwe_ci_weighted_trace_prepare_term_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<Self>,
                key_layout: &::poulpy_core::layouts::GLWESwitchingKeyLayout,
            ) -> usize {
                crate::ntt4x30::ci_weighted::trace_prepare_term_tmp_bytes(module, key_layout)
            }

            fn glwe_ci_weighted_trace_prepare_term<P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut ::poulpy_core::layouts::GLWECIWeightedTracePrepared<Self::OwnedBuf, Self>,
                term: usize,
                key: &::poulpy_core::layouts::GGLWEBackendRef<'_, Self, ::poulpy_hal::layouts::Standard>,
                weight_pt: &P,
                weight_int: &::poulpy_hal::layouts::ScalarZnxBackendRef<'_, Self, ::poulpy_hal::layouts::Standard>,
                encoded_k: usize,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) where
                P: ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::IntPolyInfos
                    + ::poulpy_core::layouts::GLWEInfos,
            {
                crate::ntt4x30::ci_weighted::trace_prepare_term::<Self, $exec, P>(
                    module, res, term, key, weight_pt, weight_int, encoded_k, scratch,
                );
            }

            fn glwe_ci_weighted_trace_eval_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                layout: &::poulpy_core::layouts::GLWECIWeightedTraceLayout,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                crate::ntt4x30::ci_weighted::trace_eval_tmp_bytes(module, res_infos, a_infos, layout)
            }

            fn glwe_ci_weighted_trace_eval<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                a: &A,
                prep: &::poulpy_core::layouts::GLWECIWeightedTracePrepared<Self::OwnedBuf, Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<Self, ::poulpy_hal::layouts::ConjugateInvariant>
                    + ::poulpy_core::layouts::GLWEInfos
                    + ::poulpy_core::layouts::SetK,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GLWEInfos,
            {
                crate::ntt4x30::ci_weighted::trace_eval::<Self, $exec, R, A>(module, res, res_k, a, prep, scratch);
            }

            fn glwe_ci_weighted_embed_prepared_bytes_of(
                module: &::poulpy_hal::layouts::Module<Self>,
                layout: &::poulpy_core::layouts::GLWECIWeightedEmbedLayout,
            ) -> (usize, usize) {
                crate::ntt4x30::ci_weighted::embed_prepared_bytes_of(module, layout)
            }

            fn glwe_ci_weighted_embed_prepare_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<Self>,
                key_layout: &::poulpy_core::layouts::GLWESwitchingKeyLayout,
            ) -> usize {
                crate::ntt4x30::ci_weighted::embed_prepare_tmp_bytes(module, key_layout)
            }

            fn glwe_ci_weighted_embed_prepare<P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut ::poulpy_core::layouts::GLWECIWeightedEmbedPrepared<Self::OwnedBuf, Self>,
                key: &::poulpy_core::layouts::GGLWEBackendRef<'_, Self, ::poulpy_hal::layouts::Standard>,
                weight_pt: &P,
                weight_int: &::poulpy_hal::layouts::ScalarZnxBackendRef<'_, Self, ::poulpy_hal::layouts::Standard>,
                encoded_k: usize,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) where
                P: ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::IntPolyInfos
                    + ::poulpy_core::layouts::GLWEInfos,
            {
                crate::ntt4x30::ci_weighted::embed_prepare::<Self, $exec, P>(
                    module, res, key, weight_pt, weight_int, encoded_k, scratch,
                );
            }

            fn glwe_ci_weighted_embed_eval_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                layout: &::poulpy_core::layouts::GLWECIWeightedEmbedLayout,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                crate::ntt4x30::ci_weighted::embed_eval_tmp_bytes(module, res_infos, a_infos, layout)
            }

            fn glwe_ci_weighted_embed_eval<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                a: &A,
                prep: &::poulpy_core::layouts::GLWECIWeightedEmbedPrepared<Self::OwnedBuf, Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GLWEInfos
                    + ::poulpy_core::layouts::SetK,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::ConjugateInvariant>
                    + ::poulpy_core::layouts::GLWEInfos,
            {
                crate::ntt4x30::ci_weighted::embed_eval::<Self, $exec, R, A>(module, res, res_k, a, prep, scratch);
            }
        }
    };
}

impl_ntt4x30_avx_core_overrides!(super::NTT4x30Avx, SerialTaskExecutor);
#[cfg(feature = "enable-rayon")]
impl_ntt4x30_avx_core_overrides!(super::NTT4x30AvxRayon, poulpy_cpu_rayon::RayonTaskExecutor);
