use super::{FFT64Avx, NTT4x30Avx};
use poulpy_ckks::{
    impl_ckks_bootstrapping_reference_full, impl_ckks_ci_ring_map_reference_full, impl_ckks_conjugate_reference_full,
    impl_ckks_dft_matrix_reference_full, impl_ckks_dft_reference_full, impl_ckks_encapsulated_mod_up_reference_full,
    impl_ckks_fold_layout_reference_full, impl_ckks_fold_reference_full, impl_ckks_imag_reference_full,
    impl_ckks_mod_up_first_factor_reference_full, impl_ckks_paco_reference_full, impl_ckks_ship_reference_full,
};

impl_ckks_encapsulated_mod_up_reference_full!(FFT64Avx);
impl_ckks_mod_up_first_factor_reference_full!(FFT64Avx);
impl_ckks_encapsulated_mod_up_reference_full!(NTT4x30Avx);
impl_ckks_mod_up_first_factor_reference_full!(NTT4x30Avx);
#[cfg(feature = "enable-rayon")]
impl_ckks_encapsulated_mod_up_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_mod_up_first_factor_reference_full!(super::NTT4x30AvxRayon);
// `f64` encodes through the AVX2/FMA kernels and `f32` and `Quad` through the
// portable kernels, all on the canonical twiddles. Rust has no specialization, so
// accelerated backends list their precisions explicitly.
macro_rules! select_avx_encoding_transform {
    ($be:ty) => {
        impl ::poulpy_cpu_portable::ckks_encoding::CKKSEncodingTransform<f64> for $be {
            type Fft = super::FFT64AvxEncodingTable;
        }

        impl ::poulpy_cpu_portable::ckks_encoding::CKKSEncodingTransform<f32> for $be {
            type Fft = ::poulpy_cpu_portable::ckks_encoding::EncodingFFTTable<f32>;
        }

        impl ::poulpy_cpu_portable::ckks_encoding::CKKSEncodingTransform<poulpy_ckks::Quad> for $be {
            type Fft = ::poulpy_cpu_portable::ckks_encoding::EncodingFFTTable<poulpy_ckks::Quad>;
        }
    };
}

select_avx_encoding_transform!(FFT64Avx);
select_avx_encoding_transform!(NTT4x30Avx);

poulpy_cpu_portable::impl_cpu_ckks_defaults!(super::FFT64Avx);
impl_ckks_conjugate_reference_full!(super::FFT64Avx);
impl_ckks_imag_reference_full!(super::FFT64Avx);
impl_ckks_bootstrapping_reference_full!(super::FFT64Avx);
impl_ckks_fold_layout_reference_full!(super::FFT64Avx);
impl_ckks_fold_reference_full!(super::FFT64Avx);
impl_ckks_dft_reference_full!(super::FFT64Avx);
impl_ckks_dft_matrix_reference_full!(super::FFT64Avx);
poulpy_cpu_portable::impl_ckks_paco_coeff_encoding!(super::FFT64Avx);
poulpy_cpu_portable::impl_ckks_ship_coeff_encoding!(super::FFT64Avx);
impl_ckks_ci_ring_map_reference_full!(super::FFT64Avx);
impl_ckks_paco_reference_full!(super::FFT64Avx);
impl_ckks_ship_reference_full!(super::FFT64Avx);
poulpy_cpu_portable::impl_cpu_ckks_defaults!(super::NTT4x30Avx, ::poulpy_hal::layouts::ConjugateInvariant);
poulpy_cpu_portable::impl_cpu_ckks_defaults!(
    super::NTT4x30Avx,
    ::poulpy_hal::layouts::Standard,
    without_linear_transformation
);
macro_rules! impl_ntt4x30_ckks_linear_transformation_standard {
    ($be:ty) => {
        unsafe impl ::poulpy_ckks::oep::CKKSLinearTransformationImpl<::poulpy_hal::layouts::Standard> for $be {
            fn ckks_linear_transformation_rhs_prepare_tmp_bytes<P: ::poulpy_core::layouts::GLWEInfos>(
                module: &::poulpy_hal::layouts::Module<Self>,
                pt_infos: &P,
            ) -> usize {
                ::poulpy_ckks::reference::CKKSLinearTransformationReference::<Self, ::poulpy_hal::layouts::Standard>::ckks_linear_transformation_rhs_prepare_tmp_bytes_reference(
                    module, pt_infos,
                )
            }

            fn ckks_linear_transformation_baby_steps_prepare_tmp_bytes<
                C: ::poulpy_ckks::CKKSCtBounds,
                K: ::poulpy_core::layouts::GGLWEInfos,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &C,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                key: &K,
            ) -> usize {
                ::poulpy_ckks::reference::CKKSLinearTransformationReference::<Self, ::poulpy_hal::layouts::Standard>::ckks_linear_transformation_baby_steps_prepare_tmp_bytes_reference(
                    module, ct, plan, key,
                )
            }

            fn ckks_linear_transformation_eval_tmp_bytes<
                C: ::poulpy_ckks::CKKSCtBounds,
                D: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &C,
                diagonal: &D,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize {
                ::poulpy_ckks::reference::CKKSLinearTransformationReference::<Self, ::poulpy_hal::layouts::Standard>::ckks_linear_transformation_eval_tmp_bytes_reference(
                    module, ct, diagonal, plan, tsk, key,
                )
            }

            fn ckks_linear_transformation_eval_streamed_tmp_bytes<
                C: ::poulpy_ckks::CKKSCtBounds,
                D: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &C,
                diagonal: &D,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize {
                ::poulpy_ckks::reference::CKKSLinearTransformationReference::<Self, ::poulpy_hal::layouts::Standard>::ckks_linear_transformation_eval_streamed_tmp_bytes_reference(
                    module, ct, diagonal, plan, tsk, key,
                )
            }

            fn ckks_linear_transformation_eval_sum_tmp_bytes<
                C: ::poulpy_ckks::CKKSCtBounds,
                D: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &C,
                diagonal: &D,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize {
                ::poulpy_ckks::reference::CKKSLinearTransformationReference::<Self, ::poulpy_hal::layouts::Standard>::ckks_linear_transformation_eval_sum_tmp_bytes_reference(
                    module, ct, diagonal, plan, tsk, key,
                )
            }

            fn ckks_linear_transformation_eval_sum_streamed_tmp_bytes<
                C: ::poulpy_ckks::CKKSCtBounds,
                D: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &C,
                diagonal: &D,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize {
                ::poulpy_ckks::reference::CKKSLinearTransformationReference::<Self, ::poulpy_hal::layouts::Standard>::ckks_linear_transformation_eval_sum_streamed_tmp_bytes_reference(
                    module, ct, diagonal, plan, tsk, key,
                )
            }

            fn ckks_linear_transformation_rhs_prepare<P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                prepared: &mut ::poulpy_core::LinearTransformationPrepared<Self, ::poulpy_hal::layouts::Standard>,
                lt: &::poulpy_core::LinearTransformation<P>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> ::poulpy_ckks::CKKSResult<()>
            where
                P: ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::Standard> + ::poulpy_ckks::CKKSCtBounds,
            {
                ::poulpy_ckks::reference::CKKSLinearTransformationReference::<Self, ::poulpy_hal::layouts::Standard>::ckks_linear_transformation_rhs_prepare_reference(
                    module, prepared, lt, scratch,
                )
            }

            fn ckks_linear_transformation_baby_steps_prepare<
                Src,
                H,
                L: ::poulpy_core::layouts::BabyStepOperand<Self, ::poulpy_hal::layouts::Standard>,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                babies: &mut ::poulpy_core::LinearTransformationBabySteps<Self, ::poulpy_hal::layouts::Standard, L>,
                src: &Src,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> ::poulpy_ckks::CKKSResult<()>
            where
                Src: ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::Standard> + ::poulpy_ckks::CKKSCtBounds,
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self, ::poulpy_hal::layouts::Standard>,
            {
                ::poulpy_ckks::reference::CKKSLinearTransformationReference::<Self, ::poulpy_hal::layouts::Standard>::ckks_linear_transformation_baby_steps_prepare_reference(
                    module, babies, src, keys, scratch,
                )
            }

            fn ckks_linear_transformation_eval_into<
                Dst,
                Src,
                P,
                H,
                L: ::poulpy_core::layouts::BabyStepOperand<Self, ::poulpy_hal::layouts::Standard>,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut Dst,
                src: &Src,
                babies: &::poulpy_core::LinearTransformationBabySteps<Self, ::poulpy_hal::layouts::Standard, L>,
                lt: &::poulpy_core::LinearTransformation<P>,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> ::poulpy_ckks::CKKSResult<()>
            where
                Dst: ::poulpy_core::layouts::GLWEToBackendMut<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_ckks::CKKSCtBounds
                    + ::poulpy_ckks::SetCKKSInfos,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::Standard> + ::poulpy_ckks::CKKSCtBounds,
                P: ::poulpy_core::GLWEDiagonalProd<Self, ::poulpy_hal::layouts::Standard> + ::poulpy_ckks::api::LtDiagonalMeta,
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GetTensorKey<Self, ::poulpy_hal::layouts::Standard>,
            {
                ::poulpy_ckks::reference::CKKSLinearTransformationReference::<Self, ::poulpy_hal::layouts::Standard>::ckks_linear_transformation_eval_into_reference(
                    module, dst, src, babies, lt, keys, scratch,
                )
            }

            fn ckks_linear_transformation_eval_sum_into<
                Dst,
                Src,
                P,
                H,
                L: ::poulpy_core::layouts::BabyStepOperand<Self, ::poulpy_hal::layouts::Standard>,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut Dst,
                srcs: &[&Src],
                babies: &[&::poulpy_core::LinearTransformationBabySteps<Self, ::poulpy_hal::layouts::Standard, L>],
                lts: &[&::poulpy_core::LinearTransformation<P>],
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> ::poulpy_ckks::CKKSResult<()>
            where
                Dst: ::poulpy_core::layouts::GLWEToBackendMut<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_ckks::CKKSCtBounds
                    + ::poulpy_ckks::SetCKKSInfos,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::Standard> + ::poulpy_ckks::CKKSCtBounds,
                P: ::poulpy_core::GLWEDiagonalProd<Self, ::poulpy_hal::layouts::Standard> + ::poulpy_ckks::api::LtDiagonalMeta,
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GetTensorKey<Self, ::poulpy_hal::layouts::Standard>,
            {
                ::poulpy_ckks::reference::CKKSLinearTransformationReference::<Self, ::poulpy_hal::layouts::Standard>::ckks_linear_transformation_eval_sum_into_reference(
                    module, dst, srcs, babies, lts, keys, scratch,
                )
            }

            fn ckks_linear_transformation_eval_self_tmp_bytes<C, D, K, T>(
                module: &::poulpy_hal::layouts::Module<Self>,
                streamed: bool,
                ct: &C,
                diagonal: &D,
                plan: &::poulpy_core::layouts::LinearTransformationPlan,
                tsk: &T,
                key: &K,
            ) -> usize
            where
                C: ::poulpy_ckks::CKKSCtBounds,
                D: ::poulpy_core::layouts::GLWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
                T: ::poulpy_core::layouts::GGLWEInfos,
            {
                let derived = ::poulpy_ckks::oep::ckks_linear_transformation_eval_self_tmp_bytes_derived::<
                    Self,
                    C,
                    D,
                    K,
                    T,
                    ::poulpy_hal::layouts::Standard,
                >(module, streamed, ct, diagonal, plan, tsk, key);
                let fast = super::ntt4x30::wide_c2s::eval_self_fast_tmp_bytes(module, streamed, ct, diagonal, plan, key);
                derived.max(fast)
            }

            fn ckks_linear_transformation_eval_self_into<Dst, Src, P, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut Dst,
                src: &Src,
                lt: &::poulpy_core::LinearTransformation<P>,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> ::poulpy_ckks::CKKSResult<()>
            where
                Dst: ::poulpy_core::layouts::GLWEToBackendMut<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_ckks::CKKSCtBounds
                    + ::poulpy_ckks::SetCKKSInfos,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::Standard> + ::poulpy_ckks::CKKSCtBounds,
                P: ::poulpy_core::GLWEDiagonalProd<Self, ::poulpy_hal::layouts::Standard> + ::poulpy_ckks::api::LtDiagonalMeta,
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GetTensorKey<Self, ::poulpy_hal::layouts::Standard>,
            {
                if super::ntt4x30::wide_c2s::try_eval_self_into(module, dst, src, lt, keys, scratch) {
                    return Ok(());
                }
                ::poulpy_ckks::oep::ckks_linear_transformation_eval_self_into_derived(module, dst, src, lt, keys, scratch)
            }

            fn ckks_linear_transformation_eval_self_assign<Dst, P, H>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut Dst,
                lt: &::poulpy_core::LinearTransformation<P>,
                keys: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> ::poulpy_ckks::CKKSResult<()>
            where
                Dst: ::poulpy_core::layouts::GLWEToBackendMut<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_ckks::CKKSCtBounds
                    + ::poulpy_ckks::SetCKKSInfos,
                P: ::poulpy_core::GLWEDiagonalProd<Self, ::poulpy_hal::layouts::Standard> + ::poulpy_ckks::api::LtDiagonalMeta,
                H: ::poulpy_core::layouts::GetAutomorphismKey<Self, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GetTensorKey<Self, ::poulpy_hal::layouts::Standard>,
            {
                if super::ntt4x30::wide_c2s::try_eval_self_assign(module, dst, lt, keys, scratch) {
                    return Ok(());
                }
                ::poulpy_ckks::oep::ckks_linear_transformation_eval_self_assign_derived(module, dst, lt, keys, scratch)
            }
        }
    };
}
impl_ntt4x30_ckks_linear_transformation_standard!(super::NTT4x30Avx);
impl_ckks_conjugate_reference_full!(super::NTT4x30Avx);
impl_ckks_imag_reference_full!(super::NTT4x30Avx);
impl_ckks_bootstrapping_reference_full!(super::NTT4x30Avx);
impl_ckks_fold_layout_reference_full!(super::NTT4x30Avx);
impl_ckks_fold_reference_full!(super::NTT4x30Avx);
impl_ckks_dft_reference_full!(super::NTT4x30Avx);
impl_ckks_dft_matrix_reference_full!(super::NTT4x30Avx);
poulpy_cpu_portable::impl_ckks_paco_coeff_encoding!(super::NTT4x30Avx);
poulpy_cpu_portable::impl_ckks_ship_coeff_encoding!(super::NTT4x30Avx);
impl_ckks_ci_ring_map_reference_full!(super::NTT4x30Avx);
impl_ckks_paco_reference_full!(super::NTT4x30Avx);
impl_ckks_ship_reference_full!(super::NTT4x30Avx);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_ckks_defaults!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_conjugate_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_imag_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_bootstrapping_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_fold_layout_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_fold_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_dft_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_dft_matrix_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_ckks_paco_coeff_encoding!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_ckks_ship_coeff_encoding!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_ci_ring_map_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_paco_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_ship_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_ckks_defaults!(super::NTT4x30AvxRayon, ::poulpy_hal::layouts::ConjugateInvariant);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_cpu_ckks_defaults!(
    super::NTT4x30AvxRayon,
    ::poulpy_hal::layouts::Standard,
    without_linear_transformation
);
#[cfg(feature = "enable-rayon")]
impl_ntt4x30_ckks_linear_transformation_standard!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_conjugate_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_imag_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_bootstrapping_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_fold_layout_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_fold_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_dft_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_dft_matrix_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_ckks_paco_coeff_encoding!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
poulpy_cpu_portable::impl_ckks_ship_coeff_encoding!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_ci_ring_map_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_paco_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_ship_reference_full!(super::NTT4x30AvxRayon);
#[cfg(feature = "enable-rayon")]
select_avx_encoding_transform!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_encapsulated_mod_up_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
impl_ckks_mod_up_first_factor_reference_full!(super::FFT64AvxRayon);
#[cfg(feature = "enable-rayon")]
select_avx_encoding_transform!(super::NTT4x30AvxRayon);
