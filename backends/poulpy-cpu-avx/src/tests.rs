#[cfg(feature = "enable-blas")]
mod blas_tests;
#[cfg(feature = "enable-ckks")]
mod ckks_tests;
#[cfg(feature = "enable-gbfv")]
mod gbfv_tests;
#[cfg(feature = "enable-ckks")]
mod libm_tests;
mod prng_parity;

pub(crate) use poulpy_cpu_portable::test_suite::bounded_emulation_params;

#[test]
fn glwe_mul_plain_plaintext_degree() {
    use poulpy_core::test_suite::noise::glwe_tensor::test_glwe_mul_plain_plaintext_degree;
    use poulpy_hal::{
        layouts::{Module, Standard},
        test_suite::TestParams,
    };

    let params = |base2k| TestParams {
        size: 256,
        base2k,
        n: 256,
    };
    test_glwe_mul_plain_plaintext_degree::<_, Standard>(&params(17), &Module::<crate::FFT64Avx>::new(256));
    test_glwe_mul_plain_plaintext_degree::<_, Standard>(&params(52), &Module::<crate::NTT4x30Avx>::new(256));
}

#[test]
fn glwe_copy() {
    use poulpy_core::test_suite::copy::test_glwe_copy;
    use poulpy_hal::{layouts::Module, test_suite::TestParams};

    let fft = TestParams {
        size: 256,
        base2k: 17,
        n: 256,
    };
    let ntt = TestParams {
        size: 256,
        base2k: 52,
        n: 256,
    };
    test_glwe_copy(&fft, &Module::<crate::FFT64Avx>::new(256));
    test_glwe_copy(&ntt, &Module::<crate::NTT4x30Avx>::new(256));
    #[cfg(feature = "enable-rayon")]
    {
        test_glwe_copy(&fft, &Module::<crate::FFT64AvxRayon>::new(256));
        test_glwe_copy(&ntt, &Module::<crate::NTT4x30AvxRayon>::new(256));
    }
}

// The fused NTT4x30 gadget product at the bootstrap degree.
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_full_degree,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx,
    params = TestParams { size: 1<<16, base2k: 50, n: 1<<16 },
    tests = {
        gglwe_product_digits_strided => poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_full_degree_rayon,
    backend_ref = crate::NTT4x30Avx,
    backend_test = crate::NTT4x30AvxRayon,
    params = TestParams { size: 1<<16, base2k: 50, n: 1<<16 },
    tests = {
        gglwe_product_digits_strided => poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity,
    }
}

poulpy_core::core_parity_test_suite! {
    mod core_parity_fft64,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Avx,
    // computes at the module degree, no sweep
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 17, n: 1<<8 }, 64),
    tests = {
        glwe_keyswitch => poulpy_core::test_suite::parity::test_glwe_keyswitch_parity,
        glwe_keyswitch_dft_add => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_add_parity,
        glwe_keyswitch_dft_sum => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_sum_parity,
        gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
        gglwe_products_sum => poulpy_core::test_suite::parity::test_gglwe_products_sum_parity,
        glwe_keyswitch_assign => poulpy_core::test_suite::parity::test_glwe_keyswitch_assign_parity,
        gglwe_keyswitch => poulpy_core::test_suite::parity::test_gglwe_keyswitch_parity,
        glwe_automorphism => poulpy_core::test_suite::parity::test_glwe_automorphism_parity,
        glwe_external_product => poulpy_core::test_suite::parity::test_glwe_external_product_parity,
        glwe_copy_zero => poulpy_core::test_suite::parity::test_glwe_copy_zero_parity,
        glwe_extract_int => poulpy_core::test_suite::parity::test_glwe_extract_int_parity,
        glwe_multiplication => poulpy_core::test_suite::parity::test_glwe_multiplication_parity,
        glwe_mul_plain_plaintext_degree => poulpy_core::test_suite::parity::test_glwe_mul_plain_plaintext_degree_parity,
        glwe_mul_plain_sum => poulpy_core::test_suite::parity::test_glwe_mul_plain_sum_parity,
        gadget_external_product => poulpy_core::test_suite::parity::test_gadget_external_product_parity,
        gadget_conversion => poulpy_core::test_suite::parity::test_gadget_conversion_parity,
        gglwe_product_digits_strided => poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity,
        glwe_eval_factored => poulpy_core::test_suite::parity::test_glwe_eval_factored_parity,
        glwe_trace => poulpy_core::test_suite::parity::test_glwe_trace_parity,
        tensor_relinearize_decrypt => poulpy_core::test_suite::parity::test_tensor_relinearize_decrypt_parity,
        linear_transformation => poulpy_core::test_suite::parity::test_linear_transformation_parity,
        linear_transformation_powers_of_two => poulpy_core::test_suite::parity::test_linear_transformation_powers_of_two_parity,
        preparation => poulpy_core::test_suite::parity::test_preparation_contract,
        glwe_add => poulpy_core::test_suite::parity::test_glwe_add_parity,
        glwe_sub => poulpy_core::test_suite::parity::test_glwe_sub_parity,
        glwe_negate => poulpy_core::test_suite::parity::test_glwe_negate_parity,
        glwe_normalize => poulpy_core::test_suite::parity::test_glwe_normalize_parity,
        glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
        glwe_shift => poulpy_core::test_suite::parity::test_glwe_shift_parity,
    },
    ring_free_tests = {
        glwe_mul_xp_minus_one => poulpy_core::test_suite::parity::test_glwe_mul_xp_minus_one_parity,
        ggsw_rotate => poulpy_core::test_suite::parity::test_ggsw_rotate_parity,
        lwe_conversion => poulpy_core::test_suite::parity::test_lwe_conversion_parity,
        trace_packing => poulpy_core::test_suite::parity::test_trace_packing_parity,
        glwe_rotate => poulpy_core::test_suite::parity::test_glwe_rotate_parity,
        glwe_mul_monomial_sum => poulpy_core::test_suite::parity::test_glwe_mul_monomial_sum_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_fft64_rayon,
    // The serial backend is validated above; this edge checks the Rayon implementation.
    backend_ref = crate::FFT64Avx,
    backend_test = crate::FFT64AvxRayon,
    // computes at the module degree, no sweep
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 17, n: 1<<8 }, 64),
    shapes = poulpy_core::test_suite::parity::ParityShapes { unaligned_digits: false, ..Default::default() },
    tests = {
        glwe_keyswitch => poulpy_core::test_suite::parity::test_glwe_keyswitch_parity,
        glwe_keyswitch_dft_add => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_add_parity,
        glwe_keyswitch_dft_sum => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_sum_parity,
        gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
        gglwe_products_sum => poulpy_core::test_suite::parity::test_gglwe_products_sum_parity,
        glwe_keyswitch_assign => poulpy_core::test_suite::parity::test_glwe_keyswitch_assign_parity,
        gglwe_keyswitch => poulpy_core::test_suite::parity::test_gglwe_keyswitch_parity,
        glwe_automorphism => poulpy_core::test_suite::parity::test_glwe_automorphism_parity,
        glwe_external_product => poulpy_core::test_suite::parity::test_glwe_external_product_parity,
        glwe_copy_zero => poulpy_core::test_suite::parity::test_glwe_copy_zero_parity,
        glwe_extract_int => poulpy_core::test_suite::parity::test_glwe_extract_int_parity,
        glwe_multiplication => poulpy_core::test_suite::parity::test_glwe_multiplication_parity,
        glwe_mul_plain_plaintext_degree => poulpy_core::test_suite::parity::test_glwe_mul_plain_plaintext_degree_parity,
        glwe_mul_plain_sum => poulpy_core::test_suite::parity::test_glwe_mul_plain_sum_parity,
        gadget_external_product => poulpy_core::test_suite::parity::test_gadget_external_product_parity,
        gadget_conversion => poulpy_core::test_suite::parity::test_gadget_conversion_parity,
        gglwe_product_digits_strided => poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity,
        glwe_eval_factored => poulpy_core::test_suite::parity::test_glwe_eval_factored_parity,
        glwe_trace => poulpy_core::test_suite::parity::test_glwe_trace_parity,
        tensor_relinearize_decrypt => poulpy_core::test_suite::parity::test_tensor_relinearize_decrypt_parity,
        linear_transformation => poulpy_core::test_suite::parity::test_linear_transformation_parity,
        linear_transformation_powers_of_two => poulpy_core::test_suite::parity::test_linear_transformation_powers_of_two_parity,
        preparation => poulpy_core::test_suite::parity::test_preparation_contract,
        glwe_add => poulpy_core::test_suite::parity::test_glwe_add_parity,
        glwe_sub => poulpy_core::test_suite::parity::test_glwe_sub_parity,
        glwe_negate => poulpy_core::test_suite::parity::test_glwe_negate_parity,
        glwe_normalize => poulpy_core::test_suite::parity::test_glwe_normalize_parity,
        glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
        glwe_shift => poulpy_core::test_suite::parity::test_glwe_shift_parity,
    },
    ring_free_tests = {
        glwe_mul_xp_minus_one => poulpy_core::test_suite::parity::test_glwe_mul_xp_minus_one_parity,
        ggsw_rotate => poulpy_core::test_suite::parity::test_ggsw_rotate_parity,
        lwe_conversion => poulpy_core::test_suite::parity::test_lwe_conversion_parity,
        trace_packing => poulpy_core::test_suite::parity::test_trace_packing_parity,
        glwe_rotate => poulpy_core::test_suite::parity::test_glwe_rotate_parity,
        glwe_mul_monomial_sum => poulpy_core::test_suite::parity::test_glwe_mul_monomial_sum_parity,
    }
}

poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_addend_limit,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx,
    params = TestParams { n: 64, size: 64, base2k: 50 },
    shapes = poulpy_core::test_suite::parity::ParityShapes { ranks: vec![4], dsizes: Some(vec![2]), unaligned_digits: false },
    tests = {
        gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_addend_limit_rayon,
    backend_ref = crate::NTT4x30Avx,
    backend_test = crate::NTT4x30AvxRayon,
    params = TestParams { n: 64, size: 64, base2k: 50 },
    shapes = poulpy_core::test_suite::parity::ParityShapes { ranks: vec![4], dsizes: Some(vec![2]), unaligned_digits: false },
    tests = {
        gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
    }
}

poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx,
    // computes at the module degree, no sweep
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 52, n: 1<<8 }, 64),
    tests = {
        glwe_keyswitch => poulpy_core::test_suite::parity::test_glwe_keyswitch_parity,
        glwe_keyswitch_dft_add => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_add_parity,
        glwe_keyswitch_dft_sum => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_sum_parity,
        gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
        gglwe_products_sum => poulpy_core::test_suite::parity::test_gglwe_products_sum_parity,
        glwe_keyswitch_assign => poulpy_core::test_suite::parity::test_glwe_keyswitch_assign_parity,
        gglwe_keyswitch => poulpy_core::test_suite::parity::test_gglwe_keyswitch_parity,
        glwe_automorphism => poulpy_core::test_suite::parity::test_glwe_automorphism_parity,
        glwe_external_product => poulpy_core::test_suite::parity::test_glwe_external_product_parity,
        glwe_copy_zero => poulpy_core::test_suite::parity::test_glwe_copy_zero_parity,
        glwe_extract_int => poulpy_core::test_suite::parity::test_glwe_extract_int_parity,
        glwe_multiplication => poulpy_core::test_suite::parity::test_glwe_multiplication_parity,
        glwe_mul_plain_plaintext_degree => poulpy_core::test_suite::parity::test_glwe_mul_plain_plaintext_degree_parity,
        glwe_mul_plain_sum => poulpy_core::test_suite::parity::test_glwe_mul_plain_sum_parity,
        gadget_external_product => poulpy_core::test_suite::parity::test_gadget_external_product_parity,
        gadget_conversion => poulpy_core::test_suite::parity::test_gadget_conversion_parity,
        gglwe_product_digits_strided => poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity,
        glwe_eval_factored => poulpy_core::test_suite::parity::test_glwe_eval_factored_parity,
        glwe_trace => poulpy_core::test_suite::parity::test_glwe_trace_parity,
        tensor_relinearize_decrypt => poulpy_core::test_suite::parity::test_tensor_relinearize_decrypt_parity,
        linear_transformation => poulpy_core::test_suite::parity::test_linear_transformation_parity,
        linear_transformation_powers_of_two => poulpy_core::test_suite::parity::test_linear_transformation_powers_of_two_parity,
        preparation => poulpy_core::test_suite::parity::test_preparation_contract,
        glwe_add => poulpy_core::test_suite::parity::test_glwe_add_parity,
        glwe_sub => poulpy_core::test_suite::parity::test_glwe_sub_parity,
        glwe_negate => poulpy_core::test_suite::parity::test_glwe_negate_parity,
        glwe_normalize => poulpy_core::test_suite::parity::test_glwe_normalize_parity,
        glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
        glwe_shift => poulpy_core::test_suite::parity::test_glwe_shift_parity,
    },
    ring_free_tests = {
        glwe_mul_xp_minus_one => poulpy_core::test_suite::parity::test_glwe_mul_xp_minus_one_parity,
        ggsw_rotate => poulpy_core::test_suite::parity::test_ggsw_rotate_parity,
        lwe_conversion => poulpy_core::test_suite::parity::test_lwe_conversion_parity,
        trace_packing => poulpy_core::test_suite::parity::test_trace_packing_parity,
        glwe_rotate => poulpy_core::test_suite::parity::test_glwe_rotate_parity,
        glwe_mul_monomial_sum => poulpy_core::test_suite::parity::test_glwe_mul_monomial_sum_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_core::core_parity_test_suite! {
    mod core_parity_ntt4x30_rayon,
    // The serial backend is validated above; this edge checks the Rayon implementation.
    backend_ref = crate::NTT4x30Avx,
    backend_test = crate::NTT4x30AvxRayon,
    // computes at the module degree, no sweep
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 52, n: 1<<8 }, 64),
    shapes = poulpy_core::test_suite::parity::ParityShapes { unaligned_digits: false, ..Default::default() },
    tests = {
        glwe_keyswitch => poulpy_core::test_suite::parity::test_glwe_keyswitch_parity,
        glwe_keyswitch_dft_add => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_add_parity,
        glwe_keyswitch_dft_sum => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_sum_parity,
        gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
        gglwe_products_sum => poulpy_core::test_suite::parity::test_gglwe_products_sum_parity,
        glwe_keyswitch_assign => poulpy_core::test_suite::parity::test_glwe_keyswitch_assign_parity,
        gglwe_keyswitch => poulpy_core::test_suite::parity::test_gglwe_keyswitch_parity,
        glwe_automorphism => poulpy_core::test_suite::parity::test_glwe_automorphism_parity,
        glwe_external_product => poulpy_core::test_suite::parity::test_glwe_external_product_parity,
        glwe_copy_zero => poulpy_core::test_suite::parity::test_glwe_copy_zero_parity,
        glwe_extract_int => poulpy_core::test_suite::parity::test_glwe_extract_int_parity,
        glwe_multiplication => poulpy_core::test_suite::parity::test_glwe_multiplication_parity,
        glwe_mul_plain_plaintext_degree => poulpy_core::test_suite::parity::test_glwe_mul_plain_plaintext_degree_parity,
        glwe_mul_plain_sum => poulpy_core::test_suite::parity::test_glwe_mul_plain_sum_parity,
        gadget_external_product => poulpy_core::test_suite::parity::test_gadget_external_product_parity,
        gadget_conversion => poulpy_core::test_suite::parity::test_gadget_conversion_parity,
        gglwe_product_digits_strided => poulpy_core::test_suite::parity::test_gglwe_product_digits_strided_parity,
        glwe_eval_factored => poulpy_core::test_suite::parity::test_glwe_eval_factored_parity,
        glwe_trace => poulpy_core::test_suite::parity::test_glwe_trace_parity,
        tensor_relinearize_decrypt => poulpy_core::test_suite::parity::test_tensor_relinearize_decrypt_parity,
        linear_transformation => poulpy_core::test_suite::parity::test_linear_transformation_parity,
        linear_transformation_powers_of_two => poulpy_core::test_suite::parity::test_linear_transformation_powers_of_two_parity,
        preparation => poulpy_core::test_suite::parity::test_preparation_contract,
        glwe_add => poulpy_core::test_suite::parity::test_glwe_add_parity,
        glwe_sub => poulpy_core::test_suite::parity::test_glwe_sub_parity,
        glwe_negate => poulpy_core::test_suite::parity::test_glwe_negate_parity,
        glwe_normalize => poulpy_core::test_suite::parity::test_glwe_normalize_parity,
        glwe_tensor => poulpy_core::test_suite::parity::test_glwe_tensor_parity,
        glwe_shift => poulpy_core::test_suite::parity::test_glwe_shift_parity,
    },
    ring_free_tests = {
        glwe_mul_xp_minus_one => poulpy_core::test_suite::parity::test_glwe_mul_xp_minus_one_parity,
        ggsw_rotate => poulpy_core::test_suite::parity::test_ggsw_rotate_parity,
        lwe_conversion => poulpy_core::test_suite::parity::test_lwe_conversion_parity,
        trace_packing => poulpy_core::test_suite::parity::test_trace_packing_parity,
        glwe_rotate => poulpy_core::test_suite::parity::test_glwe_rotate_parity,
        glwe_mul_monomial_sum => poulpy_core::test_suite::parity::test_glwe_mul_monomial_sum_parity,
    }
}

// Guards the narrowing path: a backend that only serves rank 1 restricts the
// sweep instead of forgoing the suite.
poulpy_core::core_parity_test_suite! {
    mod core_parity_rank1_only,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Avx,
    // computes at the module degree, no sweep
    params = crate::tests::bounded_emulation_params(TestParams { size: 1<<8, base2k: 17, n: 1<<8 }, 64),
    shapes = poulpy_core::test_suite::parity::ParityShapes {
        ranks: vec![1],
        dsizes: Some(vec![1, 2]),
        unaligned_digits: true,
    },
    tests = {
        glwe_keyswitch => poulpy_core::test_suite::parity::test_glwe_keyswitch_parity,
        glwe_keyswitch_dft_add => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_add_parity,
        glwe_keyswitch_dft_sum => poulpy_core::test_suite::parity::test_glwe_keyswitch_dft_sum_parity,
        gglwe_product_fused => poulpy_core::test_suite::parity::test_gglwe_product_fused_parity,
        gglwe_products_sum => poulpy_core::test_suite::parity::test_gglwe_products_sum_parity,
        glwe_automorphism => poulpy_core::test_suite::parity::test_glwe_automorphism_parity,
    }
}

/// On-demand thread-count diagnostic; see `docs/guides/performance.md`.
#[cfg(feature = "enable-rayon")]
mod tuning {
    use poulpy_cpu_rayon::tuning::{Mode, ProbeShape, default_thread_sweep, thread_scaling};
    use poulpy_hal::layouts::Standard;

    const LOG_N: usize = 15;
    const SIZE: usize = 12;
    /// GLWE rank of the workload; the probes take `rank + 1` columns.
    const RANK: usize = 1;
    const MODE: Mode = Mode::Fast;

    #[test]
    #[ignore = "diagnostic: run on the machine you deploy on"]
    fn thread_scaling_report() {
        let sweep = default_thread_sweep();
        thread_scaling::<crate::FFT64AvxRayon, Standard>(ProbeShape::square(1 << LOG_N, SIZE, RANK + 1), &sweep, MODE)
            .print("FFT64AvxRayon");
        thread_scaling::<crate::NTT4x30AvxRayon, Standard>(ProbeShape::square(1 << LOG_N, SIZE, RANK + 1), &sweep, MODE)
            .print("NTT4x30AvxRayon");
    }
}
poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption_fft64avx,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Avx,
    params = crate::tests::bounded_emulation_params(poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 }, 64),
);
poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption_ntt4x30avx,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx,
    params = crate::tests::bounded_emulation_params(poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 }, 64),
);

#[cfg(feature = "enable-rayon")]
poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption_fft64avxrayon,
    backend_ref = crate::FFT64Avx,
    backend_test = crate::FFT64AvxRayon,
    params = crate::tests::bounded_emulation_params(poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 }, 64),
);

#[cfg(feature = "enable-rayon")]
poulpy_core::core_encryption_parity_test_suite!(
    mod core_encryption_ntt4x30avxrayon,
    backend_ref = crate::NTT4x30Avx,
    backend_test = crate::NTT4x30AvxRayon,
    params = crate::tests::bounded_emulation_params(poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 }, 64),
);

mod accelerated_primitives_parity {
    use poulpy_core::test_suite::parity::{
        test_glwe_ci_weighted_conversion_parity, test_glwe_direct_linear_parity, test_glwe_keyswitch_batch_parity,
    };
    use poulpy_cpu_portable::NTT4x30Portable;
    use poulpy_hal::test_suite::TestParams;

    fn test_cases() -> [TestParams; 3] {
        [
            TestParams {
                size: 64,
                n: 64,
                base2k: 52,
            },
            TestParams {
                size: 128,
                n: 128,
                base2k: 45,
            },
            TestParams {
                size: 64,
                n: 64,
                base2k: 17,
            },
        ]
    }

    #[test]
    fn direct_linear_ntt4x30avx() {
        for p in test_cases() {
            test_glwe_direct_linear_parity::<NTT4x30Portable, crate::NTT4x30Avx>(&p);
        }
    }

    #[test]
    fn keyswitch_batch_ntt4x30avx() {
        for p in test_cases() {
            test_glwe_keyswitch_batch_parity::<NTT4x30Portable, crate::NTT4x30Avx>(&p);
        }
    }

    #[test]
    fn ci_weighted_conversion_ntt4x30avx() {
        for p in test_cases() {
            test_glwe_ci_weighted_conversion_parity::<NTT4x30Portable, crate::NTT4x30Avx>(&p);
        }
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn direct_linear_ntt4x30avxrayon() {
        for p in test_cases() {
            test_glwe_direct_linear_parity::<NTT4x30Portable, crate::NTT4x30AvxRayon>(&p);
        }
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn keyswitch_batch_ntt4x30avxrayon() {
        for p in test_cases() {
            test_glwe_keyswitch_batch_parity::<NTT4x30Portable, crate::NTT4x30AvxRayon>(&p);
        }
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn ci_weighted_conversion_ntt4x30avxrayon() {
        for p in test_cases() {
            test_glwe_ci_weighted_conversion_parity::<NTT4x30Portable, crate::NTT4x30AvxRayon>(&p);
        }
    }

    #[cfg(feature = "enable-ckks")]
    fn run_wide_c2s_parity<BE>(n: usize, base2k: usize, centered: bool, dsize: usize, k_ct: usize, log_delta_diag: usize)
    where
        BE: poulpy_hal::layouts::Backend<ZnxWord = i64, OwnedBuf = poulpy_hal::AlignedBuf>
            + poulpy_core::oep::GLWELinearTransformationImpl<poulpy_hal::layouts::Standard>
            + poulpy_ckks::oep::CKKSLinearTransformationImpl<poulpy_hal::layouts::Standard>
            + poulpy_ckks::oep::CKKSEncodingImpl<f64, poulpy_hal::layouts::Standard>,
        poulpy_hal::layouts::Module<BE>: poulpy_hal::api::ModuleNew<BE>
            + poulpy_hal::api::ModuleN
            + poulpy_hal::api::CnvPVecAlloc<BE>
            + poulpy_core::GLWEAutomorphismKeyPreparedFactory<BE>
            + poulpy_core::layouts::ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
            + poulpy_ckks::api::CKKSDFTOps<BE>
            + poulpy_ckks::api::CKKSDFTMatrixOps<BE, f64>
            + poulpy_ckks::api::CKKSDFTMatrixPreparedFactory<BE>
            + poulpy_ckks::api::CKKSLinearTransformationOps<BE>,
    {
        use poulpy_ckks::{
            CKKSInfos, CKKSLayout, CoeffsMeta, GLWEPlaintextMeta, Scale, SetCKKSInfos, SlotLayout, SlotsKind,
            api::{CKKSDFTMatrixOps, CKKSDFTMatrixPreparedFactory, CKKSLinearTransformationOps},
            layouts::{CKKSCiphertextAlloc, DFTOutputFormat, DFTPlan, DFTType, Encode, Standard as DftStandard},
        };
        use poulpy_core::{
            GLWEAutomorphismKeyEncryptSk, GLWEAutomorphismKeyPreparedFactory,
            layouts::{
                Base2K, Degree, Dnum, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWEAutomorphismKeyPrepared,
                GLWELayout, GLWESecretAlloc, LWEInfos, Rank, SetK, TorusPrecision,
            },
        };
        use poulpy_hal::{
            api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
            layouts::{Backend, Module, ScratchOwned, Standard},
        };
        use std::collections::HashMap;

        let log_n = n.ilog2() as usize;
        let mod_ref = Module::<NTT4x30Portable>::new(n as u64);
        let mod_tst = Module::<BE>::new(n as u64);

        // Two-factor C2S plan spanning subring diagonals (`m < n`) and centered or standard BSGS.
        let half_layers = (log_n - 1) / 2;
        let rem_layers = (log_n - 1) - half_layers;
        let schedule = vec![
            (half_layers, 1usize << (rem_layers / 2).max(1)),
            (rem_layers, 1usize << (half_layers / 2).max(1)),
        ];
        let plan = DFTPlan::new(
            DFTType::Encode,
            schedule,
            DFTOutputFormat::Standard,
            CoeffsMeta::from_delta_budget(log_delta_diag, 2).with_fewest_limbs(),
        )
        .unwrap()
        .with_centered_groups(centered);

        let mut scratch_ref = ScratchOwned::<NTT4x30Portable>::alloc(64 << 20);
        let mut scratch_tst = ScratchOwned::<BE>::alloc(64 << 20);

        let mat_ref = <Module<NTT4x30Portable> as CKKSDFTMatrixOps<NTT4x30Portable, f64>>::ckks_dft_matrix_new::<
            Encode,
            DftStandard,
        >(&mod_ref, Base2K(base2k as u32), &plan, &mut scratch_ref.borrow())
        .unwrap();
        let mat_tst = <Module<BE> as CKKSDFTMatrixOps<BE, f64>>::ckks_dft_matrix_new::<Encode, DftStandard>(
            &mod_tst,
            Base2K(base2k as u32),
            &plan,
            &mut scratch_tst.borrow(),
        )
        .unwrap();
        let mut prep_ref = mod_ref.ckks_dft_matrix_prepared_alloc_from_infos(&mat_ref);
        let mut prep_tst = mod_tst.ckks_dft_matrix_prepared_alloc_from_infos(&mat_tst);
        mod_ref
            .ckks_dft_matrix_prepare(&mut prep_ref, &mat_ref, &mut scratch_ref.borrow())
            .unwrap();
        mod_tst
            .ckks_dft_matrix_prepare(&mut prep_tst, &mat_tst, &mut scratch_tst.borrow())
            .unwrap();

        // Shared secret and automorphism keys.
        let sk_layout = poulpy_core::layouts::GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(1),
        };
        let mut sk = mod_ref.glwe_secret_alloc_from_infos(&sk_layout);
        let mut src_sk = mod_ref.source([0x31; 32]);
        poulpy_core::api::GLWESecretSampling::glwe_secret_fill_ternary_prob(&mod_ref, &mut sk, 0.5, &mut src_sk);

        let dnum = k_ct.div_ceil(dsize * base2k);
        let key_layout = GLWEAutomorphismKeyLayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            k_aux: TorusPrecision((dsize * base2k + log_n + 4) as u32),
            dnum: Dnum(dnum as u32),
            k_digit: TorusPrecision((dsize * base2k) as u32),
            rank: Rank(1),
        };
        let mut keys_ref: HashMap<i64, GLWEAutomorphismKeyPrepared<_, NTT4x30Portable, Standard>> = HashMap::new();
        let mut keys_tst: HashMap<i64, GLWEAutomorphismKeyPrepared<_, BE, Standard>> = HashMap::new();
        for p in plan.galois_elements(log_n, 2 * n as i64) {
            let mut key = mod_ref.glwe_automorphism_key_alloc_from_infos(&key_layout);
            let mut src_k = mod_ref.source([((p as u64).wrapping_mul(17) as u8).wrapping_add(1); 32]);
            let mut src_e = mod_ref.source([((p as u64).wrapping_mul(31) as u8).wrapping_add(2); 32]);
            mod_ref.glwe_automorphism_key_encrypt_sk(&mut key, p, &sk, &mut src_k, &mut src_e, &mut scratch_ref.borrow());
            let mut pk_ref = mod_ref.glwe_automorphism_key_prepared_alloc_from_infos(&key_layout);
            mod_ref.glwe_automorphism_key_prepare(&mut pk_ref, &key, &mut scratch_ref.borrow());
            keys_ref.insert(p, pk_ref);
            let mut pk_tst = mod_tst.glwe_automorphism_key_prepared_alloc_from_infos(&key_layout);
            mod_tst.glwe_automorphism_key_prepare(&mut pk_tst, &key, &mut scratch_tst.borrow());
            keys_tst.insert(p, pk_tst);
        }

        // Identical random canonical ciphertext on both backends.
        let log_delta_ct = base2k.min(35);
        let ct_layout = CKKSLayout {
            glwe_layout: GLWELayout {
                n: Degree(n as u32),
                base2k: Base2K(base2k as u32),
                k: TorusPrecision(k_ct as u32),
                rank: Rank(1),
            },
            meta: GLWEPlaintextMeta {
                scale: Scale::Log(log_delta_ct),
                slots: SlotsKind::Complex,
                log_sparsity: 0,
                slot_layout: SlotLayout::Full,
            },
        };
        let mut ct_ref = mod_ref.ckks_ciphertext_alloc_from_infos(&ct_layout);
        let mut src_ct = mod_ref.source([0x77; 32]);
        <Module<NTT4x30Portable> as poulpy_core::GLWEFill<NTT4x30Portable, Standard>>::glwe_fill_from_source(
            &mod_ref,
            &mut ct_ref,
            &mut src_ct,
        );
        let mut ct_tst = mod_tst.ckks_ciphertext_alloc_from_infos(&ct_layout);
        let mut raw_bytes = vec![0u8; ct_ref.data().data().len()];
        NTT4x30Portable::copy_to_host(ct_ref.data().data(), &mut raw_bytes);
        BE::copy_from_host(ct_tst.data_mut().data_mut(), &raw_bytes);
        ct_tst.set_meta(ct_ref.meta());
        ct_tst.set_k(ct_ref.k());

        // Test BOTH `eval_self_into` (factor 0) and `eval_self_assign` (factor 0 then factor 1).
        let f0_ref = &prep_ref.factor_operands()[0];
        let f0_tst = &prep_tst.factor_operands()[0];
        let mut out_ref = mod_ref.ckks_ciphertext_alloc_from_infos(&ct_layout);
        let mut out_tst = mod_tst.ckks_ciphertext_alloc_from_infos(&ct_layout);
        mod_ref
            .ckks_linear_transformation_eval_self_into(&mut out_ref, &ct_ref, f0_ref, &keys_ref, &mut scratch_ref.borrow())
            .unwrap();
        mod_tst
            .ckks_linear_transformation_eval_self_into(&mut out_tst, &ct_tst, f0_tst, &keys_tst, &mut scratch_tst.borrow())
            .unwrap();
        assert_eq!(out_tst.k(), out_ref.k());
        assert_eq!(out_tst.meta(), out_ref.meta());
        let mut got = vec![0u8; out_ref.data().data().len()];
        let mut want = vec![0u8; out_ref.data().data().len()];
        BE::copy_to_host(out_tst.data().data(), &mut got);
        NTT4x30Portable::copy_to_host(out_ref.data().data(), &mut want);
        assert_eq!(
            got, want,
            "wide_c2s eval_self_into mismatch n={n} base2k={base2k} centered={centered} dsize={dsize}"
        );

        // Now chain both factors in place via `eval_self_assign` (exact C2S path).
        for (fr, ft) in prep_ref.factor_operands().iter().zip(prep_tst.factor_operands()) {
            mod_ref
                .ckks_linear_transformation_eval_self_assign(&mut ct_ref, fr, &keys_ref, &mut scratch_ref.borrow())
                .unwrap();
            mod_tst
                .ckks_linear_transformation_eval_self_assign(&mut ct_tst, ft, &keys_tst, &mut scratch_tst.borrow())
                .unwrap();
            assert_eq!(ct_tst.k(), ct_ref.k());
            assert_eq!(ct_tst.meta(), ct_ref.meta());
            let mut got = vec![0u8; ct_ref.data().data().len()];
            let mut want = vec![0u8; ct_ref.data().data().len()];
            BE::copy_to_host(ct_tst.data().data(), &mut got);
            NTT4x30Portable::copy_to_host(ct_ref.data().data(), &mut want);
            assert_eq!(
                got, want,
                "wide_c2s eval_self_assign mismatch n={n} base2k={base2k} centered={centered} dsize={dsize}"
            );
        }
    }

    #[cfg(feature = "enable-ckks")]
    #[test]
    fn wide_c2s_parity_ntt4x30avx() {
        // Covers centered & standard BSGS, multiple degrees, multiple base2k, const-specialized & generic (rows, dsize),
        // and both zero & non-zero `cnv_offset_lo` (`log_delta_diag + 2 < base2k` vs `== base2k`).
        run_wide_c2s_parity::<crate::NTT4x30Avx>(64, 52, true, 1, 200, 43);
        run_wide_c2s_parity::<crate::NTT4x30Avx>(64, 52, false, 2, 260, 50);
        run_wide_c2s_parity::<crate::NTT4x30Avx>(256, 52, true, 4, 312, 43);
        run_wide_c2s_parity::<crate::NTT4x30Avx>(256, 45, true, 3, 270, 38);
        run_wide_c2s_parity::<crate::NTT4x30Avx>(1024, 52, true, 5, 1283, 43);
        run_wide_c2s_parity::<crate::NTT4x30Avx>(1024, 52, false, 8, 1240, 43);
    }

    #[cfg(all(feature = "enable-ckks", feature = "enable-rayon"))]
    #[test]
    fn wide_c2s_parity_ntt4x30avxrayon() {
        run_wide_c2s_parity::<crate::NTT4x30AvxRayon>(64, 52, true, 1, 200, 43);
        run_wide_c2s_parity::<crate::NTT4x30AvxRayon>(256, 52, true, 4, 312, 43);
        run_wide_c2s_parity::<crate::NTT4x30AvxRayon>(1024, 52, true, 5, 1283, 43);
        run_wide_c2s_parity::<crate::NTT4x30AvxRayon>(1024, 52, false, 8, 1240, 43);
    }

    /// Bit-exact parity for the one-pass AVX2 conjugate-invariant tensor + relinearization
    /// engine (`tensor_fused.rs`) across `CompactCosScaled`-style square, product, and `+1`
    /// angle-doubling shapes (both `_into` and `_assign` forms).
    fn run_ci_tensor_fused_parity<BE>(n: usize, base2k: usize, dsize: usize)
    where
        BE: poulpy_hal::layouts::Backend<ZnxWord = i64, OwnedBuf = poulpy_hal::AlignedBuf>
            + poulpy_core::oep::GLWETensoringImpl<poulpy_hal::layouts::ConjugateInvariant>,
        poulpy_hal::layouts::Module<BE>: poulpy_hal::api::ModuleNew<BE>
            + poulpy_hal::api::ModuleN
            + poulpy_core::GLWETensoring<BE, poulpy_hal::layouts::ConjugateInvariant>
            + poulpy_core::GLWETensorKeyPreparedFactory<BE>
            + poulpy_core::GLWETensorKeyPreparedFactory<BE, poulpy_hal::layouts::ConjugateInvariant>
            + poulpy_core::layouts::ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    {
        use poulpy_core::{
            GLWETensorKeyEncryptSk, GLWETensorKeyPreparedFactory, GLWETensoring,
            layouts::{
                Base2K, Degree, Dnum, GLWEAlloc, GLWELayout, GLWESecretAlloc, GLWETensorKeyAlloc, GLWETensorKeyLayout, LWEInfos,
                Rank, SetK, TorusPrecision,
            },
        };
        use poulpy_hal::{
            api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
            layouts::{Backend, ConjugateInvariant, Module, ScratchOwned},
        };

        let log_n = n.ilog2() as usize;
        let mod_ref = Module::<NTT4x30Portable>::new(n as u64);
        let mod_tst = Module::<BE>::new(n as u64);
        let mut scratch_ref = ScratchOwned::<NTT4x30Portable>::alloc(64 << 20);
        let mut scratch_tst = ScratchOwned::<BE>::alloc(64 << 20);

        let sk_layout = poulpy_core::layouts::GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(1),
        };
        let mut sk = mod_ref.glwe_secret_alloc_from_infos::<_, ConjugateInvariant>(&sk_layout);
        let mut src_sk = mod_ref.source([0x41; 32]);
        poulpy_core::api::GLWESecretSampling::glwe_secret_fill_ternary_prob(&mod_ref, &mut sk, 0.5, &mut src_sk);

        let max_k = (23 * base2k).min(1158);
        let dnum = max_k.div_ceil(dsize * base2k) + 1;
        let tsk_layout = GLWETensorKeyLayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            k_aux: TorusPrecision((dsize * base2k + log_n + 4) as u32),
            dnum: Dnum(dnum as u32),
            k_digit: TorusPrecision((dsize * base2k) as u32),
            rank: Rank(1),
        };
        let mut tsk = mod_ref.glwe_tensor_key_alloc_from_infos::<_, ConjugateInvariant>(&tsk_layout);
        let mut src_k = mod_ref.source([0x52; 32]);
        let mut src_e = mod_ref.source([0x63; 32]);
        mod_ref.glwe_tensor_key_encrypt_sk(&mut tsk, &sk, &mut src_k, &mut src_e, &mut scratch_ref.borrow());
        let mut tsk_ref: poulpy_core::layouts::GLWETensorKeyPrepared<_, NTT4x30Portable, ConjugateInvariant> =
            mod_ref.glwe_tensor_key_prepared_alloc_from_infos(&tsk_layout);
        let mut tsk_tst: poulpy_core::layouts::GLWETensorKeyPrepared<_, BE, ConjugateInvariant> =
            mod_tst.glwe_tensor_key_prepared_alloc_from_infos(&tsk_layout);
        mod_ref.glwe_tensor_key_prepare(&mut tsk_ref, &tsk, &mut scratch_ref.borrow());
        mod_tst.glwe_tensor_key_prepare(&mut tsk_tst, &tsk, &mut scratch_tst.borrow());

        // Representative CompactCosScaled shapes: (cnv_offset, left_k, res_k, square)
        let cases = [
            (
                1152usize.min(max_k),
                1152usize.min(max_k),
                1106usize.min(max_k - base2k),
                true,
            ),
            (990usize.min(max_k), 990usize.min(max_k), 928usize.min(max_k - base2k), false),
            (872usize.min(max_k), 871usize.min(max_k), 819usize.min(max_k - base2k), true), // +1 angle doubling
            (770usize.min(max_k), 769usize.min(max_k), 721usize.min(max_k - base2k), true), // +1 angle doubling
        ];

        for (case_idx, &(cnv_off, in_k, out_k, is_sq)) in cases.iter().enumerate() {
            let in_layout = GLWELayout {
                n: Degree(n as u32),
                base2k: Base2K(base2k as u32),
                k: TorusPrecision(in_k as u32),
                rank: Rank(1),
            };
            let out_layout = GLWELayout {
                k: TorusPrecision(out_k as u32),
                ..in_layout
            };
            let mut a_ref = mod_ref.glwe_alloc_from_infos::<_, ConjugateInvariant>(&in_layout);
            let mut b_ref = mod_ref.glwe_alloc_from_infos::<_, ConjugateInvariant>(&in_layout);
            let mut src_a = mod_ref.source([0x10 + case_idx as u8; 32]);
            let mut src_b = mod_ref.source([0x20 + case_idx as u8; 32]);
            <Module<NTT4x30Portable> as poulpy_core::GLWEFill<NTT4x30Portable, ConjugateInvariant>>::glwe_fill_from_source(
                &mod_ref, &mut a_ref, &mut src_a,
            );
            <Module<NTT4x30Portable> as poulpy_core::GLWEFill<NTT4x30Portable, ConjugateInvariant>>::glwe_fill_from_source(
                &mod_ref, &mut b_ref, &mut src_b,
            );
            let copy_ct = |src: &poulpy_core::layouts::GLWE<poulpy_hal::AlignedBuf, i64, ConjugateInvariant>| {
                let mut dst = mod_tst.glwe_alloc_from_infos::<_, ConjugateInvariant>(&in_layout);
                let mut bytes = vec![0u8; src.data().data().len()];
                NTT4x30Portable::copy_to_host(src.data().data(), &mut bytes);
                BE::copy_from_host(dst.data_mut().data_mut(), &bytes);
                dst.set_k(src.k());
                dst.set_canonical(true);
                dst
            };
            let mut a_tst = copy_ct(&a_ref);
            let b_tst = copy_ct(&b_ref);

            // Out-of-place (`_into`)
            let mut res_ref = mod_ref.glwe_alloc_from_infos::<_, ConjugateInvariant>(&out_layout);
            let mut res_tst = mod_tst.glwe_alloc_from_infos::<_, ConjugateInvariant>(&out_layout);
            if is_sq {
                mod_ref.glwe_square_relinearize(
                    cnv_off,
                    &mut res_ref,
                    out_layout.k,
                    &a_ref,
                    &tsk_ref,
                    &mut scratch_ref.borrow(),
                );
                mod_tst.glwe_square_relinearize(
                    cnv_off,
                    &mut res_tst,
                    out_layout.k,
                    &a_tst,
                    &tsk_tst,
                    &mut scratch_tst.borrow(),
                );
            } else {
                mod_ref.glwe_mul_relinearize(
                    cnv_off,
                    &mut res_ref,
                    out_layout.k,
                    &a_ref,
                    &b_ref,
                    &tsk_ref,
                    &mut scratch_ref.borrow(),
                );
                mod_tst.glwe_mul_relinearize(
                    cnv_off,
                    &mut res_tst,
                    out_layout.k,
                    &a_tst,
                    &b_tst,
                    &tsk_tst,
                    &mut scratch_tst.borrow(),
                );
            }
            let mut got = vec![0u8; res_ref.data().data().len()];
            let mut want = vec![0u8; res_ref.data().data().len()];
            BE::copy_to_host(res_tst.data().data(), &mut got);
            NTT4x30Portable::copy_to_host(res_ref.data().data(), &mut want);
            assert_eq!(
                got, want,
                "ci tensor_fused out-of-place mismatch n={n} base2k={base2k} dsize={dsize} case={case_idx}"
            );

            // In-place (`_assign`)
            if is_sq {
                mod_ref.glwe_square_relinearize_assign(cnv_off, &mut a_ref, out_layout.k, &tsk_ref, &mut scratch_ref.borrow());
                mod_tst.glwe_square_relinearize_assign(cnv_off, &mut a_tst, out_layout.k, &tsk_tst, &mut scratch_tst.borrow());
            } else {
                mod_ref.glwe_mul_relinearize_assign(
                    cnv_off,
                    &mut a_ref,
                    out_layout.k,
                    &b_ref,
                    &tsk_ref,
                    &mut scratch_ref.borrow(),
                );
                mod_tst.glwe_mul_relinearize_assign(
                    cnv_off,
                    &mut a_tst,
                    out_layout.k,
                    &b_tst,
                    &tsk_tst,
                    &mut scratch_tst.borrow(),
                );
            }
            let mut got_a = vec![0u8; a_ref.data().data().len()];
            let mut want_a = vec![0u8; a_ref.data().data().len()];
            BE::copy_to_host(a_tst.data().data(), &mut got_a);
            NTT4x30Portable::copy_to_host(a_ref.data().data(), &mut want_a);
            assert_eq!(
                got_a, want_a,
                "ci tensor_fused assign mismatch n={n} base2k={base2k} dsize={dsize} case={case_idx}"
            );
        }
    }

    #[test]
    fn ci_tensor_fused_parity_ntt4x30avx() {
        run_ci_tensor_fused_parity::<crate::NTT4x30Avx>(256, 52, 8);
        run_ci_tensor_fused_parity::<crate::NTT4x30Avx>(1024, 52, 8);
        run_ci_tensor_fused_parity::<crate::NTT4x30Avx>(256, 45, 5);
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn ci_tensor_fused_parity_ntt4x30avxrayon() {
        run_ci_tensor_fused_parity::<crate::NTT4x30AvxRayon>(256, 52, 8);
        run_ci_tensor_fused_parity::<crate::NTT4x30AvxRayon>(1024, 52, 8);
    }

    /// End-to-end bit-exact parity of `EvalModType::CompactCosScaled` on `ConjugateInvariant`
    /// plus `BootstrappingKeySet` `WriterTo`/`ReaderFrom` roundtrip for a key set carrying
    /// `direct_s2c_stages`, `grouped_first_factor_batch`, and `fused_ci_conversion`.
    #[cfg(feature = "enable-ckks")]
    fn run_compact_cos_scaled_and_keys_parity<BE>()
    where
        BE: poulpy_hal::layouts::Backend<ZnxWord = i64, OwnedBuf = poulpy_hal::AlignedBuf>
            + poulpy_ckks::oep::CKKSEvalModImpl<poulpy_hal::layouts::ConjugateInvariant>
            + poulpy_ckks::oep::CKKSEncodingImpl<f64, poulpy_hal::layouts::Standard>
            + poulpy_ckks::oep::CKKSEncodingImpl<f64, poulpy_hal::layouts::ConjugateInvariant>
            + poulpy_core::oep::GLWETensoringImpl<poulpy_hal::layouts::ConjugateInvariant>
            + poulpy_core::oep::GLWEDirectLinearImpl
            + poulpy_core::oep::GLWEKeyswitchBatchImpl
            + poulpy_core::oep::GLWECIWeightedConversionImpl,
        poulpy_hal::layouts::Module<BE>: poulpy_hal::api::ModuleNew<BE>
            + poulpy_hal::api::ModuleN
            + poulpy_ckks::api::CKKSEvalModOps<BE, poulpy_hal::layouts::ConjugateInvariant>
            + poulpy_ckks::api::CKKSEncodingOps<BE, f64, poulpy_hal::layouts::Standard>
            + poulpy_ckks::api::CKKSEncodingOps<BE, f64, poulpy_hal::layouts::ConjugateInvariant>
            + poulpy_core::GLWETensorKeyPreparedFactory<BE>
            + poulpy_core::GLWETensorKeyPreparedFactory<BE, poulpy_hal::layouts::ConjugateInvariant>
            + poulpy_core::GLWECIKeyPreparedFactory<BE>
            + poulpy_core::GLWEAutomorphismKeyPreparedFactory<BE>
            + poulpy_core::GLWESwitchingKeyPreparedFactory<BE>
            + poulpy_core::GLWEDirectLinear<BE>
            + poulpy_core::GLWEKeyswitchBatch<BE>
            + poulpy_core::GLWECIWeightedConversion<BE>
            + poulpy_core::layouts::ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    {
        use poulpy_ckks::{
            CKKSInfos, CKKSLayout, CoeffsMeta, GLWEPlaintextMeta, Scale, SetCKKSInfos, SlotLayout, SlotsKind,
            api::CKKSEvalModOps,
            layouts::{
                BootstrappingKeysLayout, BootstrappingPipeline, BootstrappingPlan, BootstrappingTechniques, CIConversion,
                CKKSCiphertextAlloc, DFTOutputFormat, DFTPlan, DFTType, EncapsulationKeysLayout, EvalModRing,
                FusedCIConversionLayout, SparseSecretEncapsulation,
            },
        };
        use poulpy_core::{
            GLWETensorKeyEncryptSk, GLWETensorKeyPreparedFactory,
            layouts::{
                Base2K, Degree, Dnum, GLWEDirectLinearStageLayout, GLWELayout, GLWESecretAlloc, GLWESwitchingKeyLayout,
                GLWETensorKeyAlloc, GLWETensorKeyLayout, LWEInfos, Rank, SetK, TorusPrecision,
            },
        };
        use poulpy_hal::{
            api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
            layouts::{Backend, ConjugateInvariant, Module, ReaderFrom, ScratchOwned, WriterTo},
        };
        use std::collections::BTreeMap;

        let n = 256usize;
        let base2k = 52usize;
        let eval_mod_plan = *poulpy_ckks::presets::bootstrapping::n16_d35_k685_p19_s2c_ffr_ci_subring()
            .unwrap()
            .plan()
            .eval_mod();

        let mod_ref = Module::<NTT4x30Portable>::new(n as u64);
        let mod_tst = Module::<BE>::new(n as u64);
        let mut scratch_ref = ScratchOwned::<NTT4x30Portable>::alloc(64 << 20);
        let mut scratch_tst = ScratchOwned::<BE>::alloc(64 << 20);

        let em_ref = poulpy_ckks::layouts::ckks_eval_mod_compile::<NTT4x30Portable, f64, ConjugateInvariant>(
            Base2K(base2k as u32),
            eval_mod_plan,
            &mod_ref,
            &mut scratch_ref.borrow(),
        )
        .unwrap();
        let em_tst = poulpy_ckks::layouts::ckks_eval_mod_compile::<BE, f64, ConjugateInvariant>(
            Base2K(base2k as u32),
            eval_mod_plan,
            &mod_tst,
            &mut scratch_tst.borrow(),
        )
        .unwrap();

        let sk_layout = poulpy_core::layouts::GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(1),
        };
        let mut sk = mod_ref.glwe_secret_alloc_from_infos::<_, ConjugateInvariant>(&sk_layout);
        let mut src_sk = mod_ref.source([0x81; 32]);
        poulpy_core::api::GLWESecretSampling::glwe_secret_fill_ternary_prob(&mod_ref, &mut sk, 0.5, &mut src_sk);

        let tsk_layout = GLWETensorKeyLayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            k_aux: TorusPrecision((8 * base2k + 12) as u32),
            dnum: Dnum(3),
            k_digit: TorusPrecision((8 * base2k) as u32),
            rank: Rank(1),
        };
        let mut tsk = mod_ref.glwe_tensor_key_alloc_from_infos::<_, ConjugateInvariant>(&tsk_layout);
        let mut src_k = mod_ref.source([0x82; 32]);
        let mut src_e = mod_ref.source([0x83; 32]);
        mod_ref.glwe_tensor_key_encrypt_sk(&mut tsk, &sk, &mut src_k, &mut src_e, &mut scratch_ref.borrow());
        let mut tsk_ref: poulpy_core::layouts::GLWETensorKeyPrepared<_, NTT4x30Portable, ConjugateInvariant> =
            mod_ref.glwe_tensor_key_prepared_alloc_from_infos(&tsk_layout);
        let mut tsk_tst: poulpy_core::layouts::GLWETensorKeyPrepared<_, BE, ConjugateInvariant> =
            mod_tst.glwe_tensor_key_prepared_alloc_from_infos(&tsk_layout);
        mod_ref.glwe_tensor_key_prepare(&mut tsk_ref, &tsk, &mut scratch_ref.borrow());
        mod_tst.glwe_tensor_key_prepare(&mut tsk_tst, &tsk, &mut scratch_tst.borrow());

        let ct_layout = CKKSLayout {
            glwe_layout: GLWELayout {
                n: Degree(n as u32),
                base2k: Base2K(base2k as u32),
                k: TorusPrecision(1152),
                rank: Rank(1),
            },
            meta: GLWEPlaintextMeta {
                scale: Scale::Log(52),
                slots: SlotsKind::Real,
                log_sparsity: 0,
                slot_layout: SlotLayout::Full,
            },
        };
        let mut ct_ref = mod_ref.ckks_ciphertext_alloc_from_infos::<_, ConjugateInvariant>(&ct_layout);
        let mut src_ct = mod_ref.source([0x84; 32]);
        <Module<NTT4x30Portable> as poulpy_core::GLWEFill<NTT4x30Portable, ConjugateInvariant>>::glwe_fill_from_source(
            &mod_ref,
            &mut ct_ref,
            &mut src_ct,
        );
        let mut ct_tst = mod_tst.ckks_ciphertext_alloc_from_infos::<_, ConjugateInvariant>(&ct_layout);
        let mut bytes = vec![0u8; ct_ref.data().data().len()];
        NTT4x30Portable::copy_to_host(ct_ref.data().data(), &mut bytes);
        BE::copy_from_host(ct_tst.data_mut().data_mut(), &bytes);
        ct_tst.set_meta(ct_ref.meta());
        ct_tst.set_k(ct_ref.k());
        ct_tst.set_canonical(true);

        let mut out_ref = mod_ref.ckks_ciphertext_alloc_from_infos::<_, ConjugateInvariant>(&ct_layout);
        let mut out_tst = mod_tst.ckks_ciphertext_alloc_from_infos::<_, ConjugateInvariant>(&ct_layout);
        mod_ref
            .ckks_eval_mod(&mut out_ref, &mut ct_ref, &em_ref, &tsk_ref, &mut scratch_ref.borrow())
            .unwrap();
        mod_tst
            .ckks_eval_mod(&mut out_tst, &mut ct_tst, &em_tst, &tsk_tst, &mut scratch_tst.borrow())
            .unwrap();
        assert_eq!(out_tst.k(), out_ref.k());
        assert_eq!(out_tst.meta(), out_ref.meta());
        let live_bytes = out_ref.size() * 2 * n * std::mem::size_of::<i64>();
        let mut got = vec![0u8; out_ref.data().data().len()];
        let mut want = vec![0u8; out_ref.data().data().len()];
        BE::copy_to_host(out_tst.data().data(), &mut got);
        NTT4x30Portable::copy_to_host(out_ref.data().data(), &mut want);
        assert_eq!(got[..live_bytes], want[..live_bytes], "CompactCosScaled parity mismatch");

        // Verify `BootstrappingKeySet` serialization roundtrip (`WriterTo` / `ReaderFrom`) with all new key families
        // populated (`direct_s2c_stages`, `grouped_first_factor_batch`, `fused_ci_conversion`) at small degree `N = 64`.
        let small_n = 64usize;
        let mod_wide = Module::<NTT4x30Portable>::new((2 * small_n) as u64);
        let c2s_plan = DFTPlan::new(
            DFTType::Encode,
            vec![(3, 1), (2, 2)],
            DFTOutputFormat::SplitRealAndImag,
            CoeffsMeta::from_delta_budget(43, 2).with_fewest_limbs(),
        )
        .unwrap()
        .with_first_factor_on_raise()
        .with_centered_groups(true);
        let s2c_plan = DFTPlan::new(
            DFTType::Decode,
            vec![(3, 1), (2, 1)],
            DFTOutputFormat::SplitRealAndImag,
            CoeffsMeta::from_delta_budget(35, 2).with_fewest_limbs(),
        )
        .unwrap();
        let boot_plan = BootstrappingPlan::new(
            BootstrappingPipeline::S2CFirst,
            BootstrappingTechniques {
                sparse_secret_encapsulation: Some(SparseSecretEncapsulation { hamming_weight: 8 }),
                eval_round_plus: None,
            },
            c2s_plan,
            eval_mod_plan,
            s2c_plan,
        )
        .unwrap()
        .with_eval_mod_ring(EvalModRing::ConjugateInvariant {
            pre: CIConversion::FusedButterfly { log_delta: 45 },
            post: CIConversion::Product { log_delta: 32 },
        })
        .unwrap()
        .with_c2s_guard_bits(4)
        .unwrap()
        .with_log_subring_gap(1)
        .unwrap()
        .with_grouped_public_fft_raise(true)
        .unwrap()
        .with_direct_s2c(true)
        .unwrap()
        .with_input_log_amplify(2)
        .unwrap();

        let order = (2 * small_n) as i64;
        let mut rot_layouts = BTreeMap::new();
        for p in boot_plan.galois_elements(6, order) {
            rot_layouts.insert(
                p,
                poulpy_core::layouts::GLWEAutomorphismKeyLayout {
                    n: Degree(small_n as u32),
                    base2k: Base2K(52),
                    k_aux: TorusPrecision(112),
                    dnum: Dnum(3),
                    k_digit: TorusPrecision(104),
                    rank: Rank(1),
                },
            );
        }
        let s2c_diags = boot_plan.slots_to_coeffs().diagonal_galois(6);
        let direct_stages: Vec<_> = s2c_diags
            .into_iter()
            .enumerate()
            .map(|(i, gs)| GLWEDirectLinearStageLayout {
                n: Degree(small_n as u32),
                base2k: Base2K(52),
                rank: Rank(1),
                input_limbs: 3 - i,
                key_limbs: 5 - i,
                galois_elements: gs.into_iter().map(|g| poulpy_core::layouts::galois_at(g, order)).collect(),
            })
            .collect();
        let keys_layout = BootstrappingKeysLayout {
            rotation_keys: rot_layouts,
            tensor_key: GLWETensorKeyLayout {
                n: Degree(small_n as u32),
                base2k: Base2K(52),
                k_aux: TorusPrecision(112),
                dnum: Dnum(3),
                k_digit: TorusPrecision(104),
                rank: Rank(1),
            },
            encapsulation: Some(EncapsulationKeysLayout {
                dense_to_sparse: GLWESwitchingKeyLayout {
                    n: Degree(small_n as u32),
                    base2k: Base2K(52),
                    k_aux: TorusPrecision(58),
                    dnum: Dnum(1),
                    k_digit: TorusPrecision(52),
                    rank_in: Rank(1),
                    rank_out: Rank(1),
                    k_offset: TorusPrecision(0),
                },
                sparse_to_dense: None,
            }),
            first_factor_key: Some(GLWESwitchingKeyLayout {
                n: Degree(small_n as u32),
                base2k: Base2K(52),
                k_aux: TorusPrecision(104),
                dnum: Dnum(1),
                k_digit: TorusPrecision(52),
                rank_in: Rank(1),
                rank_out: Rank(1),
                k_offset: TorusPrecision(156),
            }),
            conversion_keys: None,
            direct_s2c_stages: direct_stages,
            grouped_first_factor_batch: true,
            fused_ci_conversion: Some(FusedCIConversionLayout {
                trace_key: GLWESwitchingKeyLayout {
                    n: Degree((2 * small_n) as u32),
                    base2k: Base2K(52),
                    k_aux: TorusPrecision(112),
                    dnum: Dnum(3),
                    k_digit: TorusPrecision(104),
                    rank_in: Rank(1),
                    rank_out: Rank(1),
                    k_offset: TorusPrecision(0),
                },
                embed_key: GLWESwitchingKeyLayout {
                    n: Degree((2 * small_n) as u32),
                    base2k: Base2K(52),
                    k_aux: TorusPrecision(112),
                    dnum: Dnum(2),
                    k_digit: TorusPrecision(104),
                    rank_in: Rank(1),
                    rank_out: Rank(1),
                    k_offset: TorusPrecision(0),
                },
                pre_log_delta: 45,
                post_log_delta: 32,
                input_log_amplify: 2,
                log_msg_ratio: 13,
            }),
        };

        let mut sk_small = mod_wide.glwe_secret_alloc_from_infos(&poulpy_core::layouts::GLWESecretLayout {
            n: Degree(small_n as u32),
            rank: Rank(1),
        });
        let mut src = mod_wide.source([0x91; 32]);
        poulpy_core::api::GLWESecretSampling::glwe_secret_fill_ternary_hw(&mod_wide, &mut sk_small, 16, &mut src);
        let mut src_xe = mod_wide.source([0x92; 32]);
        let mut src_xa = mod_wide.source([0x93; 32]);
        let generated = boot_plan
            .generate_keys::<NTT4x30Portable>(
                &mod_wide,
                &sk_small,
                &keys_layout,
                &mut src,
                &mut src_xe,
                &mut src_xa,
                &mut scratch_ref.borrow(),
            )
            .unwrap();

        let mut wire = Vec::new();
        generated.write_to(&mut wire).unwrap();
        let mut roundtripped = boot_plan.alloc_keys::<NTT4x30Portable>(&mod_wide, &keys_layout).unwrap();
        roundtripped.read_from(&mut wire.as_slice()).unwrap();
        let mut wire2 = Vec::new();
        roundtripped.write_to(&mut wire2).unwrap();
        assert_eq!(wire, wire2, "BootstrappingKeySet roundtrip bytes differ");
        assert_eq!(roundtripped.direct_s2c_stages.len(), 2);
        assert!(roundtripped.grouped_first_factor_batch);
        assert!(roundtripped.fused_ci_conversion.is_some());
        // Prepare the deserialized key set on `BE` to confirm every new key family prepares cleanly.
        let mod_wide_tst = Module::<BE>::new((2 * small_n) as u64);
        let prepared = roundtripped.prepare(&mod_wide_tst, &mut scratch_tst.borrow()).unwrap();
        assert_eq!(prepared.direct_s2c_stages.len(), 2);
        assert!(prepared.first_factor_batch.is_some());
        assert!(prepared.fused_ci_conversion.is_some());
    }

    #[cfg(feature = "enable-ckks")]
    #[test]
    fn compact_cos_scaled_and_keys_parity_ntt4x30avx() {
        run_compact_cos_scaled_and_keys_parity::<crate::NTT4x30Avx>();
    }

    #[cfg(all(feature = "enable-ckks", feature = "enable-rayon"))]
    #[test]
    fn compact_cos_scaled_and_keys_parity_ntt4x30avxrayon() {
        run_compact_cos_scaled_and_keys_parity::<crate::NTT4x30AvxRayon>();
    }
}
