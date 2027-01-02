//! Homomorphic evaluation of the `x mod 1` reduction, the core non-linear step
//! of CKKS bootstrapping.
//!
//! This module holds the *evaluation* — the backend-generic reference
//! [`CKKSEvalModReference`] and the `eval_mod` pipeline. The parameterization
//! it consumes (the periodic-function approximation polynomials and their
//! encoding) lives in [`crate::layouts::eval_mod`]; see there for the maths and
//! the [`EvalMod`] structure. The public entry point is
//! [`CKKSEvalModOps`](crate::api::CKKSEvalModOps).

use crate::compact_cosine;
use crate::layouts::validation::ensure_baby_steps;
use crate::{CKKSResult as Result, checked_log_budget_sub, ckks_ensure_operand};
use poulpy_core::layouts::{GetTensorKey, IntPolyInfos};
use poulpy_core::oep::GLWEMulPlainImpl;
use poulpy_core::{
    GLWEBytesOf, GLWECopy, GLWENormalize, GLWETensoring,
    layouts::{
        BSGSMeta, GGLWEInfos, GLWELayout, GLWETensorKeyPrepared, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, Rank, SetBSGSMeta,
        SetK, TorusPrecision, prepared::GLWETensorKeyPreparedToBackendRef,
    },
};
use poulpy_hal::{
    api::{CnvOps, VecZnxBigNormalizeTmpBytes, VecZnxIdftApplyTmpBytes, VecZnxRshTmpBytes},
    execution::TaskExecutor,
    layouts::{Backend, Module, Ring, ScratchArena, Standard, VecZnxBackendMut, VecZnxBackendRef, VecZnxShape},
};

use crate::{
    CKKSCtBounds, CKKSInfos, CKKSLayout, SetCKKSInfos, SlotLayout,
    api::{
        CKKSAddOps, CKKSCopyOps, CKKSFactoredPolynomialEvaluationOps, CKKSMulAddOps, CKKSMulOps, CKKSPolynomialEvaluationOps,
        CKKSPow2Ops, CKKSRoundOps, CKKSSubOps, PolynomialInputTransform,
    },
    layouts::{
        CKKSCiphertextOwned, CKKSCiphertextViewMut, ScratchArenaTakeCKKSCiphertext,
        eval_mod::{EvalMod, EvalModBase, EvalModType},
        validation::{ensure_masked_constants, ensure_scratch},
    },
    oep::derived::polynomial_evaluation::{eval_poly_in, eval_poly_on_power},
    polynomial::{BSGSPolynomial, program_has_products},
    reference::mul::{square_wide_into, tensor_key_at},
    shaping::conjugate_invariant,
};

/// Backend-generic reference implementation of [`CKKSEvalModOps`].
///
/// Blanket-implemented for any [`Module<BE>`] whose backend provides the
/// constituent CKKS ops (polynomial evaluation, add/sub/mul/copy, allocation).
/// Backends wire this into the public [`CKKSEvalModOps`] trait through the
/// [`CKKSEvalModImpl`](crate::oep::CKKSEvalModImpl) OEP hook, which by default
/// forwards to [`Self::ckks_eval_mod_reference`].
///
/// [`CKKSEvalModOps`]: crate::api::CKKSEvalModOps
pub trait CKKSEvalModReference<BE: Backend, Rg: Ring = Standard> {
    /// Reference body of [`ckks_eval_mod`](crate::api::CKKSEvalModOps::ckks_eval_mod).
    fn ckks_eval_mod_reference<R, C, P, F, H>(
        &self,
        res: &mut R,
        ct: &mut C,
        params: &EvalMod<F, P>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Self: CKKSPolynomialEvaluationOps<BE, Rg>
            + CKKSAddOps<BE, Rg>
            + CKKSSubOps<BE, Rg>
            + CKKSMulOps<BE, Rg>
            + CKKSCopyOps<BE, Rg>
            + CnvOps<BE, Rg>
            + VecZnxRshTmpBytes
            + VecZnxBigNormalizeTmpBytes
            + VecZnxIdftApplyTmpBytes
            + GLWEBytesOf<BE>
            + CKKSRoundOps<BE, Rg>
            + CKKSMulAddOps<BE, Rg>
            + Sized,
        BE: GLWEMulPlainImpl<Rg>,
        R: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        C: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: IntPolyInfos + CKKSCtBounds + BSGSMeta + GLWEToBackendRef<BE, Rg>,
        H: GetTensorKey<BE, Rg>,
        CKKSCiphertextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos;

    /// Scratch of [`Self::ckks_eval_mod_reference`].
    fn ckks_eval_mod_tmp_bytes_reference<R, C, P, F, T>(&self, res: &R, ct: &C, params: &EvalMod<F, P>, tsk: &T) -> usize
    where
        BE: GLWEMulPlainImpl<Rg>,
        Self: CKKSAddOps<BE, Rg>
            + CKKSSubOps<BE, Rg>
            + CKKSMulOps<BE, Rg>
            + CKKSPow2Ops<BE, Rg>
            + GLWENormalize<BE, Rg>
            + CKKSCopyOps<BE, Rg>
            + GLWECopy<BE, Rg>
            + CnvOps<BE, Rg>
            + VecZnxRshTmpBytes
            + VecZnxBigNormalizeTmpBytes
            + VecZnxIdftApplyTmpBytes
            + GLWEBytesOf<BE>
            + CKKSRoundOps<BE, Rg>
            + CKKSMulAddOps<BE, Rg>,
        R: CKKSCtBounds,
        C: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos;
}

impl<BE: Backend<ZnxWord = i64>, Rg: Ring> CKKSEvalModReference<BE, Rg> for Module<BE>
where
    Module<BE>: CKKSPolynomialEvaluationOps<BE, Rg>
        + CKKSFactoredPolynomialEvaluationOps<BE, Rg>
        + CKKSAddOps<BE, Rg>
        + CKKSSubOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + CKKSCopyOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSRoundOps<BE, Rg>
        + GLWETensoring<BE, Rg>
        + GLWECopy<BE, Rg>
        + GLWENormalize<BE, Rg>,
    CKKSCiphertextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg>: GGLWEInfos + GLWETensorKeyPreparedToBackendRef<BE, Rg>,
{
    fn ckks_eval_mod_reference<R, C, P, F, H>(
        &self,
        res: &mut R,
        ct: &mut C,
        params: &EvalMod<F, P>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Self: CnvOps<BE, Rg>
            + VecZnxRshTmpBytes
            + VecZnxBigNormalizeTmpBytes
            + VecZnxIdftApplyTmpBytes
            + GLWEBytesOf<BE>
            + CKKSRoundOps<BE, Rg>
            + CKKSMulAddOps<BE, Rg>,
        BE: GLWEMulPlainImpl<Rg>,
        R: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        C: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos + GLWEToBackendRef<BE, Rg>,
        H: GetTensorKey<BE, Rg>,
    {
        crate::ensure_operand_degrees(OP, self, [res.n(), ct.n()])?;
        check_eval_mod::<_, _, _, Rg>(ct, params)?;
        if relinearizes(params) {
            let key = tensor_key_at::<BE, _, Rg>(OP, tsk, eval_mod_key_k(ct, params))?;
            ensure_scratch(OP, scratch, ckks_eval_mod_tmp_bytes_reference(self, res, ct, params, &key))?;
        } else if shaped_input_round(ct, params) {
            // An evaluation without a product has no key to size its query with, and needs none: the arena is checked
            // for the shaped round of the input it carves first.
            let (work_layout, work_meta) = params.plan.work_layout(ct);
            let work = CKKSLayout {
                glwe_layout: work_layout,
                meta: work_meta,
            };
            let bytes = BE::scratch_aligned(self.glwe_bytes_of_from_infos(&work_layout)) + self.ckks_round_tmp_bytes(&work, ct);
            ensure_scratch(OP, scratch, bytes)?;
        }
        eval_mod(self, res, ct, params, tsk, scratch)
    }

    fn ckks_eval_mod_tmp_bytes_reference<R, C, P, F, T>(&self, res: &R, ct: &C, params: &EvalMod<F, P>, tsk: &T) -> usize
    where
        BE: GLWEMulPlainImpl<Rg>,
        Self: CKKSAddOps<BE, Rg>
            + CKKSSubOps<BE, Rg>
            + CKKSMulOps<BE, Rg>
            + CKKSPow2Ops<BE, Rg>
            + GLWENormalize<BE, Rg>
            + CKKSCopyOps<BE, Rg>
            + GLWECopy<BE, Rg>
            + CnvOps<BE, Rg>
            + VecZnxRshTmpBytes
            + VecZnxBigNormalizeTmpBytes
            + VecZnxIdftApplyTmpBytes
            + GLWEBytesOf<BE>
            + CKKSRoundOps<BE, Rg>
            + CKKSMulAddOps<BE, Rg>,
        R: CKKSCtBounds,
        C: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos,
    {
        ckks_eval_mod_tmp_bytes_reference(self, res, ct, params, tsk)
    }
}

/// The name of [`ckks_eval_mod`](crate::api::CKKSEvalModOps::ckks_eval_mod) in its refusals.
const OP: &str = "ckks_eval_mod";

/// Width at which EvalMod's widest product decomposes, at which its key is looked up and pre-checked
/// ([`EvalModPlan::product_key_k`](crate::layouts::eval_mod::EvalModPlan::product_key_k)).
pub(crate) fn eval_mod_key_k<C: CKKSCtBounds, F, P>(ct: &C, params: &EvalMod<F, P>) -> TorusPrecision {
    params.plan.product_key_k(ct.log_budget()).into()
}

/// Whether EvalMod rounds a replicated input to the plan scale into a carved copy before anything else.
fn shaped_input_round<F, P, C: CKKSCtBounds>(ct: &C, params: &EvalMod<F, P>) -> bool {
    matches!(ct.slot_layout(), SlotLayout::Replicated(_)) && params.plan.work_layout(ct).0.k < ct.k()
}

/// Refuses what EvalMod cannot evaluate on an input like `ct`.
fn check_eval_mod<C, F, P, Rg: Ring>(ct: &C, params: &EvalMod<F, P>) -> Result<()>
where
    C: CKKSCtBounds,
    P: CKKSCtBounds,
{
    if params.plan.eval_mod_type == EvalModType::ExpCmplx && conjugate_invariant::<Rg>() {
        return Err(complex_refused());
    }
    ckks_ensure_operand!(
        OP,
        ct.rank().as_usize() == 1,
        "supports rank-1 ciphertexts only, got rank {}",
        ct.rank().as_usize()
    );
    if !params.plan.squares_to_extend() {
        let (constants, steps) = (
            params.range_extension_consts.as_ref().map_or(0, Vec::len),
            params.plan.f_mod_log_interval_reduction,
        );
        ckks_ensure_operand!(
            OP,
            constants == steps,
            "the range extension takes one constant per step, got {constants} for {steps} steps"
        );
    }
    if let EvalModBase::Factored { program, constants } = &params.f_mod_base {
        ckks_ensure_operand!(
            OP,
            program.input_count() == 1 && program.table_sizes() == [constants.len()],
            "the base program takes one input and one table holding its constants, got {} inputs and {} constants for tables of {:?}",
            program.input_count(),
            constants.len(),
            program.table_sizes()
        );
    }
    checked_log_budget_sub(OP, ct.log_budget(), params.consumed_bits())?;
    ensure_masked_constants(OP, ct.slot_layout(), ct.n().as_usize(), params.constants())
}

/// Whether evaluating `params` takes a ciphertext product: a polynomial of degree two or more, or with an input
/// transform, a range-extension step, or such an inverse.
fn relinearizes<F, P>(params: &EvalMod<F, P>) -> bool {
    let products = |poly: &BSGSPolynomial<P>| poly.degree() > 1 || poly.input_transform() != PolynomialInputTransform::Identity;
    let squares = params.plan.squares_to_extend() || params.range_extension_consts.is_some();
    let base = match &params.f_mod_base {
        EvalModBase::Bsgs(bsgs) => products(bsgs),
        EvalModBase::Factored { program, .. } => program_has_products(program),
    };
    base || (squares && params.plan.f_mod_log_interval_reduction > 0) || params.f_mod_inv_bsgs.as_ref().is_some_and(products)
}

/// The evaluation [`EvalModPlan`](crate::layouts::eval_mod::EvalModPlan) describes, on `ct` when its allocation holds the
/// working width, on a carved copy otherwise. A range-extension step is `res ← 2·res² − dac`, the `cos 2θ` identity, and
/// `res ← res²` on an `ExpCmplx` plan. A replicated input above the plan scale is rounded with shaping into the carved
/// copy, takes its constants as masked plaintexts, and returns to the input scale with a shaped rounding, fused into the
/// last squaring when no inverse follows it.
fn eval_mod<R, C, P, F, BE, H, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    ct: &mut C,
    params: &EvalMod<F, P>,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: CKKSPolynomialEvaluationOps<BE, Rg>
        + CKKSFactoredPolynomialEvaluationOps<BE, Rg>
        + CKKSAddOps<BE, Rg>
        + CKKSSubOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + CKKSCopyOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSRoundOps<BE, Rg>
        + GLWETensoring<BE, Rg>
        + GLWECopy<BE, Rg>
        + GLWENormalize<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    C: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: CKKSCtBounds + BSGSMeta + IntPolyInfos + GLWEToBackendRef<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
    CKKSCiphertextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
{
    if let EvalModType::CompactCosScaled(scales) = params.plan.eval_mod_type {
        return eval_mod_compact_scaled(module, res, ct, scales, tsk, scratch);
    }
    let log_delta = ct.log_delta();
    let (work_layout, work_meta) = params.plan.work_layout(ct);
    let replicated = matches!(ct.slot_layout(), SlotLayout::Replicated(_));
    // The last squaring of a replicated layout rounds straight to the input
    // scale when no inverse follows it and its square, one bit coarser when it
    // counts its doubling, sits at that scale or above.
    let square_log_delta = 2 * params.plan.f_mod_log_delta - usize::from(params.plan.counts_doubling());
    let fused = replicated && params.f_mod_inv_bsgs.is_none() && square_log_delta >= log_delta;
    let mut returned = false;
    if shaped_input_round(&*ct, params) {
        // A replicated layout drops bits to the plan scale with a shaped rounding.
        let (mut input, mut arena) = scratch.borrow().take_ckks_ciphertext_scratch(&work_layout, work_meta);
        module.ckks_round(&mut input, &*ct, &mut arena)?;
        input.set_meta(work_meta);
        eval_mod_base(module, res, input, params, tsk, arena)?;
    } else if work_layout.k <= ct.max_k() {
        let mut input = CKKSCiphertextViewMut::of(ct);
        input.set_meta(work_meta);
        input.set_k(work_layout.k);
        eval_mod_base(module, res, input, params, tsk, scratch.borrow())?;
    } else {
        let (mut input, mut arena) = scratch.borrow().take_ckks_ciphertext_scratch(&work_layout, work_meta);
        module.glwe_copy(&mut input, &*ct, &mut arena);
        input.set_meta(work_meta);
        eval_mod_base(module, res, input, params, tsk, arena)?;
    }

    if params.plan.squares_to_extend() {
        // A fused last squaring is left to `square_step`, which rounds it with shaping.
        let steps = params.plan.f_mod_log_interval_reduction;
        let fused_last = fused && steps > 0;
        for _ in 0..steps - usize::from(fused_last) {
            module.ckks_square_assign(res, tsk, scratch)?;
        }
        if fused_last {
            square_step::<_, _, P, _, _>(module, res, log_delta, None, tsk, scratch)?;
            returned = true;
        }
    } else {
        if let Some(consts) = params.range_extension_consts.as_ref() {
            let steps = params.plan.f_mod_log_interval_reduction;
            for (i, constant) in consts.iter().enumerate().take(steps) {
                if replicated {
                    // The last step of a fused EvalMod lands at the input scale.
                    let out = if fused && i + 1 == steps {
                        returned = true;
                        log_delta
                    } else {
                        res.log_delta()
                    };
                    square_step(module, res, out, Some(constant), tsk, scratch)?;
                    continue;
                }
                scratch.scope(|scratch_local| -> Result<()> {
                    let (mut squared, mut nested) = scratch_local.take_ckks_ciphertext_like_scratch(&*res);
                    module.ckks_square_into(&mut squared, &*res, tsk, &mut nested)?;
                    module.ckks_double_into(res, &squared, &mut nested)
                })?;
                module.ckks_sub_assign(res, constant, scratch)?;
            }
        }

        if let Some(inv) = params.f_mod_inv_bsgs.as_ref() {
            // The inverse consumes the base result, so this is the only
            // stage that still needs a separate working copy.
            scratch.scope(|scratch_local| {
                let (mut input, mut nested) = scratch_local.take_ckks_ciphertext_scratch(&work_layout, work_meta);
                module.ckks_copy(&mut input, &*res, &mut nested)?;
                module.ckks_eval_poly(res, &input, inv, tsk, &mut nested)
            })?;
        }
    }

    // A relabel, not a rescale: it undoes the one at entry, keeping the budget. When the plan scale is the wider one it
    // lowers `k`, which clears the canonical flag. A replicated layout returns to the input scale with a shaped rounding.
    let s_eval = params.plan.f_mod_log_delta;
    if !returned && s_eval > log_delta && replicated {
        scratch.scope(|scratch_local| -> Result<()> {
            let (mut wide, mut nested) = scratch_local.take_ckks_ciphertext_like_scratch(&*res);
            module.ckks_copy(&mut wide, &*res, &mut nested)?;
            res.set_k((wide.log_budget() + log_delta).into());
            module.ckks_round(res, &wide, &mut nested)
        })?;
    } else if !returned && s_eval != log_delta {
        res.set_log_delta(log_delta);
    }

    Ok(())
}

/// A range-extension step `res ← 2·res² − c·π_S` (`res ← res²` when `step` is
/// `None`) of a replicated layout, written at scale `2^log_delta_out`. The
/// square is kept `log_delta` bits under its scale, where the doubling is the
/// square read one bit coarser, which keeps that bit of the rescale, and the
/// masked constant adds exactly, so the division by the square's scale and the
/// return to `log_delta_out` are one shaped rounding.
fn square_step<BE, R, P, H, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    log_delta_out: usize,
    step: Option<&P>,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Module<BE>: CKKSSubOps<BE, Rg> + CKKSPow2Ops<BE, Rg> + CKKSRoundOps<BE, Rg> + GLWETensoring<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    P: CKKSCtBounds + IntPolyInfos + GLWEToBackendRef<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
{
    let lambda = res.log_delta();
    let wide_layout = GLWELayout {
        n: res.n(),
        base2k: res.base2k(),
        k: res.k(),
        rank: Rank(1),
    };
    scratch.scope(|scratch_local| -> Result<()> {
        let (mut wide, mut nested) = scratch_local.take_ckks_ciphertext_scratch(&wide_layout, res.meta());
        square_wide_into(OP, module, &mut wide, &*res, tsk, lambda, &mut nested)?;
        if let Some(constant) = step {
            wide.set_meta(crate::ckks_doubled_meta(wide.meta()));
            module.ckks_sub_assign(&mut wide, constant, &mut nested)?;
        }
        res.set_k((wide.log_budget() + log_delta_out).into());
        module.ckks_round(res, &wide, &mut nested)
    })
}

/// The base polynomial on `input`, at the working layout, its powers carved from `scratch`.
fn eval_mod_base<'a, R, P, F, BE, H, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    mut input: CKKSCiphertextViewMut<'a, BE, Rg>,
    params: &EvalMod<F, P>,
    tsk: &H,
    mut scratch: ScratchArena<'a, BE>,
) -> Result<()>
where
    BE: Backend + 'a,
    Module<BE>: CKKSPolynomialEvaluationOps<BE, Rg>
        + CKKSFactoredPolynomialEvaluationOps<BE, Rg>
        + CKKSAddOps<BE, Rg>
        + CKKSSubOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + CKKSCopyOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + GLWENormalize<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    P: CKKSCtBounds + BSGSMeta + IntPolyInfos + GLWEToBackendRef<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
    CKKSCiphertextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
{
    let bsgs = match &params.f_mod_base {
        EvalModBase::Bsgs(bsgs) => bsgs,
        EvalModBase::Factored { program, constants } => {
            if let Some(offset) = params.f_mod_input_offset.as_ref() {
                module.ckks_add_assign(&mut input, offset, &mut scratch)?;
            }
            let encoded = program.bind(vec![constants.as_slice()])?;
            return module.ckks_eval_poly_factored(res, &[&input], &encoded, tsk, &mut scratch);
        }
    };
    ensure_baby_steps::<BE, _, Rg>(OP, bsgs)?;
    // The identity transform takes `input` itself as the first power, with no copy.
    if bsgs.input_transform() == PolynomialInputTransform::Identity {
        return eval_poly_on_power(module, res, input, bsgs, tsk, params.plan.counts_doubling(), scratch).map(|_| ());
    }
    if let Some(offset) = params.f_mod_input_offset.as_ref() {
        module.ckks_add_assign(&mut input, offset, &mut scratch)?;
    }
    eval_poly_in::<_, CKKSCiphertextViewMut<'a, BE, Rg>, _, _, _, _, Rg>(
        module,
        res,
        &input,
        bsgs,
        tsk,
        params.plan.counts_doubling(),
        scratch,
    )
}

/// The refusal of `ExpCmplx` on a ring of real slots.
fn complex_refused() -> crate::CKKSError {
    crate::CKKSCompositionError::InvalidPlan {
        plan: "EvalModPlan",
        reason: "ExpCmplx needs complex slots, which the conjugate-invariant ring has not".into(),
    }
    .into()
}

/// Adds a 44-bit quantized scalar `x_int` (`x_int / 2^44`) into coefficient 0 of column 0 of a
/// canonical rank-1 GLWE ciphertext at torus width `k`, scale `2^s`, and radix `2^base2k`.
fn add_scalar_glwe<BE: Backend<ZnxWord = i64>, Rg: Ring>(
    data: &mut VecZnxBackendMut<'_, BE, Rg>,
    base2k: usize,
    k: usize,
    s: usize,
    x_int: i64,
) {
    if x_int == 0 {
        return;
    }
    let l = k.div_ceil(base2k);
    let pad = l * base2k - k;
    let bit_pos = (s - compact_cosine::COEFF_LOG_DELTA) + pad;
    let limb_up = bit_pos / base2k;
    if limb_up >= l {
        return;
    }
    let bit_rem = bit_pos % base2k;
    let start_limb = l - 1 - limb_up;
    let half = 1i128 << (base2k - 1);
    let mask = (1i128 << base2k) - 1;
    let shape = data.shape();
    let mut c = (x_int as i128) << bit_rem;

    if let Some(host_bytes) = BE::as_host_bytes_mut(data.data_mut()) {
        let words: &mut [i64] = bytemuck::cast_slice_mut(host_bytes);
        for j in (0..=start_limb).rev() {
            let off = shape.scalar_offset(0, j);
            c += words[off] as i128;
            words[off] = (((c + half) & mask) - half) as i64;
            c = (c + half) >> base2k;
            if c == 0 {
                break;
            }
        }
        return;
    }

    let word_bytes = std::mem::size_of::<i64>();
    let mut cur = 0i64;
    for j in (0..=start_limb).rev() {
        let byte_off = shape.scalar_offset(0, j) * word_bytes;
        {
            let view = BE::region_ref_mut(data.data_mut(), byte_off, word_bytes);
            BE::copy_view_to_host(&view, bytemuck::bytes_of_mut(&mut cur));
        }
        c += cur as i128;
        let updated = (((c + half) & mask) - half) as i64;
        {
            let mut dst_view = BE::region_mut_ref(data.data_mut(), byte_off, word_bytes);
            BE::copy_host_to_view(&mut dst_view, bytemuck::bytes_of(&updated));
        }
        c = (c + half) >> base2k;
        if c == 0 {
            break;
        }
    }
}

#[derive(Clone, Copy)]
struct SyncMutI64(*mut i64);
unsafe impl Sync for SyncMutI64 {}
unsafe impl Send for SyncMutI64 {}
impl SyncMutI64 {
    #[inline(always)]
    fn get(&self) -> *mut i64 {
        self.0
    }
}

/// Exact `i128` affine quartic `f = q + (a_int / 2^44) * t + (b_int / 2^44) * z` on host-resident
/// balanced base-`2^base2k` buffers, rounded ties-to-even to `k_q` fractional bits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn affine_quartic_host<E: TaskExecutor>(
    n: usize,
    base2k: usize,
    z_slice: &[i64],
    z_shape: VecZnxShape,
    k_z: usize,
    t_slice: &[i64],
    t_shape: VecZnxShape,
    k_t: usize,
    q_slice: &[i64],
    q_shape: VecZnxShape,
    k_q: usize,
    f_slice: &mut [i64],
    f_shape: VecZnxShape,
    s_z: usize,
    s_t: usize,
    a_int: i64,
    b_int: i64,
) {
    assert!((1..=62).contains(&base2k), "base2k ({base2k}) must be in 1..=62");
    let l_z = k_z.div_ceil(base2k);
    let l_t = k_t.div_ceil(base2k);
    let l_q = k_q.div_ceil(base2k);
    let pad = l_q * base2k - k_q;
    let shift_z = s_z + s_t - compact_cosine::COEFF_LOG_DELTA;
    let shift_t = s_t - compact_cosine::COEFF_LOG_DELTA;
    let z_limb_shift = shift_z / base2k;
    let z_bit_shift = shift_z % base2k;
    let z_rem_bits = base2k - z_bit_shift;
    let z_lo_mask = (1i128 << z_rem_bits) - 1;
    let t_limb_shift = shift_t / base2k;
    let t_bit_shift = shift_t % base2k;
    let t_rem_bits = base2k - t_bit_shift;
    let t_lo_mask = (1i128 << t_rem_bits) - 1;
    let half = 1i128 << (base2k - 1);
    let mask = (1i128 << base2k) - 1;
    let top = l_q
        .max(l_z.saturating_sub(z_limb_shift))
        .max(l_t.saturating_sub(t_limb_shift));
    let a = a_int as i128;
    let b = b_int as i128;
    let chunk = 128usize.min(n);
    let chunks_per_col = n.div_ceil(chunk);
    let f_ptr = SyncMutI64(f_slice.as_mut_ptr());

    E::for_each(2 * chunks_per_col, |task| {
        let col = task / chunks_per_col;
        let start = (task % chunks_per_col) * chunk;
        let len = (n - start).min(chunk);
        let mut carry = [0i128; 128];
        let mut sticky = [0i128; 128];
        let mut last_rem = [0i128; 128];

        for j in (0..top).rev() {
            let z_base = (j + z_limb_shift < l_z).then(|| z_shape.scalar_offset(col, j + z_limb_shift) + start);
            let t_base = (j + t_limb_shift < l_t).then(|| t_shape.scalar_offset(col, j + t_limb_shift) + start);
            let q_base = (j < l_q).then(|| q_shape.scalar_offset(col, j) + start);
            let f_base = (j < l_q).then(|| f_shape.scalar_offset(col, j) + start);

            for h in 0..len {
                let mut d = carry[h];
                let mut next_carry_extra = 0i128;
                if let Some(zb) = z_base {
                    let vz = (z_slice[zb + h] as i128) * b;
                    d += (vz & z_lo_mask) << z_bit_shift;
                    next_carry_extra += vz >> z_rem_bits;
                }
                if let Some(tb) = t_base {
                    let vt = (t_slice[tb + h] as i128) * a;
                    d += (vt & t_lo_mask) << t_bit_shift;
                    next_carry_extra += vt >> t_rem_bits;
                }
                if let Some(qb) = q_base {
                    d += q_slice[qb + h] as i128;
                }
                if j >= l_q {
                    if pad == 0 && j == l_q {
                        last_rem[h] = d & mask;
                    } else {
                        sticky[h] |= i128::from((d & mask) != 0);
                    }
                    carry[h] = (d >> base2k) + next_carry_extra;
                    continue;
                }
                if j + 1 == l_q {
                    if pad > 0 {
                        let half_pad = 1i128 << (pad - 1);
                        d += half_pad - 1 + (((d >> pad) & 1) | sticky[h]);
                        d &= -(1i128 << pad);
                    } else {
                        let lr = last_rem[h];
                        let round_up = lr > half || (lr == half && (sticky[h] != 0 || (d & 1) != 0));
                        d += i128::from(round_up);
                    }
                }
                // SAFETY: each task writes a disjoint `(col, start..start+len)` slice of `f_slice`.
                unsafe {
                    *f_ptr.get().add(f_base.unwrap() + h) = (((d + half) & mask) - half) as i64;
                }
                carry[h] = ((d + half) >> base2k) + next_carry_extra;
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn affine_quartic_glwe<BE: Backend<ZnxWord = i64>, Rg: Ring>(
    z: &VecZnxBackendRef<'_, BE, Rg>,
    k_z: usize,
    t: &VecZnxBackendRef<'_, BE, Rg>,
    k_t: usize,
    q: &VecZnxBackendRef<'_, BE, Rg>,
    k_q: usize,
    f: &mut VecZnxBackendMut<'_, BE, Rg>,
    base2k: usize,
    s_z: usize,
    s_t: usize,
    s_q: usize,
    c: &[i64],
) {
    let n = q.n();
    let (z_shape, t_shape, q_shape, f_shape) = (z.shape(), t.shape(), q.shape(), f.shape());
    if let (Some(zb), Some(tb), Some(qb), Some(fb)) = (
        BE::as_host_bytes_ref(z.data()),
        BE::as_host_bytes_ref(t.data()),
        BE::as_host_bytes_ref(q.data()),
        BE::as_host_bytes_mut(f.data_mut()),
    ) {
        affine_quartic_host::<BE::TaskExecutor>(
            n,
            base2k,
            bytemuck::cast_slice(zb),
            z_shape,
            k_z,
            bytemuck::cast_slice(tb),
            t_shape,
            k_t,
            bytemuck::cast_slice(qb),
            q_shape,
            k_q,
            bytemuck::cast_slice_mut(fb),
            f_shape,
            s_z,
            s_t,
            c[0],
            c[1],
        );
    } else {
        // Staging path for device-resident backends.
        let copy_out = |v: &VecZnxBackendRef<'_, BE, Rg>, l: usize| -> (Vec<i64>, VecZnxShape) {
            let mut host = vec![0i64; 2 * l * n];
            let dense = VecZnxShape::new(n, 2, l);
            let row_bytes = n * std::mem::size_of::<i64>();
            for limb in 0..l {
                for col in 0..2 {
                    let src_off = v.shape().scalar_offset(col, limb) * std::mem::size_of::<i64>();
                    let dst_off = dense.scalar_offset(col, limb);
                    let view = BE::region_ref(v.data(), src_off, row_bytes);
                    BE::copy_view_to_host(&view, bytemuck::cast_slice_mut(&mut host[dst_off..dst_off + n]));
                }
            }
            (host, dense)
        };
        let (l_z, l_t, l_q) = (k_z.div_ceil(base2k), k_t.div_ceil(base2k), k_q.div_ceil(base2k));
        let (z_host, z_dense) = copy_out(z, l_z);
        let (t_host, t_dense) = copy_out(t, l_t);
        let (q_host, q_dense) = copy_out(q, l_q);
        let mut f_host = vec![0i64; 2 * l_q * n];
        let f_dense = VecZnxShape::new(n, 2, l_q);
        affine_quartic_host::<BE::TaskExecutor>(
            n,
            base2k,
            &z_host,
            z_dense,
            k_z,
            &t_host,
            t_dense,
            k_t,
            &q_host,
            q_dense,
            k_q,
            &mut f_host,
            f_dense,
            s_z,
            s_t,
            c[0],
            c[1],
        );
        let row_bytes = n * std::mem::size_of::<i64>();
        for limb in 0..l_q {
            for col in 0..2 {
                let src_off = f_dense.scalar_offset(col, limb);
                let dst_off = f_shape.scalar_offset(col, limb) * std::mem::size_of::<i64>();
                let mut dst_view = BE::region_mut_ref(f.data_mut(), dst_off, row_bytes);
                BE::copy_host_to_view(&mut dst_view, bytemuck::cast_slice(&f_host[src_off..src_off + n]));
            }
        }
    }
    add_scalar_glwe::<BE, Rg>(f, base2k, k_q, s_q, c[2]);
}

/// Evaluates [`EvalModType::CompactCosScaled`] on `ct` into `res` using exact per-level scales
/// `scales`, dispatching every square/product through [`GLWETensoring`] so backends with fused
/// one-pass tensor engines (e.g. AVX2 CI) accelerate it automatically while staying bit-exact
/// with the portable reference.
fn eval_mod_compact_scaled<R, C, BE, H, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    ct: &mut C,
    scales: [usize; 8],
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GLWETensoring<BE, Rg> + GLWECopy<BE, Rg> + GLWENormalize<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    C: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    H: GetTensorKey<BE, Rg>,
{
    let base2k = ct.base2k().as_usize();
    ckks_ensure_operand!(OP, (1..=62).contains(&base2k), "CompactCosScaled requires base2k in 1..=62");
    let orig_log_delta = ct.log_delta();
    let orig_meta = ct.meta();
    let mut k = [0usize; 9];
    let mut budget = ct.log_budget();
    for i in 0..8 {
        k[i] = budget + scales[i];
        budget -= scales[i];
    }
    k[8] = budget + scales[0];
    let constants = compact_cosine::scaled_constants();

    let ct_n = ct.n();
    let ct_base2k = ct.base2k();
    let ct_layout = |width: usize, scale: usize| CKKSLayout {
        glwe_layout: GLWELayout {
            n: ct_n,
            base2k: ct_base2k,
            k: width.into(),
            rank: Rank(1),
        },
        meta: poulpy_core::layouts::GLWEPlaintextMeta {
            scale: crate::Scale::Log(scale),
            ..orig_meta
        },
    };

    scratch.scope(|scratch| {
        let (mut z, scratch) =
            scratch.take_ckks_ciphertext_scratch::<_, Rg>(&ct_layout(k[1], scales[1]), ct_layout(k[1], scales[1]).meta);
        let (mut t, scratch) =
            scratch.take_ckks_ciphertext_scratch::<_, Rg>(&ct_layout(k[2], scales[2]), ct_layout(k[2], scales[2]).meta);
        let (mut q, scratch) =
            scratch.take_ckks_ciphertext_scratch::<_, Rg>(&ct_layout(k[3], scales[3]), ct_layout(k[3], scales[3]).meta);
        let (mut f, scratch) =
            scratch.take_ckks_ciphertext_scratch::<_, Rg>(&ct_layout(k[3], scales[3]), ct_layout(k[3], scales[3]).meta);
        let (mut g, scratch) =
            scratch.take_ckks_ciphertext_scratch::<_, Rg>(&ct_layout(k[3], scales[3]), ct_layout(k[3], scales[3]).meta);
        let (mut u, scratch) =
            scratch.take_ckks_ciphertext_scratch::<_, Rg>(&ct_layout(k[4], scales[4]), ct_layout(k[4], scales[4]).meta);
        let (mut v, mut scratch) =
            scratch.take_ckks_ciphertext_scratch::<_, Rg>(&ct_layout(k[4], scales[4]), ct_layout(k[4], scales[4]).meta);

        // Prepare canonical entry ciphertext `x` at `(k[0], scales[0])`.
        if k[0] <= ct.max_k().as_usize() {
            let mut x = CKKSCiphertextViewMut::of(ct);
            x.set_meta(ct_layout(k[0], scales[0]).meta);
            x.set_k(k[0].into());
            if !x.to_backend_ref().is_canonical() {
                module.glwe_normalize_assign(&mut x, &mut scratch.borrow());
            }
            add_scalar_glwe::<BE, Rg>(x.to_backend_mut().data_mut(), base2k, k[0], scales[0], constants[16]);
            module.glwe_square_relinearize(k[0], &mut z, k[1].into(), &x, tsk, &mut scratch.borrow());
        } else {
            let (mut x, mut rest) = scratch
                .borrow()
                .take_ckks_ciphertext_scratch::<_, Rg>(&ct_layout(k[0], scales[0]), ct_layout(k[0], scales[0]).meta);
            module.glwe_copy(&mut x, &*ct, &mut rest);
            if !x.to_backend_ref().is_canonical() {
                module.glwe_normalize_assign(&mut x, &mut rest);
            }
            add_scalar_glwe::<BE, Rg>(x.to_backend_mut().data_mut(), base2k, k[0], scales[0], constants[16]);
            module.glwe_square_relinearize(k[0], &mut z, k[1].into(), &x, tsk, &mut rest);
        }
        z.set_k(k[1].into());
        add_scalar_glwe::<BE, Rg>(z.to_backend_mut().data_mut(), base2k, k[1], scales[1], constants[0]);

        module.glwe_square_relinearize(k[1], &mut t, k[2].into(), &z, tsk, &mut scratch.borrow());
        t.set_k(k[2].into());

        module.glwe_square_relinearize(k[2], &mut q, k[3].into(), &t, tsk, &mut scratch.borrow());
        q.set_k(k[3].into());

        // First octic: u = F0 * F1 + c[7]
        {
            let (z_ref, t_ref, q_ref) = (z.to_backend_ref(), t.to_backend_ref(), q.to_backend_ref());
            affine_quartic_glwe::<BE, Rg>(
                z_ref.data(),
                k[1],
                t_ref.data(),
                k[2],
                q_ref.data(),
                k[3],
                f.to_backend_mut().data_mut(),
                base2k,
                scales[1],
                scales[2],
                scales[3],
                &constants[1..4],
            );
            affine_quartic_glwe::<BE, Rg>(
                z_ref.data(),
                k[1],
                t_ref.data(),
                k[2],
                q_ref.data(),
                k[3],
                g.to_backend_mut().data_mut(),
                base2k,
                scales[1],
                scales[2],
                scales[3],
                &constants[4..7],
            );
        }
        f.set_k(k[3].into());
        f.set_canonical(true);
        g.set_k(k[3].into());
        g.set_canonical(true);
        module.glwe_mul_relinearize(k[3], &mut u, k[4].into(), &f, &g, tsk, &mut scratch.borrow());
        u.set_k(k[4].into());
        add_scalar_glwe::<BE, Rg>(u.to_backend_mut().data_mut(), base2k, k[4], scales[4], constants[7]);

        // Second octic: v = F2 * F3 + c[14]
        {
            let (z_ref, t_ref, q_ref) = (z.to_backend_ref(), t.to_backend_ref(), q.to_backend_ref());
            affine_quartic_glwe::<BE, Rg>(
                z_ref.data(),
                k[1],
                t_ref.data(),
                k[2],
                q_ref.data(),
                k[3],
                f.to_backend_mut().data_mut(),
                base2k,
                scales[1],
                scales[2],
                scales[3],
                &constants[8..11],
            );
            affine_quartic_glwe::<BE, Rg>(
                z_ref.data(),
                k[1],
                t_ref.data(),
                k[2],
                q_ref.data(),
                k[3],
                g.to_backend_mut().data_mut(),
                base2k,
                scales[1],
                scales[2],
                scales[3],
                &constants[11..14],
            );
        }
        f.set_k(k[3].into());
        f.set_canonical(true);
        g.set_k(k[3].into());
        g.set_canonical(true);
        module.glwe_mul_relinearize(k[3], &mut v, k[4].into(), &f, &g, tsk, &mut scratch.borrow());
        v.set_k(k[4].into());
        add_scalar_glwe::<BE, Rg>(v.to_backend_mut().data_mut(), base2k, k[4], scales[4], constants[14]);

        // Base output: z = u * v + c[15]
        z.set_k(k[5].into());
        module.glwe_mul_relinearize(k[4], &mut z, k[5].into(), &u, &v, tsk, &mut scratch.borrow());
        add_scalar_glwe::<BE, Rg>(z.to_backend_mut().data_mut(), base2k, k[5], scales[5], constants[15]);

        // Three fused angle doublings: 2 * y^2 - c_j (cnv_offset = k[i] + 1 folds the factor of 2).
        t.set_k(k[6].into());
        module.glwe_square_relinearize(k[5] + 1, &mut t, k[6].into(), &z, tsk, &mut scratch.borrow());
        add_scalar_glwe::<BE, Rg>(t.to_backend_mut().data_mut(), base2k, k[6], scales[6], constants[17]);

        q.set_k(k[7].into());
        module.glwe_square_relinearize(k[6] + 1, &mut q, k[7].into(), &t, tsk, &mut scratch.borrow());
        add_scalar_glwe::<BE, Rg>(q.to_backend_mut().data_mut(), base2k, k[7], scales[7], constants[18]);

        res.set_k(k[8].into());
        module.glwe_square_relinearize(k[7] + 1, res, k[8].into(), &q, tsk, &mut scratch.borrow());
        add_scalar_glwe::<BE, Rg>(res.to_backend_mut().data_mut(), base2k, k[8], scales[0], constants[19]);
    });

    res.set_meta(poulpy_core::layouts::GLWEPlaintextMeta {
        scale: crate::Scale::Log(scales[0]),
        ..orig_meta
    });
    res.set_k(k[8].into());
    res.set_canonical(true);
    if scales[0] != orig_log_delta {
        res.set_log_delta(orig_log_delta);
    }
    Ok(())
}

pub use super::eval_mod_scratch::ckks_eval_mod_tmp_bytes_reference;

#[cfg(test)]
mod tests {
    use super::*;
    use poulpy_hal::execution::SerialTaskExecutor;

    #[test]
    fn quartic_low_bits() {
        // Exercises r002's A*t/2^44 = even integer + 1/2 + 2^-44 regression, signed neighbors,
        // both halfway parities, and both pad > 0 (base2k=52) and pad == 0 (base2k=30).
        let c = compact_cosine::scaled_constants();
        assert_eq!(c[8], 75625276925503);
        let scales = [52usize, 58, 58, 58, 54, 51, 50, 50];
        let mut cases = Vec::new();
        for &x in &[4656218540479i128, 1 << 43, 3 << 43, 0, 1 << 35] {
            for h in -8..=8 {
                cases.extend([x + h, -x - h]);
            }
        }
        let n = 256usize;
        for (base2k, k_z, k_t, k_q) in [(52usize, 1106usize, 1048usize, 990usize), (30, 1106, 1048, 990)] {
            let (l_z, l_t, l_q) = (k_z.div_ceil(base2k), k_t.div_ceil(base2k), k_q.div_ceil(base2k));
            let (z_shape, t_shape, q_shape, f_shape) = (
                VecZnxShape::new(n, 2, l_z),
                VecZnxShape::new(n, 2, l_t),
                VecZnxShape::new(n, 2, l_q),
                VecZnxShape::new(n, 2, l_q),
            );
            let z = vec![0i64; 2 * l_z * n];
            let mut t = vec![0i64; 2 * l_t * n];
            let q = vec![0i64; 2 * l_q * n];
            let mut out = vec![0i64; 2 * l_q * n];
            let half = 1i128 << (base2k - 1);
            let mask = (1i128 << base2k) - 1;
            for (i, &val) in cases.iter().enumerate() {
                let mut v = val << (l_t * base2k - k_t);
                for j in (0..l_t).rev() {
                    let off = t_shape.scalar_offset(0, j) + 1 + i;
                    t[off] = (((v + half) & mask) - half) as i64;
                    v = (v + half) >> base2k;
                }
                assert_eq!(v, 0);
            }
            affine_quartic_host::<SerialTaskExecutor>(
                n, base2k, &z, z_shape, k_z, &t, t_shape, k_t, &q, q_shape, k_q, &mut out, f_shape, scales[1], scales[2], c[8],
                c[9],
            );
            for (i, &val) in cases.iter().enumerate() {
                let mut got: i128 = 0;
                for j in 0..l_q {
                    got = (got << base2k) + out[f_shape.scalar_offset(0, j) + 1 + i] as i128;
                }
                got >>= l_q * base2k - k_q;
                let x = c[8] as i128 * val;
                let rem = x & ((1 << 44) - 1);
                let want = (x >> 44) + i128::from(rem > (1 << 43) || (rem == (1 << 43) && ((x >> 44) & 1) == 1));
                assert_eq!(got, want, "base2k={base2k} case {i} val={val}");
            }
        }
    }
}
