//! The compiled form of a plan: the resident matrices and the encoded EvalMod, reused across bootstraps.

use anyhow::Result;
use poulpy_core::{
    GLWEDiagonalProd, GLWEDirectLinear,
    layouts::{
        Base2K, GLWEDirectLinearDiagonalsPrepared, GLWEToBackendRef, LinearTransformation, LinearTransformationPlan, galois_at,
    },
};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    api::{ReimFFT, ReimIFFT, ReimM},
    layouts::{Backend, ConjugateInvariant, DataView, MatZnx, Module, ScratchArena, Standard as HalStandard, ZnxViewMut},
};

use crate::{
    CKKSCtBounds, SlotLayout,
    api::{
        CKKSDFTMatrixOps, CKKSDFTMatrixPreparedFactory, CKKSDFTOps, CKKSEncodingHostOps, CKKSEncodingOps, CKKSEncodingScalar,
        CKKSRightOperandPreparedFactory,
    },
    layouts::{
        CKKSDFTFactors, CKKSPlaintextOwned, CKKSRightOperandPrepared, DFTMatrix, DFTMatrixFactors, DFTMatrixPrepared, DFTPlan,
        Decode, Encode, EvalMod, EvalModPlan, GroupedPublicFftPlan, ModRaiseFirstFactor, ModRaisePrepared, Split, Standard,
        dft_matrices::ckks_dft_matrices_gen, eval_mod::ckks_eval_mod_compile, mod_raise::first_factor_prepare,
    },
    numerics::CKKSFloat,
    oep::{CKKSEncodingImpl, with_encoding_plans},
    reference::encoding::EncodingPermutation,
};

use super::{
    BootstrappingPipeline, BootstrappingPlan, CIConversion, EvalModCIPrepared, EvalModRing,
    eval_mod_ci::{CIPre, EvalModCI},
    key_widths::{RotationKeyOffsets, StageWidths},
};

/// Compiled [`BootstrappingPlan`]: the resident DFT matrices and encoded EvalMod
/// the bootstrapping pipeline evaluates.
///
/// Built once by [`Self::compile`] and reused across bootstraps. The
/// `SplitRealAndImag` format is used for both transforms so the real and
/// imaginary coefficient halves can be reduced independently by EvalMod.
pub struct BootstrappingContextPrepared<BE: Backend, F> {
    /// The plan the context was compiled from, at the degree it was compiled for: the recipe
    /// of its keys.
    pub(crate) plan: BootstrappingPlan,
    /// `log2` of the degree of the ciphertexts the context bootstraps, see [`Self::bootstrap_degree`].
    log_n: usize,
    /// Prepared CoeffsToSlots matrix (homomorphic encoding).
    ///
    /// The plan constructor scales this transform for its EvalMod variant.
    coeffs_to_slots: DFTMatrixPrepared<BE, Encode, Split>,

    /// The modulus raise and, when the plan leaves it there ([`DFTPlan::with_first_factor_on_raise`]), the first
    /// CoeffsToSlots factor: one giant step per diagonal, the diagonal rotated back by its own index. Each diagonal is
    /// prepared once for the products on a ciphertext of a few limbs.
    pub(crate) mod_raise: ModRaisePrepared<BE>,

    /// Prepared bypass CoeffsToSlots matrix
    coeffs_to_slots_bypass: Option<DFTMatrixPrepared<BE, Encode, Split>>,

    /// Prepared SlotsToCoeffs matrix (homomorphic decoding). S2C-first plans
    /// cancel the initial real/imaginary split and normalize functional messages.
    /// Empty factor list when [`BootstrappingPlan::s2c_direct`] is enabled.
    slots_to_coeffs: DFTMatrixPrepared<BE, Decode, Split>,

    /// Prepared public integer diagonals for direct SlotsToCoeffs stages
    /// (empty unless [`BootstrappingPlan::s2c_direct`] is enabled).
    direct_s2c_diagonals: Vec<GLWEDirectLinearDiagonalsPrepared<BE::OwnedBuf, BE>>,

    /// EvalMod's encoding when it runs on the standard ring.
    eval_mod: Option<EvalMod<F, CKKSPlaintextOwned<BE>>>,

    /// EvalMod's plaintexts on the conjugate-invariant ring.
    eval_mod_ci: Option<EvalModCIPrepared<BE, F>>,

    /// The offsets of the rotation keys at the compile degree, which every entry check reads.
    rotation_key_offsets: Vec<RotationKeyOffsets>,
}

// A context holds `Split` matrices, evaluated unsplit: see `ckks_coeffs_to_slots_assign` for the scale.
impl<BE: Backend, F> CKKSDFTFactors<BE, Encode, Standard> for BootstrappingContextPrepared<BE, F> {
    type Diagonal = <DFTMatrixPrepared<BE, Encode, Split> as CKKSDFTFactors<BE, Encode, Split>>::Diagonal;

    fn dft_plan(&self) -> &DFTPlan {
        self.coeffs_to_slots.dft_plan()
    }

    fn factors<'a>(&'a self) -> impl Iterator<Item = &'a LinearTransformation<Self::Diagonal>>
    where
        BE: 'a,
        Encode: 'a,
        Standard: 'a,
    {
        self.coeffs_to_slots.factors()
    }

    fn factor_plans(&self) -> &[LinearTransformationPlan] {
        self.coeffs_to_slots.factor_plans()
    }
}

impl<BE: Backend, F> BootstrappingContextPrepared<BE, F> {
    /// The offsets of the rotation keys at the compile degree.
    pub(crate) fn rotation_key_offsets(&self) -> &[RotationKeyOffsets] {
        &self.rotation_key_offsets
    }

    pub(super) fn takes_a_mask(&self) -> bool {
        self.plan.pipeline() == BootstrappingPipeline::S2CFirst
            && self.slots_to_coeffs.plan().slot_layout() == SlotLayout::Full
            && self.plan.eval_mod_ring() == EvalModRing::Standard
            && self.coeffs_to_slots_bypass.is_none()
            && self.plan.functional_message_modulus.is_none()
    }

    /// The stages that set the widths at which a bootstrap uses its keys.
    pub(crate) fn stage_widths(&self) -> StageWidths<'_> {
        StageWidths {
            coeffs_to_slots: self.coeffs_to_slots.plan(),
            coeffs_to_slots_bypass: self.coeffs_to_slots_bypass.as_ref().map(|bypass| bypass.plan()),
            slots_to_coeffs: self.slots_to_coeffs.plan(),
            ..self.plan.stage_widths()
        }
    }

    pub(crate) fn functional_message_modulus(&self) -> Option<usize> {
        self.plan.functional_message_modulus
    }

    /// Extra scale bits used during CoeffsToSlots.
    pub fn c2s_guard_bits(&self) -> usize {
        self.plan.c2s_guard_bits()
    }

    /// `log2` of the gap of the plaintexts, see [`BootstrappingPlan::with_log_gap`].
    pub fn log_gap(&self) -> usize {
        self.plan.log_gap()
    }

    /// The degree `N` of the bootstrap: `2·g` times the slots of the transforms, `g` the gap of the plaintexts.
    pub(crate) fn bootstrap_degree(&self) -> usize {
        1 << self.log_n
    }

    /// Selected ModUp/EvalMod pipeline.
    pub fn pipeline(&self) -> BootstrappingPipeline {
        self.plan.pipeline()
    }

    /// Prepared CoeffsToSlots matrix.
    pub fn coeffs_to_slots(&self) -> &DFTMatrixPrepared<BE, Encode, Split> {
        &self.coeffs_to_slots
    }

    /// The modulus raise of this context, the step's operand with the first factor it may carry.
    pub fn mod_raise(&self) -> &ModRaisePrepared<BE> {
        &self.mod_raise
    }

    /// First CoeffsToSlots factor, when the modulus raise applies it
    /// ([`DFTPlan::with_first_factor_on_raise`]); [`Self::coeffs_to_slots`]
    /// then holds the remaining factors.
    pub fn coeffs_to_slots_first_factor(&self) -> Option<&ModRaiseFirstFactor<CKKSRightOperandPrepared<BE>>> {
        self.mod_raise.first_factor.as_ref()
    }

    /// Prepared EvalRound+ bypass matrix, when enabled.
    pub fn coeffs_to_slots_bypass(&self) -> Option<&DFTMatrixPrepared<BE, Encode, Split>> {
        self.coeffs_to_slots_bypass.as_ref()
    }

    /// Prepared SlotsToCoeffs matrix.
    pub fn slots_to_coeffs(&self) -> &DFTMatrixPrepared<BE, Decode, Split> {
        &self.slots_to_coeffs
    }

    /// Prepared public integer diagonals for direct SlotsToCoeffs stages
    /// (empty unless [`BootstrappingPlan::s2c_direct`] is enabled).
    pub fn direct_s2c_diagonals(&self) -> &[GLWEDirectLinearDiagonalsPrepared<BE::OwnedBuf, BE>] {
        &self.direct_s2c_diagonals
    }

    /// Whether SlotsToCoeffs uses direct weighted-key linear stages.
    pub fn s2c_direct(&self) -> bool {
        self.plan.s2c_direct()
    }

    /// Pre-S2C power-of-two input amplification exponent (`0` by default).
    pub fn input_log_amplify(&self) -> usize {
        self.plan.input_log_amplify()
    }

    /// Encoded, backend-resident EvalMod circuit, when EvalMod runs on the
    /// standard ring, with masked constants on a replicated plan; [`Self::eval_mod_ci`] holds it on the
    /// conjugate-invariant ring.
    pub fn eval_mod(&self) -> Option<&EvalMod<F, CKKSPlaintextOwned<BE>>> {
        self.eval_mod.as_ref()
    }

    /// The EvalMod plan, on either ring.
    pub fn eval_mod_plan(&self) -> &EvalModPlan {
        self.plan.eval_mod()
    }

    /// The ring EvalMod runs on.
    pub fn eval_mod_ring(&self) -> EvalModRing {
        self.plan.eval_mod_ring()
    }

    /// EvalMod on the conjugate-invariant ring and its conversions, for a plan on that ring.
    pub fn eval_mod_ci(&self) -> Option<&EvalModCIPrepared<BE, F>> {
        self.eval_mod_ci.as_ref()
    }

    /// Ephemeral sparse-secret weight required by the compiled recipe.
    pub fn sparse_secret_hamming_weight(&self) -> Option<usize> {
        self.plan.sparse_secret_hamming_weight()
    }
}

/// A bootstrapping context before preparation, the unprepared stage of a [`BootstrappingContextPrepared`]: the
/// generated DFT matrices and the encoded EvalMod, before the matrices are prepared.
///
/// Built by [`BootstrappingContextPrepared::compile_unprepared`]. Preparation is a
/// separate step so that its scratch can be sized with
/// [`Self::prepare_tmp_bytes`], which follows the backend's selected
/// preparation budget.
pub struct BootstrappingContext<BE: Backend, F> {
    plan: BootstrappingPlan,
    log_n: usize,
    base2k: Base2K,
    coeffs_to_slots: DFTMatrix<BE, Encode, Split>,
    coeffs_to_slots_first_factor: Option<ModRaiseFirstFactor<CKKSPlaintextOwned<BE>>>,
    coeffs_to_slots_bypass: Option<DFTMatrix<BE, Encode, Split>>,
    slots_to_coeffs: DFTMatrix<BE, Decode, Split>,
    direct_s2c_diagonals: Vec<(Vec<i64>, MatZnx<AlignedBuf, i64, HalStandard>)>,
    eval_mod: Option<EvalMod<F, CKKSPlaintextOwned<BE>>>,
    eval_mod_ci: Option<EvalModCI<BE, F>>,
}

/// Wrapper implementing HAL `ReimFFT` / `ReimIFFT` over a backend's cached `CKKSEncodingImpl<f64>` plans.
struct CachedEncodingFft<'a, BE: CKKSEncodingImpl<f64, HalStandard>> {
    module: &'a Module<BE>,
    plans: &'a BE::Plans,
    m: usize,
}

impl<BE: CKKSEncodingImpl<f64, HalStandard>> ReimM for CachedEncodingFft<'_, BE> {
    fn m(&self) -> usize {
        self.m
    }
}

impl<BE: CKKSEncodingImpl<f64, HalStandard>> ReimFFT<f64> for CachedEncodingFft<'_, BE> {
    fn reim_fft(&self, data: &mut [f64]) {
        BE::ckks_encoding_reim_fft_host_with_plan(self.module, self.plans, data)
            .expect("cached encoding ReimFFT failed for valid period");
    }
}

impl<BE: CKKSEncodingImpl<f64, HalStandard>> ReimIFFT<f64> for CachedEncodingFft<'_, BE> {
    fn reim_ifft(&self, data: &mut [f64]) {
        BE::ckks_encoding_reim_ifft_host_with_plan(self.module, self.plans, data)
            .expect("cached encoding ReimIFFT failed for valid period");
    }
}

/// Un-prerotated integer diagonals and their Galois elements for one direct S2C stage.
pub(crate) type DirectS2CDiagonalStage = (Vec<i64>, MatZnx<AlignedBuf, i64, HalStandard>);

/// Generates un-prerotated integer diagonals `D_r` (quantized at `s2c.coeffs_meta().log_delta()`
/// and embedded into degree `N = 2^log_n`) for every stage of a direct SlotsToCoeffs plan.
///
/// Shared by both [`BootstrappingPlan::generate_keys`] and [`BootstrappingContextPrepared::compile_unprepared`]
/// so the secret-key rows (`D_r * phi_{p_r}(s)`) and public body diagonals (`D_r`) are guaranteed
/// bit-identical across every backend and scalar type.
pub(crate) fn build_direct_s2c_diagonals<BE: CKKSEncodingImpl<f64, HalStandard>>(
    module: &Module<BE>,
    log_n: usize,
    s2c: &DFTPlan,
) -> Result<Vec<DirectS2CDiagonalStage>> {
    let n = 1usize << log_n;
    let order = 2 * n as i64;
    let log_delta = s2c.coeffs_meta().log_delta();
    let factors = ckks_dft_matrices_gen::<f64>(s2c, log_n);
    let mut out = Vec::with_capacity(factors.len());

    with_encoding_plans::<BE, f64, HalStandard, _>(module, |plans| {
        for cd in &factors {
            let raw_galois = cd.galois();
            let galois_elements: Vec<i64> = raw_galois.iter().map(|&g| galois_at(g, order)).collect();
            let num_rows = galois_elements.len();
            let bytes = MatZnx::<AlignedBuf, i64, HalStandard>::bytes_of(n, num_rows, 1, 1, 1);
            let mut mat = MatZnx::<AlignedBuf, i64, HalStandard>::from_data(alloc_aligned(bytes), n, num_rows, 1, 1, 1);
            let mut perm_cache: Option<(usize, EncodingPermutation)> = None;

            for (row, &g) in raw_galois.iter().enumerate() {
                let period = cd.diagonal_period(g).expect("indexed diagonal present");
                let perm = match &perm_cache {
                    Some((cached, p)) if *cached == period => p,
                    _ => {
                        let p = EncodingPermutation::new(period).map_err(crate::CKKSError::from)?;
                        perm_cache = Some((period, p));
                        &perm_cache.as_ref().unwrap().1
                    }
                };
                let mut buf = vec![0.0f64; 2 * period];
                if let Some(re) = cd.re.get(g) {
                    for j in 0..period {
                        buf[j] = re[j % re.len()];
                    }
                }
                if let Some(im) = cd.im.get(g) {
                    for j in 0..period {
                        buf[period + j] = im[j % im.len()];
                    }
                }
                let fft = CachedEncodingFft {
                    module,
                    plans,
                    m: period,
                };
                perm.slots_to_coeffs_assign(&fft, &mut buf).map_err(crate::CKKSError::from)?;
                let stride = n / (2 * period);
                let mut row_view = mat.at_mut(row, 0);
                let dst = row_view.at_mut(0, 0);
                for (j, &c) in buf.iter().enumerate() {
                    let q = c.ckks_quantize_i64(log_delta).ok_or_else(|| {
                        crate::CKKSError::Internal(anyhow::anyhow!(
                            "direct S2C diagonal coefficient not representable in i64 at scale 2^{log_delta}"
                        ))
                    })?;
                    dst[j * stride] = q;
                }
            }
            out.push((galois_elements, mat));
        }
        Ok(())
    })?;
    Ok(out)
}

/// The former name of [`BootstrappingContext`].
#[deprecated(note = "renamed BootstrappingContext; the prepared context is BootstrappingContextPrepared")]
pub type BootstrappingContextUnprepared<BE, F> = BootstrappingContext<BE, F>;

impl<BE: Backend, F> BootstrappingContext<BE, F> {
    /// Scratch required by [`Self::prepare`]: the largest selected preparation
    /// budget among the matrices, the direct S2C diagonals, and the first factor on the raise.
    pub fn prepare_tmp_bytes(&self, module: &Module<BE>) -> usize
    where
        Module<BE>:
            CKKSDFTOps<BE> + CKKSDFTMatrixPreparedFactory<BE> + CKKSRightOperandPreparedFactory<BE> + GLWEDirectLinear<BE>,
        CKKSPlaintextOwned<BE>: CKKSCtBounds,
    {
        let mut bytes = module
            .ckks_dft_matrix_prepare_tmp_bytes(&self.coeffs_to_slots)
            .max(module.ckks_dft_matrix_prepare_tmp_bytes(&self.slots_to_coeffs));
        let n = 1usize << self.log_n;
        for (galois, _) in &self.direct_s2c_diagonals {
            let upload = BE::scratch_aligned(BE::mat_znx_bytes_of(n, galois.len(), 1, 1, 1));
            bytes = bytes.max(upload + module.glwe_direct_linear_diagonals_prepare_tmp_bytes(n, galois.len()));
        }
        if let Some(bypass) = &self.coeffs_to_slots_bypass {
            bytes = bytes.max(module.ckks_dft_matrix_prepare_tmp_bytes(bypass));
        }
        if let Some(CIPre::Folded(folded)) = self.eval_mod_ci.as_ref().map(|ci| &ci.pre) {
            bytes = bytes.max(module.ckks_dft_matrix_prepare_tmp_bytes(folded));
        }
        if let Some(first) = &self.coeffs_to_slots_first_factor {
            for pass in first.prefix().into_iter().chain([first.switching()]) {
                if let Some(diagonal) = pass.first_diagonal_plaintext() {
                    bytes = bytes.max(module.ckks_right_operand_prepare_tmp_bytes(diagonal));
                }
            }
        }
        bytes
    }

    /// Prepares the matrices and the diagonals of a first factor on the raise into the resident form the pipeline
    /// evaluates. Each unprepared operand is released as soon as it has been prepared.
    ///
    /// # Errors
    ///
    /// As [`CKKSDFTMatrixPreparedFactory::ckks_dft_matrix_prepare`].
    pub fn prepare(self, module: &Module<BE>, scratch: &mut ScratchArena<'_, BE>) -> Result<BootstrappingContextPrepared<BE, F>>
    where
        Module<BE>:
            CKKSDFTOps<BE> + CKKSDFTMatrixPreparedFactory<BE> + CKKSRightOperandPreparedFactory<BE> + GLWEDirectLinear<BE>,
        CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + CKKSCtBounds + GLWEDiagonalProd<BE>,
    {
        let Self {
            plan,
            log_n,
            base2k,
            coeffs_to_slots,
            coeffs_to_slots_first_factor,
            coeffs_to_slots_bypass,
            slots_to_coeffs,
            direct_s2c_diagonals,
            eval_mod,
            eval_mod_ci,
        } = self;
        let coeffs_to_slots = {
            let unprepared = coeffs_to_slots;
            module.ckks_dft_matrix_prepare_alloc(&unprepared, scratch)?
        };
        let slots_to_coeffs = if slots_to_coeffs.factor_operands().is_empty() {
            DFTMatrix::from_factors(DFTMatrixFactors::new(slots_to_coeffs.inner.plan, Vec::new()))
        } else {
            let unprepared = slots_to_coeffs;
            module.ckks_dft_matrix_prepare_alloc(&unprepared, scratch)?
        };
        let n = 1usize << log_n;
        let mut prepared_direct_s2c = Vec::with_capacity(direct_s2c_diagonals.len());
        for (galois, host_mat) in direct_s2c_diagonals {
            let num_rows = galois.len();
            let mut prep = module.glwe_direct_linear_diagonals_prepared_alloc(n.into(), base2k, galois);
            scratch.scope(|scratch| {
                let mat_bytes = BE::mat_znx_bytes_of(n, num_rows, 1, 1, 1);
                let (mut region, mut rest) = scratch.take_region(mat_bytes);
                BE::copy_host_to_view(&mut region, host_mat.data().as_ref());
                let mat_ref = MatZnx::<BE::BufRef<'_>, BE::ZnxWord, HalStandard>::from_data(
                    BE::view_ref_mut(&region),
                    n,
                    num_rows,
                    1,
                    1,
                    1,
                );
                module.glwe_direct_linear_diagonals_prepare(&mut prep, &mat_ref, &mut rest);
            });
            prepared_direct_s2c.push(prep);
        }
        let coeffs_to_slots_bypass = coeffs_to_slots_bypass
            .map(|unprepared| module.ckks_dft_matrix_prepare_alloc(&unprepared, scratch))
            .transpose()?;
        let eval_mod_ci = eval_mod_ci.map(|ci| ci.prepare(module, scratch)).transpose()?;
        let coeffs_to_slots_first_factor = coeffs_to_slots_first_factor
            .map(|mut factor| {
                if plan.log_group_size() > 0 {
                    // Group by restriction to the secret, with the least rotation first.
                    // The module can be wider than the ciphertext degree.
                    let slots = 1usize << (log_n - 1);
                    factor.switching.giant_steps.sort_unstable_by_key(|step| {
                        let r = poulpy_core::layouts::galois_rotation(step.galois, slots) as usize;
                        (r % (slots >> plan.log_group_size()), r)
                    });
                }
                Ok::<_, anyhow::Error>(ModRaiseFirstFactor {
                    prefix: factor
                        .prefix
                        .map(|pass| first_factor_prepare(module, pass, scratch))
                        .transpose()?,
                    switching: first_factor_prepare(module, factor.switching, scratch)?,
                    log_group_size: factor.log_group_size,
                })
            })
            .transpose()?;
        let grouped_plan = plan
            .grouped_public_fft_raise()
            .then(|| {
                GroupedPublicFftPlan::new(
                    n,
                    plan.coeffs_to_slots().schedule().steps[0].depth,
                    plan.log_secret_gap(),
                    plan.coeffs_to_slots().scaling().unwrap_or(1.0),
                )
            })
            .transpose()?;
        let mod_raise = ModRaisePrepared {
            plan: plan.mod_raise(),
            first_factor: coeffs_to_slots_first_factor,
            grouped_plan,
        };
        let mut context = BootstrappingContextPrepared {
            plan,
            log_n,
            coeffs_to_slots,
            mod_raise,
            coeffs_to_slots_bypass,
            slots_to_coeffs,
            direct_s2c_diagonals: prepared_direct_s2c,
            eval_mod,
            eval_mod_ci,
            rotation_key_offsets: Vec::new(),
        };
        context.rotation_key_offsets = context.stage_widths().rotation_key_offsets(log_n);
        Ok(context)
    }
}

impl<BE: Backend, F> BootstrappingContextPrepared<BE, F>
where
    F: CKKSEncodingScalar,
{
    /// Compiles `plan` directly into backend-resident matrices and EvalMod.
    ///
    /// Each stage carries its own coefficient metadata (`DFTPlan::meta` /
    /// `EvalModPlan::meta`), including the CoeffsToSlots scaling resolved by
    /// [`BootstrappingPlan::new`].
    ///
    /// With EvalMod on the conjugate-invariant ring, the bootstrap runs at degree `N`, half
    /// the degree of `module`: EvalMod is encoded on the conjugate-invariant ring and `u` and
    /// `v` at degree `2N`. The DFT matrices are generated as at degree `N`.
    ///
    /// `scratch` serves both generation and preparation, so it must cover
    /// [`Self::compile_unprepared_tmp_bytes`] and
    /// [`BootstrappingContext::prepare_tmp_bytes`]. The latter is only
    /// known once the matrices exist: use [`Self::compile_unprepared`] followed by
    /// [`BootstrappingContext::prepare`] to size preparation exactly.
    ///
    /// # Errors
    ///
    /// [`InvalidPlan`](crate::CKKSCompositionError::InvalidPlan) for transforms whose slots, times the gap of the
    /// plaintexts, do not fit the module, a replicated layout of a degree above the module's, as
    /// [`CKKSDFTMatrixOps::ckks_dft_matrix_new`], and EvalMod's compilation.
    pub fn compile(
        module: &Module<BE>,
        base2k: Base2K,
        plan: &BootstrappingPlan,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<Self>
    where
        BE: CKKSEncodingImpl<f64, HalStandard>,
        Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
            + CKKSDFTOps<BE>
            + CKKSDFTMatrixOps<BE, F>
            + CKKSEncodingOps<BE, F>
            + CKKSRightOperandPreparedFactory<BE>
            + GLWEDirectLinear<BE>,
        Module<BE>: CKKSEncodingOps<BE, F, ConjugateInvariant>,
        CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + CKKSCtBounds + GLWEDiagonalProd<BE>,
    {
        Self::compile_unprepared(module, base2k, plan, scratch)?.prepare(module, scratch)
    }

    /// Scratch of [`Self::compile_unprepared`] for `plan`. On the standard ring, the largest of
    /// the queries of the stages, which run one after the other on the same scratch,
    /// [`CKKSDFTMatrixOps::ckks_dft_matrix_new_tmp_bytes`] of each matrix and the slot encoding
    /// EvalMod stages its coefficients through. On the conjugate-invariant ring, of bootstrap
    /// degree `N`, half the module degree, the largest of that query, with the DFT formats
    /// resolved at degree `N`, the encoding of `u` and `v`, of degree `2N`, and the encoding of
    /// the coefficients of a conjugate-invariant plaintext of degree `N`, which also run one
    /// after the other.
    ///
    /// # Errors
    ///
    /// As [`Self::compile`], and the plan-versus-ring error of [`CKKSDFTMatrixOps::ckks_dft_matrix_new`].
    pub fn compile_unprepared_tmp_bytes(module: &Module<BE>, plan: &BootstrappingPlan) -> Result<usize>
    where
        Module<BE>: CKKSDFTMatrixOps<BE, F> + CKKSEncodingOps<BE, F>,
        Module<BE>: CKKSEncodingOps<BE, F, ConjugateInvariant>,
    {
        if plan.eval_mod_ring() == EvalModRing::Standard {
            return Self::stages_tmp_bytes(module, plan);
        }
        let n = module.n() / 2;
        let plan = plan.with_dft_formats_resolved_at(module.log_n() - 1);
        let host = <Module<BE> as CKKSEncodingHostOps<BE, F>>::ckks_encoding_host_tmp_bytes(module, n);
        let host_ci = <Module<BE> as CKKSEncodingHostOps<BE, F, ConjugateInvariant>>::ckks_encoding_host_tmp_bytes(module, n / 2);
        Ok(Self::stages_tmp_bytes(module, &plan)?.max(host).max(host_ci))
    }

    /// [`Self::compile_unprepared_tmp_bytes`] of the stages on `module`.
    fn stages_tmp_bytes(module: &Module<BE>, plan: &BootstrappingPlan) -> Result<usize>
    where
        Module<BE>: CKKSDFTMatrixOps<BE, F> + CKKSEncodingOps<BE, F>,
    {
        let mut bytes = module
            .ckks_dft_matrix_new_tmp_bytes::<Encode, Split>(&plan.c2s_for_compilation())?
            .max(module.ckks_dft_matrix_new_tmp_bytes::<Decode, Split>(&plan.slots_to_coeffs)?);
        if let Some(bypass) = plan.coeffs_to_slots_bypass() {
            bytes = bytes.max(module.ckks_dft_matrix_new_tmp_bytes::<Encode, Split>(bypass)?);
        }
        if plan.eval_mod_ring() == EvalModRing::Standard {
            bytes = bytes.max(<Module<BE> as CKKSEncodingHostOps<BE, F>>::ckks_encoding_host_tmp_bytes(
                module,
                module.n() / 2,
            ));
        }
        Ok(bytes)
    }

    /// First stage of [`Self::compile`]: generates the DFT matrices and encodes
    /// EvalMod, and the conversions on the conjugate-invariant ring, without preparing the
    /// matrices.
    ///
    /// # Errors
    ///
    /// As [`Self::compile`].
    pub fn compile_unprepared(
        module: &Module<BE>,
        base2k: Base2K,
        plan: &BootstrappingPlan,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingContext<BE, F>>
    where
        BE: CKKSEncodingImpl<f64, HalStandard>,
        Module<BE>: CKKSDFTMatrixOps<BE, F> + CKKSEncodingOps<BE, F>,
        Module<BE>: CKKSEncodingOps<BE, F, ConjugateInvariant>,
    {
        let EvalModRing::ConjugateInvariant { pre, post } = plan.eval_mod_ring() else {
            return Self::compile_stages(module, base2k, plan, scratch);
        };
        // `compile_stages` resolves the DFT formats at the degree of `module`, `2N`, where
        // every slot of degree `N` would be a sparse plan's: resolve them at the bootstrap's
        // degree first.
        let log_n = module.log_n() - 1;
        let plan = plan.with_dft_formats_resolved_at(log_n);
        let mut context = Self::compile_stages(module, base2k, &plan, scratch)?;
        context.eval_mod_ci = Some(EvalModCI::compile(
            module,
            base2k,
            plan.eval_mod,
            [pre, post],
            plan.input_log_amplify(),
            context.coeffs_to_slots.plan(),
            scratch,
        )?);
        Ok(context)
    }

    /// The stages on `module`: the DFT matrices, and EvalMod on the standard ring.
    fn compile_stages(
        module: &Module<BE>,
        base2k: Base2K,
        plan: &BootstrappingPlan,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingContext<BE, F>>
    where
        BE: CKKSEncodingImpl<f64, HalStandard>,
        Module<BE>: CKKSDFTMatrixOps<BE, F> + CKKSEncodingOps<BE, F>,
    {
        let log_n = plan.check_log_gap_fits(module.log_n())?;
        let mut coeffs_to_slots = module.ckks_dft_matrix_new::<Encode, Split>(base2k, &plan.c2s_for_compilation(), scratch)?;
        // A first factor left to the modulus raise is evaluated from its plaintexts (or skipped
        // completely when the grouped public-FFT raise evaluates it), and a last one `u` folds into
        // by the conversions of the conjugate-invariant ring: neither by the matrix.
        let folds_u = matches!(
            plan.eval_mod_ring(),
            EvalModRing::ConjugateInvariant {
                pre: CIConversion::Folded,
                ..
            }
        );
        let (coeffs_to_slots_first_factor, coeffs_to_slots) = if plan.grouped_public_fft_raise() {
            coeffs_to_slots.inner.plan.skip_first_factor = false;
            if folds_u {
                coeffs_to_slots.inner.factors.pop();
            }
            let DFTMatrixFactors { plan, factors, .. } = coeffs_to_slots.inner;
            (None, DFTMatrix::from_factors(DFTMatrixFactors::new(plan, factors)))
        } else {
            coeffs_to_slots.split_off(&plan.coeffs_to_slots, folds_u, plan.log_group_size())
        };
        let (slots_to_coeffs, direct_s2c_diagonals) = if plan.s2c_direct() {
            let diags = build_direct_s2c_diagonals(module, log_n, &plan.slots_to_coeffs)?;
            let empty = DFTMatrix::from_factors(DFTMatrixFactors::new(plan.slots_to_coeffs.clone(), Vec::new()));
            (empty, diags)
        } else {
            (
                module.ckks_dft_matrix_new::<Decode, Split>(base2k, &plan.slots_to_coeffs, scratch)?,
                Vec::new(),
            )
        };
        let eval_mod = match plan.eval_mod_ring() {
            EvalModRing::Standard => Some(ckks_eval_mod_compile::<BE, F, poulpy_hal::layouts::Standard>(
                base2k,
                plan.eval_mod,
                module,
                scratch,
            )?),
            EvalModRing::ConjugateInvariant { .. } => None,
        };
        let coeffs_to_slots_bypass = match plan.coeffs_to_slots_bypass() {
            Some(bypass) => Some(module.ckks_dft_matrix_new::<Encode, Split>(base2k, bypass, scratch)?),
            None => None,
        };

        Ok(BootstrappingContext {
            plan: plan.clone(),
            log_n,
            base2k,
            coeffs_to_slots,
            coeffs_to_slots_first_factor,
            coeffs_to_slots_bypass,
            slots_to_coeffs,
            direct_s2c_diagonals,
            eval_mod,
            eval_mod_ci: None,
        })
    }
}
