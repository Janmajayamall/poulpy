//! Default parameter sets for ModUp/EvalMod bootstrapping.
//!
//! Presets bundle the circuit plan with its ciphertext widths, secret weights,
//! and physical evaluation-key layouts. This keeps modulus accounting and key
//! bounds attached to the recipe that requires them.
//!
//! ## Naming
//!
//! A preset is named by what it offers, one token per axis, in the order an
//! application chooses them: `n{log_n}_d{log_delta}_k{output_k}_p{log2_precision}_{circuit}`.
//!
//! - `n`: ring-degree exponent, which with the secret weights fixes the modulus bounds
//!   (see [Security](#security));
//! - `d`: input scale exponent the caller must arrive at;
//! - `k`: output width in bits, at the input scale. The usable budget is
//!   `output_k - input_k`.
//!   S2C-first also reserves the pre-ModUp transform consumption in `input_k`;
//! - `p`: guaranteed output precision in bits (see [`BootstrappingPreset::log2_precision`]);
//! - `circuit`: `c2s` (C2S-first) or `s2c` (S2C-first), followed by a suffix per further
//!   technique: `ffr` for the first CoeffsToSlots factor on the raise, `ci` for EvalMod
//!   on the conjugate-invariant ring, `factored` for the factored maps of a replicated layout,
//!   and `subring` for a lower-degree ephemeral secret.
//!
//! `n16_d35_k636_p20_c2s` is thus the C2S-first preset at `N = 2^16` for inputs at
//! scale `2^35`, producing 636-bit ciphertexts at scale `2^35` with at least 20 bits of precision.
//!
//! ## Replicated layouts
//!
//! [`n14_d20_k109_p22_s2c`], [`n15_d20_k389_p21_s2c`] and [`n16_d20_k763_p22_s2c_ffr_factored_subring`] bootstrap the caller's
//! [replicated layout](crate::SlotLayout::Replicated) with the circuit of
//! [ePrint 2026/2513](https://eprint.iacr.org/2026/2513) ([`BootstrappingPlan::with_slot_layout`]), whose input and output
//! widths do not depend on the layout, and whose raised modulus and keys follow the unit's EvalMod scale, the tensor key
//! covering the result of EvalMod's widest product, computed its shaping depth under the scale. They refuse a unit whose
//! suppression is less than 8 bits above their precision, and re-derive their radix, key digits and output width. Factored maps also take a secret gap.
//!
//! ## Security
//!
//! Every preset uses a ternary dense secret of Hamming weight 1024 and an
//! ephemeral ternary sparse secret of weight 32 for the raise, and validates at
//! 128 bits of security against [`RlweParams`], the rlwe-params table vendored in
//! poulpy-core (see [`poulpy_core::security`]). The bound of each secret, the
//! largest modulus any object under it may use, is the one at the degree of the
//! ring the secret lives in, which [`BootstrappingPreset::max_dense_modulus`] and
//! [`BootstrappingPreset::max_sparse_modulus`] return.
//!
//! The bounds shape the keys: each key takes the digit of fewest rows whose
//! modulus, auxiliary guard included, fits the bound of its secret (see
//! [`BootstrappingKeyPolicy`]). [`BootstrappingPreset`] implements
//! [`ValidateSecurity`] over the raised ciphertext and every key, given the dense
//! secret, and building a preset validates it under its own secrets, refusing with
//! [`CKKSCompositionError::SecurityLevelNotMet`]. The values are estimates against
//! the attacks of the estimators rlwe-params runs, not proofs.
//!
//! Key generation leaves security validation to the caller. A caller drawing another dense secret validates the preset under it,
//! `preset.validate_security_128(&sk)`: a ternary
//! secret of weight 192 at `N = 2^16` is bounded below the keys of the logN16
//! presets and does not validate.
//!
//! The keys of a fold ([`CKKSFoldKeysLayout`](crate::layouts::CKKSFoldKeysLayout)), whose
//! outbound ring-switch and automorphism keys sit under the inputs' secret at their degree,
//! belong to no preset: they validate through its own implementation of [`ValidateSecurity`].

use anyhow::{Context, Result, ensure};
use poulpy_core::{
    Distribution,
    layouts::{
        Base2K, Degree, GGLWEInfos, GLWEAutomorphismKeyLayout, GLWELayout, LinearTransformationLayout, Rank, TorusPrecision,
    },
    security::{Modulus, RlweParams, SecretDescription, SecurityTable, ValidateSecurity},
};
use poulpy_hal::layouts::{ConjugateInvariant, MaxBase2k, Module, Standard};

use crate::numerics::CKKSFloat;
use crate::{
    CKKSCompositionError, CKKSLayout, CoeffsMeta, GLWEPlaintextMeta, ReplicatedLayout, Scale, SlotLayout, SlotsKind,
    layouts::{
        BootstrappingKeysLayout, BootstrappingPipeline, BootstrappingPlan, BootstrappingTechniques, CIConversion,
        DFTOutputFormat, DFTPlan, DFTType, EvalModPlan, EvalModRing, EvalModType, EvalRoundPlus, SparseSecretEncapsulation,
        replicated::split_depth,
    },
    polynomial::SplitStrategy,
    presets::key_policy::BootstrappingKeyPolicy,
    shaping::ShapingProfile,
};

/// Three factors of five layers for the logN16 presets, with the giant steps that
/// need the fewest key switches.
const C2S_SCHEDULE: [(usize, usize); 3] = [(5, 4096), (5, 256), (5, 8)];
/// Three factors of four, five and six layers for the logN16 presets.
const S2C_SCHEDULE: [(usize, usize); 3] = [(4, 4), (5, 128), (6, 4096)];

#[derive(Clone, Copy, Debug)]
pub(crate) struct EvalModSpec {
    eval_mod_type: EvalModType,
    degree: usize,
    interval: usize,
    log_interval_reduction: usize,
    inverse_degree: Option<usize>,
    scaling: Option<f64>,
    split_strategy: SplitStrategy,
    coeffs_log_delta: usize,
    coeffs_log_budget: usize,
    log_delta: usize,
    /// [`EvalModPlan::packed`].
    packed: bool,
}

/// Where the modulus bounds that shape the keys of a preset come from.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ModulusBounds {
    /// The bounds of [`RlweParams`] at 128 bits for the preset's secrets, at which building the preset validates it
    /// (see [Security](self#security)).
    RlweParams128,
    /// Placeholder bounds of an insecure test preset, in bits, at every degree: not security limits.
    #[cfg(feature = "test-utils")]
    Placeholder { dense: usize, sparse: usize },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PresetSpec {
    pub(crate) name: &'static str,
    pub(crate) log_n: usize,
    pub(crate) base2k: usize,
    pub(crate) rank: usize,
    pub(crate) log_delta: usize,
    pub(crate) output_k: usize,
    pub(crate) log2_precision: usize,
    /// Re-derived with other widths or precision than were measured: no name, no advertised precision.
    pub(crate) derived: bool,
    pub(crate) dense_hamming_weight: usize,
    pub(crate) sparse_hamming_weight: usize,
    pub(crate) bounds: ModulusBounds,
    /// Widest digit, in limbs, of the high-modulus keys, each of which takes the
    /// digit of fewest rows its use admits up to it; `None` leaves them uncapped.
    pub(crate) max_dsize: Option<usize>,
    pub(crate) dense_to_sparse_dsize: usize,
    pub(crate) pipeline: BootstrappingPipeline,
    pub(crate) log_msg_ratio: usize,
    pub(crate) c2s_schedule: &'static [(usize, usize)],
    /// The first CoeffsToSlots factor is applied by the raise, for no modulus.
    pub(crate) c2s_first_factor_on_raise: bool,
    pub(crate) split_first_factor: bool,
    /// Evaluates the first CoeffsToSlots factor on the raise via the grouped public-FFT projection.
    pub(crate) grouped_public_fft_raise: bool,
    /// Uses centered BSGS baby-step groups on CoeffsToSlots factors.
    pub(crate) c2s_centered_groups: bool,
    /// Replaces BSGS rotation keys for SlotsToCoeffs with direct weighted-key linear stages.
    pub(crate) s2c_direct: bool,
    /// Pre-SlotsToCoeffs power-of-two input amplification exponent compensated in the CI return plaintext.
    pub(crate) input_log_amplify: usize,
    /// The transforms switch with the keys of power-of-two rotations only.
    pub(crate) power_of_two_keys: bool,
    pub(crate) eval_mod_ring: EvalModRing,
    pub(crate) c2s_guard_bits: usize,
    pub(crate) c2s_log_delta: usize,
    pub(crate) c2s_log_budget: usize,
    /// Scale of the high-precision CoeffsToSlots of EvalRound+, with the schedule
    /// of `c2s_schedule`, or `None` without EvalRound+.
    pub(crate) c2s_bypass_log_delta: Option<usize>,
    pub(crate) s2c_schedule: &'static [(usize, usize)],
    pub(crate) s2c_log_delta: usize,
    pub(crate) s2c_log_budget: usize,
    /// Bits a circuit between SlotsToCoeffs and the raise spends, on top of the input width.
    pub(crate) input_headroom: usize,
    /// `log2` of the gap of the plaintexts, see [`BootstrappingPlan::with_log_gap`].
    pub(crate) log_gap: usize,
    /// Log gap for full-slot grouping or a replicated trace projection.
    pub(crate) log_secret_gap: usize,
    pub(crate) eval_mod: EvalModSpec,
    /// The layout of the messages, see [`BootstrappingPlan::with_slot_layout`].
    pub(crate) slot_layout: SlotLayout,
    /// On a replicated layout, the factors of each transform, of near-equal depths over its values, in place of the
    /// schedules.
    pub(crate) transform_factors: usize,
    /// [`DFTPlan::with_placement_factors`] of both transforms.
    pub(crate) placement_factors: usize,
    /// [`DFTPlan::with_last_factor_log_delta`] of CoeffsToSlots.
    pub(crate) c2s_last_log_delta: Option<usize>,
    /// [`BootstrappingPlan::with_working_bits`].
    pub(crate) working_bits: usize,
    /// [`BootstrappingPlan::with_s2c_guard_bits`].
    pub(crate) s2c_guard_bits: usize,
}

impl PresetSpec {
    /// The dense secret, in the ring of degree `n`.
    fn dense_secret(&self, n: usize) -> SecretDescription {
        SecretDescription::new(n, Distribution::TernaryFixed(self.dense_hamming_weight))
    }

    /// The sparse secret, in the subring of the gap of the ring of degree `n`.
    fn sparse_secret(&self, n: usize) -> SecretDescription {
        SecretDescription::new(
            n >> (self.log_gap + self.log_secret_gap),
            Distribution::TernaryFixed(self.sparse_hamming_weight),
        )
    }

    /// Bounds, in bits, of the dense and sparse secrets in the ring of degree `n`.
    fn log_modulus_bounds(&self, n: usize) -> poulpy_core::Result<(usize, usize)> {
        match self.bounds {
            ModulusBounds::RlweParams128 => Ok((
                RlweParams.max_log_q(128, self.dense_secret(n))?,
                RlweParams.max_log_q(128, self.sparse_secret(n))?,
            )),
            #[cfg(feature = "test-utils")]
            ModulusBounds::Placeholder { dense, sparse } => Ok((dense, sparse)),
        }
    }

    fn key_policy(&self, dense_log_modulus: usize, sparse_log_modulus: usize) -> BootstrappingKeyPolicy {
        BootstrappingKeyPolicy {
            log_n: self.log_n,
            base2k: self.base2k,
            rank: self.rank,
            dense_log_modulus,
            sparse_log_modulus,
            max_dsize: self.max_dsize,
            dense_to_sparse_dsize: self.dense_to_sparse_dsize,
        }
    }
}

/// The scales a preset spends its modulus on, each in bits. Every width and key of the preset follows from them, so a
/// circuit that needs less precision than a preset offers can spend less at each stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresetScales {
    /// Scale of the ciphertexts.
    pub log_delta: usize,
    /// Bits between the message and the modulus at the raise, which EvalMod's approximation rests on.
    pub log_msg_ratio: usize,
    /// Extra bits CoeffsToSlots carries for EvalMod.
    pub c2s_guard_bits: usize,
    /// Scale of a CoeffsToSlots factor.
    pub c2s_log_delta: usize,
    /// Scale of a SlotsToCoeffs factor.
    pub s2c_log_delta: usize,
    /// Scale of a level of EvalMod.
    pub eval_mod_log_delta: usize,
    /// Scale of EvalMod's polynomial coefficients.
    pub eval_mod_coeffs_log_delta: usize,
}

/// A complete CKKS bootstrapping parameter set.
///
/// The input and output layouts share the same scale. The net budget is the
/// output log-budget minus the input log-budget.
/// The output cannot be drained further: for an S2C-first preset the input
/// width includes the SlotsToCoeffs evaluated before ModUp, so a larger tail of
/// the output is reserved than for a C2S-first preset.
/// The bootstrap allocation is wider than the logical output because it
/// also carries the post-ModUp circuit.
#[derive(Clone, Debug)]
pub struct BootstrappingPreset {
    pub(crate) spec: PresetSpec,
    n: usize,
    plan: BootstrappingPlan,
    pub(crate) keys_layout: BootstrappingKeysLayout,
    input_k: usize,
    output_k: usize,
    bootstrap_k: usize,
    dense_log_modulus: usize,
    sparse_log_modulus: usize,
}

impl BootstrappingPreset {
    /// Stable descriptive name of the preset, `None` once re-derived with other widths or precision: a name states the
    /// output width and the precision measured.
    pub fn name(&self) -> Option<&'static str> {
        (!self.spec.derived).then_some(self.spec.name)
    }

    /// Ring-degree exponent (`N = 2^log_n`).
    pub fn log_n(&self) -> usize {
        self.spec.log_n
    }

    /// Ring degree.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Limb radix exponent.
    pub fn base2k(&self) -> usize {
        self.spec.base2k
    }

    /// Input ciphertext scale exponent.
    pub fn log_delta(&self) -> usize {
        self.spec.log_delta
    }

    /// EvalMod message-ratio exponent.
    pub fn log_msg_ratio(&self) -> usize {
        self.spec.log_msg_ratio
    }

    /// Modulus immediately around ModUp, after any pre-ModUp stage, its guard and working bits included.
    pub fn log_modulus(&self) -> usize {
        self.spec.log_delta + self.spec.s2c_guard_bits + self.spec.working_bits + self.spec.log_msg_ratio
    }

    /// Advertised output precision in bits: the minimum slot-wise precision measured on the reference vector at the
    /// nominal shape with `f64` DFT matrices, rounded down, pinned by `bootstrapping_presets_meet_precision` and
    /// `test_ckks_bootstrap_replicated_presets_with_client` of `test_suite::presets`. `None` once re-derived
    /// with other widths or precision, which the caller measures.
    pub fn log2_precision(&self) -> Option<usize> {
        (!self.spec.derived).then_some(self.spec.log2_precision)
    }

    /// Hamming weight of the dense application secret.
    pub fn dense_secret_hamming_weight(&self) -> usize {
        self.spec.dense_hamming_weight
    }

    /// Hamming weight of the ephemeral sparse ModUp secret.
    pub fn sparse_secret_hamming_weight(&self) -> usize {
        self.spec.sparse_hamming_weight
    }

    /// The dense secret the preset is shaped and validated for, in its ring (see [Security](self#security)).
    pub fn dense_secret(&self) -> SecretDescription {
        self.spec.dense_secret(self.n)
    }

    /// The ephemeral sparse secret the preset is shaped and validated for, on the subring of its gap.
    pub fn sparse_secret(&self) -> SecretDescription {
        self.spec.sparse_secret(self.n)
    }

    /// Modulus bound, in bits, the keys under the dense secret are shaped under: the bound of
    /// [`Self::dense_secret`] (see [Security](self#security)).
    pub fn max_dense_modulus(&self) -> usize {
        self.dense_log_modulus
    }

    /// Modulus bound, in bits, the keys under the ephemeral sparse secret are shaped under: the bound of
    /// [`Self::sparse_secret`] (see [Security](self#security)).
    pub fn max_sparse_modulus(&self) -> usize {
        self.sparse_log_modulus
    }

    /// Limbs per gadget digit, `ceil(k_digit / base2k)`, of the rotation key
    /// used on the widest ciphertext. Each high-modulus key takes the digit of
    /// fewest rows its use admits, up to the cap of [`Self::with_dsizes`], so
    /// the keys used on narrower ciphertexts can have wider digits (see
    /// [`Self::keys_layout`]).
    pub fn key_dsize(&self) -> usize {
        self.widest_rotation_key().dsize().as_usize()
    }

    /// Gadget digit width, in bits, of the rotation key used on the widest ciphertext.
    pub fn key_k_digit(&self) -> usize {
        self.widest_rotation_key().k_digit.as_usize()
    }

    /// The rotation key that covers the widest input.
    pub(crate) fn widest_rotation_key(&self) -> &GLWEAutomorphismKeyLayout {
        self.keys_layout
            .rotation_keys
            .values()
            .max_by_key(|key| key.gglwe_layout().max_input_k())
            .expect("a bootstrapping preset has rotation keys")
    }

    /// How this preset shapes its keys: a caller adjusts it and derives other layouts for the plan with
    /// [`BootstrappingKeyPolicy::keys_layout`].
    pub fn key_policy(&self) -> BootstrappingKeyPolicy {
        self.spec.key_policy(self.dense_log_modulus, self.sparse_log_modulus)
    }

    /// Gadget digit size (in limbs) of the dense-to-sparse key.
    pub fn dense_to_sparse_dsize(&self) -> usize {
        self.spec.dense_to_sparse_dsize
    }

    /// Re-derives the preset at limb radix `base2k`.
    ///
    /// The plan and every bit width are unchanged; the ciphertext and key
    /// layouts are rebuilt and re-validated against the modulus bounds, so a
    /// radix whose key shapes overflow them is rejected.
    pub fn with_base2k(&self, base2k: usize) -> Result<Self> {
        let raised_small = self.spec.log_delta + self.spec.log_msg_ratio + self.spec.c2s_guard_bits + self.spec.input_headroom;
        build(
            "with_base2k",
            PresetSpec {
                base2k,
                grouped_public_fft_raise: self.spec.grouped_public_fft_raise && raised_small <= base2k,
                ..self.spec
            },
        )
    }

    /// Rebuild with settings available only on full slots.
    fn rederive(&self, op: &'static str, mut spec: PresetSpec) -> Result<Self> {
        ensure!(
            self.spec.slot_layout == SlotLayout::Full,
            "a replicated preset re-derives only its radix, key digits, output width and factored trace projection"
        );
        // A new schedule or scale invalidates the precision measurement of the split. The EvalMod type and interval set
        // the CoeffsToSlots scaling.
        spec.split_first_factor &= spec.c2s_schedule == self.spec.c2s_schedule
            && spec.c2s_log_delta == self.spec.c2s_log_delta
            && spec.eval_mod.eval_mod_type == self.spec.eval_mod.eval_mod_type
            && spec.eval_mod.interval == self.spec.eval_mod.interval;
        // Drop specialized fast-path options cleanly whenever a re-derived parameter makes them inapplicable.
        if spec.c2s_schedule != self.spec.c2s_schedule || spec.power_of_two_keys {
            spec.c2s_centered_groups = false;
        }
        if spec.s2c_schedule != self.spec.s2c_schedule || spec.power_of_two_keys || spec.s2c_log_delta + spec.s2c_log_budget > 63
        {
            spec.s2c_direct = false;
        }
        let raised_small = spec.log_delta + spec.log_msg_ratio + spec.c2s_guard_bits + spec.input_headroom;
        if !spec.c2s_first_factor_on_raise
            || spec.split_first_factor
            || spec.log_gap > 0
            || spec.log_secret_gap == 0
            || spec
                .c2s_schedule
                .first()
                .is_none_or(|&(depth, _)| spec.log_secret_gap > depth)
            || raised_small > spec.base2k
        {
            spec.grouped_public_fft_raise = false;
        }
        if spec.eval_mod_ring == EvalModRing::Standard
            || spec.c2s_bypass_log_delta.is_some()
            || spec.input_log_amplify >= spec.log_msg_ratio
        {
            spec.input_log_amplify = 0;
        }
        if let EvalModRing::ConjugateInvariant {
            pre: CIConversion::FusedButterfly { log_delta },
            post,
        } = spec.eval_mod_ring
            && spec.c2s_schedule.last().is_none_or(|&(depth, _)| depth < 2)
        {
            spec.eval_mod_ring = EvalModRing::ConjugateInvariant {
                pre: CIConversion::Product { log_delta },
                post,
            };
        }
        if spec.c2s_bypass_log_delta.is_some() && matches!(spec.eval_mod.eval_mod_type, EvalModType::CompactCosScaled(_)) {
            spec.eval_mod.eval_mod_type = EvalModType::CompactCos;
        }
        build(op, spec)
    }

    /// Re-derives the preset with the first CoeffsToSlots factor applied by the
    /// modulus raise ([`DFTPlan::with_first_factor_on_raise`]) and the factor
    /// schedule `c2s_schedule` (`(layers, giant step)` pairs, in evaluation
    /// order; the first giant step is not used). That factor consumes no
    /// modulus, so the raised width drops by one CoeffsToSlots scale, and the
    /// sparse-to-dense switch is replaced by one key per distinct rotation of the
    /// raise secret. A full transform takes `2^layers` such keys by default, fewer
    /// with [`Self::with_log_subring_gap`].
    pub fn with_first_factor_on_raise(&self, c2s_schedule: &'static [(usize, usize)]) -> Result<Self> {
        self.rederive(
            "with_first_factor_on_raise",
            PresetSpec {
                c2s_schedule,
                c2s_first_factor_on_raise: true,
                ..self.spec
            },
        )
    }

    /// Re-derives the preset with EvalRound+: CoeffsToSlots at scale
    /// `2^c2s_log_delta` feeds EvalMod, and a high-precision CoeffsToSlots of the
    /// same schedule at `2^bypass_log_delta`, which shares its rotation keys,
    /// gives the output its precision.
    pub fn with_eval_round_plus(&self, c2s_log_delta: usize, bypass_log_delta: usize) -> Result<Self> {
        self.rederive(
            "with_eval_round_plus",
            PresetSpec {
                c2s_log_delta,
                c2s_bypass_log_delta: Some(bypass_log_delta),
                ..self.spec
            },
        )
    }

    /// Re-derives the preset with the transforms evaluated with the keys of
    /// power-of-two rotations only ([`DFTPlan::with_power_of_two_keys`]): the
    /// same key switches, half the CoeffsToSlots and SlotsToCoeffs keys, each
    /// switching several ciphertexts at once, and a product through more switches.
    pub fn with_power_of_two_keys(&self) -> Result<Self> {
        self.rederive(
            "with_power_of_two_keys",
            PresetSpec {
                power_of_two_keys: true,
                ..self.spec
            },
        )
    }

    /// Re-derives the preset with EvalMod on `eval_mod_ring`: the conversions to
    /// the conjugate-invariant ring widen the raised width by their scales.
    pub fn with_eval_mod_ring(&self, eval_mod_ring: EvalModRing) -> Result<Self> {
        self.rederive(
            "with_eval_mod_ring",
            PresetSpec {
                eval_mod_ring,
                ..self.spec
            },
        )
    }

    /// The scales of the preset.
    pub fn scales(&self) -> PresetScales {
        PresetScales {
            log_delta: self.spec.log_delta,
            log_msg_ratio: self.spec.log_msg_ratio,
            c2s_guard_bits: self.spec.c2s_guard_bits,
            c2s_log_delta: self.spec.c2s_log_delta,
            s2c_log_delta: self.spec.s2c_log_delta,
            eval_mod_log_delta: self.spec.eval_mod.log_delta,
            eval_mod_coeffs_log_delta: self.spec.eval_mod.coeffs_log_delta,
        }
    }

    /// Re-derives the preset with the scales `scales`, without a name or an advertised precision: a caller that lowers
    /// a scale measures what it gets.
    ///
    /// Fails when `scales` changes the message ratio or the coefficient scale of an [`EvalModType::CompactCos`], whose
    /// fit holds at its own only. [`Self::with_eval_mod_polynomial`] first gives a preset that takes others.
    pub fn with_scales(&self, scales: PresetScales) -> Result<Self> {
        // Changing `eval_mod_log_delta` on a fixed-schedule `CompactCosScaled` switches to the uniform-scale
        // `CompactCos` so the caller's chosen level scale takes effect (while preserving `CompactCos` parameter checks).
        let eval_mod_type = match self.spec.eval_mod.eval_mod_type {
            EvalModType::CompactCosScaled(_) if scales.eval_mod_log_delta != self.spec.eval_mod.log_delta => {
                EvalModType::CompactCos
            }
            other => other,
        };
        self.rederive(
            "with_scales",
            PresetSpec {
                derived: true,
                log_delta: scales.log_delta,
                log_msg_ratio: scales.log_msg_ratio,
                c2s_guard_bits: scales.c2s_guard_bits,
                c2s_log_delta: scales.c2s_log_delta,
                s2c_log_delta: scales.s2c_log_delta,
                eval_mod: EvalModSpec {
                    eval_mod_type,
                    log_delta: scales.eval_mod_log_delta,
                    coeffs_log_delta: scales.eval_mod_coeffs_log_delta,
                    ..self.spec.eval_mod
                },
                ..self.spec
            },
        )
    }

    /// Re-derives the preset with EvalMod's polynomial: the Han–Ki fit of degree `degree` on `interval` integers on
    /// each side of zero, followed by `log_interval_reduction` squarings.
    ///
    /// `interval` must bound the integer the raise adds: a coefficient past it leaves EvalMod's range and comes out
    /// wrong. That integer has a standard deviation of about `sqrt((h + 1) / 12)` for a sparse secret of Hamming weight
    /// `h`, and the bound is the caller's to size to the coefficients it raises.
    ///
    /// The coefficients keep the preset's scale, but that of an [`EvalModType::CompactCos`] serves its fixed constants
    /// only: they then take the scale of the Han–Ki presets.
    pub fn with_eval_mod_polynomial(&self, interval: usize, degree: usize, log_interval_reduction: usize) -> Result<Self> {
        self.rederive(
            "with_eval_mod_polynomial",
            PresetSpec {
                derived: true,
                eval_mod: EvalModSpec {
                    eval_mod_type: EvalModType::CosHKEven,
                    interval,
                    degree,
                    log_interval_reduction,
                    ..self.spec.eval_mod.with_fitted_coefficients()
                },
                ..self.spec
            },
        )
    }

    /// Re-derives the preset with EvalMod's polynomial as the complex exponential: the continuous fit of degree `degree`
    /// on `interval` integers on each side of zero, followed by `log_interval_reduction` squarings.
    ///
    /// The fit holds on the whole interval, so the message may fill the modulus, down to a message ratio of 1 bit; the
    /// bound on `interval` is that of [`Self::with_eval_mod_polynomial`], on the whole raised coefficient. The plan
    /// states what EvalMod then leaves and which bootstrap refuses it: see [`BootstrappingPlan`].
    ///
    /// Fails on a C2S-first preset or one with EvalRound+.
    pub fn with_eval_mod_exponential(&self, interval: usize, degree: usize, log_interval_reduction: usize) -> Result<Self> {
        self.rederive(
            "with_eval_mod_exponential",
            PresetSpec {
                derived: true,
                eval_mod: EvalModSpec {
                    eval_mod_type: EvalModType::ExpCmplx,
                    interval,
                    degree,
                    log_interval_reduction,
                    ..self.spec.eval_mod.with_fitted_coefficients()
                },
                ..self.spec
            },
        )
    }

    /// Re-derives the preset to leave `output_k` bits, for a circuit that spends fewer than the preset offers: the
    /// raised width and every key follow.
    pub fn with_output_k(&self, output_k: usize) -> Result<Self> {
        build(
            "with_output_k",
            PresetSpec {
                output_k,
                derived: true,
                ..self.spec
            },
        )
    }

    /// Re-derives the preset with the SlotsToCoeffs schedule `s2c_schedule` (`(layers, giant step)` pairs, in evaluation
    /// order): each factor spends one SlotsToCoeffs scale from the input width.
    pub fn with_slots_to_coeffs(&self, s2c_schedule: &'static [(usize, usize)]) -> Result<Self> {
        self.rederive(
            "with_slots_to_coeffs",
            PresetSpec {
                s2c_schedule,
                derived: true,
                ..self.spec
            },
        )
    }

    /// Re-derives the preset with an input `bits` wider, for a circuit between SlotsToCoeffs and the raise that spends
    /// them: SlotsToCoeffs and the keys of its rotations take the wider input, and hand that circuit `bits` above the
    /// raise's input.
    ///
    /// Fails on a C2S-first preset, which has no such place.
    /// If the CI subring preset's inbound key exceeds its bound, call
    /// `with_log_subring_gap(1)?` or `with_log_subring_gap(0)?` first.
    pub fn with_input_headroom(&self, bits: usize) -> Result<Self> {
        ensure!(
            self.spec.pipeline == BootstrappingPipeline::S2CFirst,
            "only an S2C-first bootstrap runs a circuit between SlotsToCoeffs and the raise"
        );
        self.rederive(
            "with_input_headroom",
            PresetSpec {
                input_headroom: bits,
                derived: true,
                ..self.spec
            },
        )
    }

    /// Re-derives the preset with [`BootstrappingPlan::with_log_subring_gap`], fitting the inbound key
    /// to the 128-bit bound at degree `N >> log_secret_gap`.
    pub fn with_log_subring_gap(&self, log_secret_gap: usize) -> Result<Self> {
        build(
            "with_log_subring_gap",
            PresetSpec {
                log_secret_gap,
                split_first_factor: self.spec.split_first_factor && log_secret_gap == self.spec.log_secret_gap,
                grouped_public_fft_raise: self.spec.grouped_public_fft_raise
                    && log_secret_gap > 0
                    && self
                        .spec
                        .c2s_schedule
                        .first()
                        .is_some_and(|&(depth, _)| log_secret_gap <= depth),
                derived: true,
                ..self.spec
            },
        )
    }

    /// Refit the keys for [`BootstrappingPlan::with_split_first_factor`] at the same scales.
    /// Changing the schedule, secret gap, CoeffsToSlots scale, or EvalMod type or interval resets this choice.
    ///
    /// # Errors
    ///
    /// Returns an error if the plan cannot split or the new keys exceed their modulus bounds.
    pub fn with_split_first_factor(&self, split: bool) -> Result<Self> {
        self.rederive(
            "with_split_first_factor",
            PresetSpec {
                split_first_factor: split,
                grouped_public_fft_raise: if split { false } else { self.spec.grouped_public_fft_raise },
                derived: true,
                ..self.spec
            },
        )
    }

    /// Re-derives the preset for plaintexts in `Z[X^(2^log_gap)]`, on the schedules of that many fewer layers: see
    /// [`BootstrappingPlan::with_log_gap`]. A key under the sparse secret of the subring splits into `2^log_gap` RLWE
    /// samples of the subring's degree, so its modulus is bounded at that degree.
    ///
    /// A gap moves the first CoeffsToSlots factor onto the raise, which requires the preset's sparse encapsulation.
    ///
    /// Fails when the preset's level has no bound for the sparse secret at that degree, or a key does not fit it.
    pub fn with_log_gap(
        &self,
        log_gap: usize,
        c2s_schedule: &'static [(usize, usize)],
        s2c_schedule: &'static [(usize, usize)],
    ) -> Result<Self> {
        self.rederive(
            "with_log_gap",
            PresetSpec {
                log_gap,
                derived: true,
                c2s_schedule,
                c2s_first_factor_on_raise: true,
                s2c_schedule,
                ..self.spec
            },
        )
    }

    /// Re-derives the preset at degree `2^log_n`, with the transforms `c2s_schedule` and `s2c_schedule` for its slots, the
    /// dense secret of that degree and the sparse secret of the subring of its gap, to whose modulus bounds at the
    /// preset's level every key is re-fitted. Fails when the level has no bound for a secret at that degree, or when the
    /// preset's widths exceed the bounds, so a preset this narrows must be narrow by then.
    /// Before shrinking the CI subring preset to `log_n = 15`, call `with_log_subring_gap(1)?`
    /// or `with_log_subring_gap(0)?` to fit the inbound key. The dense keys must also fit the new degree.
    pub fn with_log_n(
        &self,
        log_n: usize,
        c2s_schedule: &'static [(usize, usize)],
        s2c_schedule: &'static [(usize, usize)],
    ) -> Result<Self> {
        self.rederive(
            "with_log_n",
            PresetSpec {
                log_n,
                derived: true,
                c2s_schedule,
                s2c_schedule,
                ..self.spec
            },
        )
    }

    /// Re-derives the preset with the gadget digits of the high-modulus keys
    /// capped at `max_dsize` whole limbs, each key taking the digit of fewest rows
    /// its use admits under the cap, or the off-limb digit of fewest rows when no
    /// whole-limb digit fits its bound, and a digit of `dense_to_sparse_dsize` limbs
    /// for the dense-to-sparse key, off a limb on the same terms at one limb. Fails when some key has no digit under the cap
    /// that fits the modulus bound of its secret.
    pub fn with_dsizes(&self, max_dsize: usize, dense_to_sparse_dsize: usize) -> Result<Self> {
        build(
            "with_dsizes",
            PresetSpec {
                max_dsize: Some(max_dsize),
                dense_to_sparse_dsize,
                ..self.spec
            },
        )
    }

    /// Largest limb radix at which every accumulation of the bootstrap stays
    /// within the extended precision of backend `BE`, on the conjugate-invariant ring
    /// for EvalMod there, with a failure probability of at most
    /// `2^-failure_bits` over the whole bootstrap, by the model of
    /// [`Module::max_base2k`](poulpy_hal::layouts::Module::max_base2k); zero when
    /// no radix fits, and on a replicated preset, whose maps the model does not cover.
    ///
    /// The widest accumulations are the giant-step passes of the transforms: an
    /// output limb sums, without normalizing, the product of every diagonal of a
    /// factor with a baby rotation, over the diagonal's limbs, and the key switch
    /// of every giant step, over the operand limbs. A first factor on the raise
    /// sums at most one key switch per diagonal over fewer limbs, which that count covers,
    /// a folded `u` runs the last CoeffsToSlots pass twice, and EvalRound+ adds the
    /// pass of its cancellation.
    /// An output limb of each of EvalMod's ciphertext products, as many as
    /// [`EvalModPlan::max_ciphertext_products`] bounds, sums a product per limb,
    /// one of them a square. On the CI ring EvalMod runs on that ring, and the two
    /// conversions of degree `2N` sum a key-switch product per operand limb on the standard ring.
    /// The failure budget is split over the outputs of every pass, and the radix
    /// ignores the security bounds, which [`Self::with_backend_base2k`] applies.
    pub fn max_backend_base2k<BE: MaxBase2k>(&self, failure_bits: usize) -> usize {
        if self.spec.slot_layout != SlotLayout::Full {
            return 0;
        }
        let n = self.n;
        let eval_mod_ring = self.plan.eval_mod_ring();
        let ci = eval_mod_ring != EvalModRing::Standard;
        let ci_conv_terms = match eval_mod_ring {
            EvalModRing::ConjugateInvariant {
                pre: CIConversion::FusedButterfly { .. },
                ..
            } => 3,
            _ => 1,
        };
        for base2k in (1..=62).rev() {
            let limbs = self.bootstrap_k.div_ceil(base2k);
            let (products, transform_passes) = self.transform_accumulations(base2k);
            let passes = transform_passes + self.plan.eval_mod().max_ciphertext_products() + if ci { 2 } else { 0 };
            // Each accumulation's output polynomials: two columns, every limb.
            let failure_bits = failure_bits + (passes * 2 * limbs).next_power_of_two().ilog2() as usize;
            let transforms = Module::<BE>::max_base2k::<Standard>(n, products, failure_bits, false);
            let eval_mod =
                if ci {
                    Module::<BE>::max_base2k_squares::<ConjugateInvariant>(n, limbs, 1, failure_bits).min(
                        Module::<BE>::max_base2k::<Standard>(2 * n, ci_conv_terms * limbs, failure_bits, false),
                    )
                } else {
                    Module::<BE>::max_base2k_squares::<Standard>(n, limbs, 1, failure_bits)
                };
            if transforms.min(eval_mod) >= base2k {
                return base2k;
            }
        }
        0
    }

    /// Re-derives the preset at the largest radix [`Self::max_backend_base2k`]
    /// allows on backend `BE` and the modulus bounds admit (see
    /// [`Self::with_base2k`]).
    ///
    /// # Errors
    ///
    /// On a replicated preset, which the model does not cover, and when no radix fits.
    pub fn with_backend_base2k<BE: MaxBase2k>(&self, failure_bits: usize) -> Result<Self> {
        ensure!(
            self.spec.slot_layout == SlotLayout::Full,
            "{}: a replicated preset has no backend radix model, take its radix with with_base2k",
            self.spec.name
        );
        let max = self.max_backend_base2k::<BE>(failure_bits);
        (1..=max)
            .rev()
            .find_map(|base2k| self.with_base2k(base2k).ok())
            .with_context(|| format!("no radix up to {max} fits the modulus bounds of {}", self.spec.name))
    }

    /// Worst count of degree-`N` products an output limb of a transform pass
    /// accumulates at radix `base2k`, and the number of such passes.
    fn transform_accumulations(&self, base2k: usize) -> (usize, usize) {
        let log_n = self.spec.log_n;
        let operand = self.bootstrap_k.div_ceil(base2k);
        let mut transforms = vec![self.plan.coeffs_to_slots(), self.plan.slots_to_coeffs()];
        transforms.extend(self.plan.coeffs_to_slots_bypass());
        // The logical first factor bounds the products in each pass of a split.
        // Count the keyless prefix separately in the union bound.
        let (mut products, mut passes) = (1, usize::from(self.plan.splits_first_factor()));
        for dft in transforms {
            let meta = dft.coeffs_meta();
            let diagonal_limbs = (meta.log_delta() + meta.log_budget()).div_ceil(base2k);
            let factors = dft.diagonal_galois(log_n).into_iter().zip(dft.schedule().giant_steps());
            for (factor, (galois, giant_step)) in factors.enumerate() {
                // With the plan's own schedule: the tree of power-of-two keys switches more.
                let index = LinearTransformationLayout {
                    galois,
                    slots: 1 << log_n,
                    strategy: dft.factor_strategy(giant_step),
                }
                .index();
                let diagonals: usize = index.index.iter().map(Vec::len).sum();
                let pass_products = if factor == 0 && dft.first_factor_on_raise() && self.plan.grouped_public_fft_raise() {
                    // Grouped public-FFT raise sums one single-digit key switch per representative group.
                    diagonals >> self.plan.log_group_size()
                } else if dft.kind() == DFTType::Decode && self.plan.s2c_direct() {
                    // Direct SlotsToCoeffs sums one gadget product per diagonal over the narrow input limbs.
                    let in_limbs = self.input_k.div_ceil(base2k);
                    diagonals * in_limbs
                } else {
                    // A factor on the raise switches each group of terms from the raise secret, the identity's included; after
                    // the raise, the identity giant step stays under the dense secret and switches nothing.
                    let switches = if factor == 0 && dft.first_factor_on_raise() {
                        diagonals >> self.plan.log_group_size()
                    } else {
                        index.rotations.giant_key_switches(
                            index
                                .giant_galois
                                .iter()
                                .zip(&index.index)
                                .filter(|(_, babies)| !babies.is_empty())
                                .map(|(&galois, _)| galois),
                        )
                    };
                    diagonals * diagonal_limbs + switches * operand
                };
                products = products.max(pass_products);
                passes += 1;
            }
        }
        // EvalRound+ subtracts `K·x` from EvalMod's output: one more pass, of two terms.
        if self.plan.coeffs_to_slots_bypass().is_some() {
            passes += 1;
        }
        // A folded `u` runs the last CoeffsToSlots factor twice, on the same diagonals.
        if let EvalModRing::ConjugateInvariant {
            pre: CIConversion::Folded,
            ..
        } = self.plan.eval_mod_ring()
        {
            passes += 1;
        }
        (products, passes)
    }

    /// Width required by an input ciphertext, i.e. the width the application
    /// must stop consuming at. For an S2C-first preset this includes the
    /// SlotsToCoeffs bits consumed below ModUp.
    pub fn input_k(&self) -> usize {
        self.input_k
    }

    /// Width after bootstrapping, at the input scale.
    pub fn output_k(&self) -> usize {
        self.output_k
    }

    /// Physical width at ModUp, and the bootstrap allocation width.
    pub fn bootstrap_k(&self) -> usize {
        self.bootstrap_k
    }

    /// Validated circuit plan.
    pub fn plan(&self) -> &BootstrappingPlan {
        &self.plan
    }

    /// Evaluation-key layouts sized for this preset.
    pub fn keys_layout(&self) -> &BootstrappingKeysLayout {
        &self.keys_layout
    }

    /// Layout of a ciphertext accepted by the preset.
    pub fn input_layout(&self) -> CKKSLayout {
        self.ciphertext_layout(self.input_k)
    }

    /// Layout to allocate for the bootstrap destination.
    ///
    /// Evaluation narrows its logical width to [`Self::output_k`], while the
    /// backing allocation retains this bootstrap capacity.
    pub fn bootstrap_layout(&self) -> CKKSLayout {
        self.ciphertext_layout(self.bootstrap_k)
    }

    /// Logical layout produced by the bootstrap, at the input scale.
    pub fn output_layout(&self) -> CKKSLayout {
        self.ciphertext_layout(self.output_k)
    }

    fn ciphertext_layout(&self, k: usize) -> CKKSLayout {
        // A replicated batch repeats every `kR` slots: its message lies in the subring of that many slots.
        let log_sparsity = match self.spec.slot_layout {
            SlotLayout::Full => 0,
            SlotLayout::Replicated(layout) => (self.spec.log_n - 1).saturating_sub(layout.log_k() + layout.log_r()),
        };
        CKKSLayout {
            glwe_layout: GLWELayout {
                n: Degree(self.n as u32),
                base2k: Base2K(self.spec.base2k as u32),
                k: TorusPrecision(k as u32),
                rank: Rank(self.spec.rank as u32),
            },
            meta: GLWEPlaintextMeta {
                scale: Scale::Log(self.spec.log_delta),
                slots: SlotsKind::Complex,
                log_sparsity,
                slot_layout: self.spec.slot_layout,
            },
        }
    }
}

/// C2S-first full-slot preset at `N = 2^16` for inputs at scale `2^35`,
/// producing 636-bit ciphertexts at scale `2^35` with at least 20 bits of precision.
///
/// Uses an optimized Han–Ki EvalMod and three factors per transform, as the
/// S2C-first preset does. The input and raised widths are 41 and 1381 bits. The
/// output has 595 usable bits (17 levels) before reaching the 41-bit input
/// width; the bootstrap restores scale `2^35` automatically.
pub fn n16_d35_k636_p20_c2s() -> Result<BootstrappingPreset> {
    build(
        "n16_d35_k636_p20_c2s",
        PresetSpec {
            name: "n16_d35_k636_p20_c2s",
            log_n: 16,
            base2k: 52,
            rank: 1,
            log_delta: 35,
            output_k: 636,
            log2_precision: 20,
            derived: false,
            dense_hamming_weight: 1024,
            sparse_hamming_weight: 32,
            bounds: ModulusBounds::RlweParams128,
            max_dsize: None,
            dense_to_sparse_dsize: 1,
            pipeline: BootstrappingPipeline::C2SFirst,
            log_msg_ratio: 6,
            c2s_schedule: &C2S_SCHEDULE,
            c2s_first_factor_on_raise: false,
            split_first_factor: false,
            grouped_public_fft_raise: false,
            c2s_centered_groups: false,
            s2c_direct: false,
            input_log_amplify: 0,
            power_of_two_keys: false,
            eval_mod_ring: EvalModRing::Standard,
            c2s_guard_bits: 0,
            c2s_log_delta: 51,
            c2s_log_budget: 2,
            c2s_bypass_log_delta: None,
            s2c_schedule: &S2C_SCHEDULE,
            s2c_log_delta: 35,
            s2c_log_budget: 2,
            input_headroom: 0,
            log_gap: 0,
            log_secret_gap: 0,
            eval_mod: optimized_han_ki(),
            slot_layout: SlotLayout::Full,
            transform_factors: 0,
            placement_factors: 0,
            c2s_last_log_delta: None,
            working_bits: 0,
            s2c_guard_bits: 0,
        },
    )
}

/// S2C-first full-slot preset at `N = 2^16` for inputs at scale `2^35`,
/// producing 733-bit ciphertexts with at least 20 bits of precision.
///
/// Uses an optimized Han–Ki EvalMod and three factors per transform. The initial
/// S2C is evaluated below ModUp, so the input width is 138 bits (the 48-bit ModUp
/// modulus plus 90 bits of SlotsToCoeffs) and the raised width 1353 bits,
/// including six C2S guard bits. The application must hand the ciphertext back at
/// 138 bits: 595 bits (17 rescales at the input scale) are usable, one more than
/// the C2S-first preset despite the larger `k`.
pub fn n16_d35_k733_p20_s2c() -> Result<BootstrappingPreset> {
    build(
        "n16_d35_k733_p20_s2c",
        PresetSpec {
            name: "n16_d35_k733_p20_s2c",
            log_n: 16,
            base2k: 52,
            rank: 1,
            log_delta: 35,
            output_k: 733,
            log2_precision: 20,
            derived: false,
            dense_hamming_weight: 1024,
            sparse_hamming_weight: 32,
            bounds: ModulusBounds::RlweParams128,
            max_dsize: None,
            dense_to_sparse_dsize: 1,
            pipeline: BootstrappingPipeline::S2CFirst,
            log_msg_ratio: 13,
            c2s_schedule: &C2S_SCHEDULE,
            c2s_first_factor_on_raise: false,
            split_first_factor: false,
            grouped_public_fft_raise: false,
            c2s_centered_groups: false,
            s2c_direct: false,
            input_log_amplify: 0,
            power_of_two_keys: false,
            eval_mod_ring: EvalModRing::Standard,
            c2s_guard_bits: 6,
            c2s_log_delta: 50,
            c2s_log_budget: 3,
            c2s_bypass_log_delta: None,
            s2c_schedule: &S2C_SCHEDULE,
            s2c_log_delta: 30,
            s2c_log_budget: 2,
            input_headroom: 0,
            log_gap: 0,
            log_secret_gap: 0,
            eval_mod: optimized_han_ki(),
            slot_layout: SlotLayout::Full,
            transform_factors: 0,
            placement_factors: 0,
            c2s_last_log_delta: None,
            working_bits: 0,
            s2c_guard_bits: 0,
        },
    )
}

/// C2S-first full-slot preset at `N = 2^15` for inputs at scale `2^35`,
/// producing 180-bit ciphertexts with at least 18 bits of precision.
///
/// The input and raised widths are 40 and 780 bits. The output has 140 usable
/// bits (four levels) at the input scale.
pub fn n15_d35_k180_p18_c2s() -> Result<BootstrappingPreset> {
    build(
        "n15_d35_k180_p18_c2s",
        PresetSpec {
            name: "n15_d35_k180_p18_c2s",
            log_n: 15,
            base2k: 52,
            rank: 1,
            log_delta: 35,
            output_k: 180,
            log2_precision: 18,
            derived: false,
            dense_hamming_weight: 1024,
            sparse_hamming_weight: 32,
            bounds: ModulusBounds::RlweParams128,
            max_dsize: None,
            dense_to_sparse_dsize: 1,
            pipeline: BootstrappingPipeline::C2SFirst,
            log_msg_ratio: 5,
            c2s_schedule: &[(7, 2048), (7, 16)],
            c2s_first_factor_on_raise: false,
            split_first_factor: false,
            grouped_public_fft_raise: false,
            c2s_centered_groups: false,
            s2c_direct: false,
            input_log_amplify: 0,
            power_of_two_keys: false,
            eval_mod_ring: EvalModRing::Standard,
            c2s_guard_bits: 0,
            c2s_log_delta: 50,
            c2s_log_budget: 2,
            c2s_bypass_log_delta: None,
            s2c_schedule: &[(7, 16), (7, 2048)],
            s2c_log_delta: 29,
            s2c_log_budget: 2,
            input_headroom: 0,
            log_gap: 0,
            log_secret_gap: 0,
            eval_mod: EvalModSpec {
                log_delta: 53,
                ..optimized_han_ki()
            },
            slot_layout: SlotLayout::Full,
            transform_factors: 0,
            placement_factors: 0,
            c2s_last_log_delta: None,
            working_bits: 0,
            s2c_guard_bits: 0,
        },
    )
}

/// Insecure S2C-first preset at `N = 2^11` for the test suite: the reference
/// S2C-first spec on a ring small enough for a non-ignored test, so the key
/// shapes the presets derive (narrow conjugation and SlotsToCoeffs keys) run
/// end to end. Its secret bounds are placeholders, not security limits; the
/// dense one leaves the 800-bit raised width the margin of a few digits.
#[cfg(feature = "test-utils")]
pub(crate) fn insecure_n11_d35_k180_p20_s2c() -> Result<BootstrappingPreset> {
    build(
        "insecure_n11_d35_k180_p20_s2c",
        PresetSpec {
            name: "insecure_n11_d35_k180_p20_s2c",
            log_n: 11,
            base2k: 52,
            rank: 1,
            log_delta: 35,
            output_k: 180,
            log2_precision: 20,
            derived: false,
            dense_hamming_weight: 192,
            sparse_hamming_weight: 32,
            bounds: ModulusBounds::Placeholder {
                dense: 1024,
                sparse: 1024,
            },
            max_dsize: None,
            dense_to_sparse_dsize: 1,
            pipeline: BootstrappingPipeline::S2CFirst,
            log_msg_ratio: 13,
            c2s_schedule: &[(4, 4), (3, 4), (3, 4)],
            c2s_first_factor_on_raise: false,
            split_first_factor: false,
            grouped_public_fft_raise: false,
            c2s_centered_groups: false,
            s2c_direct: false,
            input_log_amplify: 0,
            power_of_two_keys: false,
            eval_mod_ring: EvalModRing::Standard,
            c2s_guard_bits: 6,
            c2s_log_delta: 50,
            c2s_log_budget: 3,
            c2s_bypass_log_delta: None,
            s2c_schedule: &[(2, 4), (4, 4), (4, 4)],
            s2c_log_delta: 30,
            s2c_log_budget: 2,
            input_headroom: 0,
            log_gap: 0,
            log_secret_gap: 0,
            eval_mod: optimized_han_ki(),
            slot_layout: SlotLayout::Full,
            transform_factors: 0,
            placement_factors: 0,
            c2s_last_log_delta: None,
            working_bits: 0,
            s2c_guard_bits: 0,
        },
    )
}

/// Insecure C2S-first preset at `N = 2^11` for the test suite: [`n16_d35_k636_p20_c2s`]
/// on the ring and with the transform factors of [`insecure_n11_d35_k180_p20_s2c`],
/// so the key shapes of a C2S-first plan, SlotsToCoeffs keys used below EvalMod
/// among them, run end to end. Its secret bounds are placeholders, not security limits.
#[cfg(feature = "test-utils")]
pub(crate) fn insecure_n11_d35_k100_p17_c2s() -> Result<BootstrappingPreset> {
    let s2c = insecure_n11_d35_k180_p20_s2c()?.spec;
    build(
        "insecure_n11_d35_k100_p17_c2s",
        PresetSpec {
            name: "insecure_n11_d35_k100_p17_c2s",
            log_n: s2c.log_n,
            output_k: 100,
            log2_precision: 17,
            derived: false,
            dense_hamming_weight: s2c.dense_hamming_weight,
            sparse_hamming_weight: s2c.sparse_hamming_weight,
            bounds: s2c.bounds,
            c2s_schedule: s2c.c2s_schedule,
            s2c_schedule: s2c.s2c_schedule,
            ..n16_d35_k636_p20_c2s()?.spec
        },
    )
}

/// [`n16_d35_k733_p20_s2c`] tuned for speed: 685-bit ciphertexts with at least
/// 19 bits of precision and 15 usable 35-bit levels (`input_k = 153`, `bootstrap_k = 1283`).
///
/// The pre-ModUp `SlotsToCoeffs` runs three direct weighted-key linear stages (`5+5+5` layers) with
/// 2-bit input amplification (`AMPLIFY = 4`), followed by an 8-layer grouped public-FFT modulus raise
/// on the `u(X^4)` subring (`64` single-digit offset keys) and two centered-BSGS wide `CoeffsToSlots`
/// factors (`3+3` layers). The final 1-layer butterfly of `CoeffsToSlots` is fused with `u` into three
/// weighted conjugate-invariant trace keys (`CIConversion::FusedButterfly`), EvalMod evaluates the
/// per-level scaled compact cosine (`EvalModType::CompactCosScaled`) on the conjugate-invariant ring,
/// and the return embedding key folds `v` (carrying the amplification and cubic sine response compensation).
pub fn n16_d35_k685_p19_s2c_ffr_ci_subring() -> Result<BootstrappingPreset> {
    build(
        "n16_d35_k685_p19_s2c_ffr_ci_subring",
        PresetSpec {
            name: "n16_d35_k685_p19_s2c_ffr_ci_subring",
            output_k: 685,
            log2_precision: 19,
            derived: false,
            log_secret_gap: 2,
            split_first_factor: false,
            grouped_public_fft_raise: true,
            c2s_centered_groups: true,
            s2c_direct: true,
            input_log_amplify: 2,
            c2s_schedule: &[(8, 1), (3, 48), (4, 6)],
            c2s_first_factor_on_raise: true,
            power_of_two_keys: false,
            eval_mod_ring: EvalModRing::ConjugateInvariant {
                pre: CIConversion::FusedButterfly { log_delta: 45 },
                post: CIConversion::Product { log_delta: 32 },
            },
            c2s_guard_bits: 4,
            c2s_log_delta: 43,
            s2c_schedule: &[(5, 7), (5, 224), (5, 4096)],
            s2c_log_delta: 35,
            eval_mod: compact_cosine_scaled(),
            ..n16_d35_k733_p20_s2c()?.spec
        },
    )
}

/// Every preset, in a stable order.
pub fn all() -> Result<Vec<BootstrappingPreset>> {
    const PRESETS: &[fn() -> Result<BootstrappingPreset>] = &[
        n16_d35_k636_p20_c2s,
        n16_d35_k733_p20_s2c,
        n15_d35_k180_p18_c2s,
        n16_d35_k685_p19_s2c_ffr_ci_subring,
    ];
    PRESETS.iter().map(|build| build()).collect()
}

/// Replicated preset at `N = 2^14` for batches at the leveled scale `2^20`: 2 levels, outputs of 109 bits, at least 22
/// bits of precision on the data slots. The input and raised widths are 59 and 386 bits. It measures 22.97 bits at
/// least, on 64 values of `U32_45`, the unit it was measured on: the other units of 30 bits of suppression or more that
/// its check admits, and the batch sizes the precision test does not run, are not measured.
///
/// # Errors
///
/// When the unit of `layout` suppresses fewer than 30 bits, the plan refuses `layout` at `N = 2^14`
/// ([`BootstrappingPlan::with_slot_layout`]), or the keys exceed the modulus bounds of the secrets, as for `U8_40`.
pub fn n14_d20_k109_p22_s2c(layout: ReplicatedLayout) -> Result<BootstrappingPreset> {
    build(
        "n14_d20_k109_p22_s2c",
        paper_spec("n14_d20_k109_p22_s2c", 14, 109, 22, layout),
    )
}

/// Replicated preset at `N = 2^15`: 16 levels at `2^20`, outputs of 389 bits, at least 21 bits of precision. The input
/// and raised widths are 59 and 666 bits, 714 on `U8_40`. It measures 21.58 bits at least, on 64 values of `U8_40`
/// (23.00 on `U32_45`), the units it was measured on: the other units of 29 bits of suppression or more that its check
/// admits, and the batch sizes the precision test does not run, are not measured.
///
/// # Errors
///
/// When the unit of `layout` suppresses fewer than 29 bits, the plan refuses `layout` at `N = 2^15`
/// ([`BootstrappingPlan::with_slot_layout`]), or the keys exceed the modulus bounds of the secrets.
pub fn n15_d20_k389_p21_s2c(layout: ReplicatedLayout) -> Result<BootstrappingPreset> {
    build(
        "n15_d20_k389_p21_s2c",
        paper_spec("n15_d20_k389_p21_s2c", 15, 389, 21, layout),
    )
}

/// Replicated preset at `N = 2^16`: 30 levels at `2^20`, outputs of 763 bits, at least 22 bits of precision. Each map
/// is factored into two DFT factors and two placement factors, the `SlotsToCoeffs` diagonals at `2^30` and the inner
/// `CoeffsToSlots` ones at `2^54`, the first `CoeffsToSlots` factor on the raise, whose keys replace the return key, for
/// batches of `2^4` to `2^10` values with `R = 16`. The input and raised widths are 153 and 1148 bits, 1196 on `U8_40`.
/// The ephemeral secret `u(X^4)` lets the raise project the two highest CoeffsToSlots trace levels.
/// It measures 22.34 bits at least, on `2^10` values of `U32_45` (23.03 on 64 values of `U8_40`).
/// The precision tests cover a subset of admitted layouts.
///
/// # Errors
///
/// When the unit of `layout` suppresses fewer than 30 bits, `layout` holds fewer than the 4 values two placement
/// factors take, the plan refuses `layout` at `N = 2^16` ([`BootstrappingPlan::with_slot_layout`]), or the keys exceed
/// the modulus bounds of the secrets.
pub fn n16_d20_k763_p22_s2c_ffr_factored_subring(layout: ReplicatedLayout) -> Result<BootstrappingPreset> {
    let paper = paper_spec("n16_d20_k763_p22_s2c_ffr_factored_subring", 16, 763, 22, layout);
    build(
        "n16_d20_k763_p22_s2c_ffr_factored_subring",
        PresetSpec {
            transform_factors: 2,
            placement_factors: 2,
            c2s_first_factor_on_raise: true,
            log_secret_gap: 2,
            c2s_log_delta: 54,
            c2s_last_log_delta: Some(paper.c2s_log_delta),
            s2c_log_delta: 30,
            ..paper
        },
    )
}

/// The spec of the circuit of [ePrint 2026/2513](https://eprint.iacr.org/2026/2513) for `layout` at degree `2^log_n`:
/// inputs at `2^20` lifted by 10 bits to `2^30` with a message ratio of `2^13`, dense maps at `2^26` and `2^34`, the
/// raise lifted by 6 bits beside the 8 working bits, and the EvalMod of [`paper_eval_mod_spec`], packed when its two
/// batches fit the ring.
pub(crate) fn paper_spec(
    name: &'static str,
    log_n: usize,
    output_k: usize,
    log2_precision: usize,
    layout: ReplicatedLayout,
) -> PresetSpec {
    PresetSpec {
        name,
        log_n,
        base2k: 52,
        rank: 1,
        log_delta: 20,
        output_k,
        log2_precision,
        derived: false,
        dense_hamming_weight: 1024,
        sparse_hamming_weight: 32,
        bounds: ModulusBounds::RlweParams128,
        max_dsize: None,
        dense_to_sparse_dsize: 1,
        pipeline: BootstrappingPipeline::S2CFirst,
        log_msg_ratio: 13,
        c2s_schedule: &[],
        c2s_first_factor_on_raise: false,
        split_first_factor: false,
        grouped_public_fft_raise: false,
        c2s_centered_groups: false,
        s2c_direct: false,
        input_log_amplify: 0,
        power_of_two_keys: false,
        eval_mod_ring: EvalModRing::Standard,
        c2s_guard_bits: 14,
        c2s_log_delta: 34,
        c2s_log_budget: 0,
        c2s_bypass_log_delta: None,
        s2c_schedule: &[],
        s2c_log_delta: 26,
        s2c_log_budget: 0,
        input_headroom: 0,
        log_gap: 0,
        log_secret_gap: 0,
        eval_mod: EvalModSpec {
            packed: 4 << (layout.log_k() + layout.log_r()) <= 1usize << log_n,
            ..paper_eval_mod_spec(&layout, log_n)
        },
        slot_layout: SlotLayout::Replicated(layout),
        transform_factors: 1,
        placement_factors: 0,
        c2s_last_log_delta: None,
        working_bits: 8,
        s2c_guard_bits: 10,
    }
}

/// The EvalMod of [`paper_spec`] for `layout` at degree `2^log_n`: the even cosine of degree 30 on `K = 16` with 3 double
/// angles at the scale [`guard_log_delta`], constants at `2^26`.
pub(crate) fn paper_eval_mod_spec(layout: &ReplicatedLayout, log_n: usize) -> EvalModSpec {
    EvalModSpec {
        coeffs_log_delta: 26,
        log_delta: guard_log_delta(layout, log_n),
        ..optimized_han_ki()
    }
}

/// Bits above the guard growth and `log2(N/12)/2` at which the guards of [`paper_eval_mod_spec`] stay below 8 after its
/// last double angle with probability at least `1 - 2^-128` per bootstrapping, over a dense ternary secret of weight
/// 1024 and the shaped roundings.
const GUARD_MARGIN_BITS: f64 = 12.91;

/// EvalMod scale of a replicated preset at degree `2^log_n`: the least `d >= 28` with
/// `d >= guard_bits + log2(N/12)/2 + GUARD_MARGIN_BITS`, for the guard growth `guard_bits` of the unit of `layout`. Each
/// shaped rounding at `2^d` adds to a guard slot `t` an error of standard deviation
/// `u_j sqrt(N (1 + |s(ζ_t)|^2) / 12) / 2^d` for its class magnitude `u_j` and the secret `s`, and EvalMod's masked
/// constants leave its guards to squarings `x -> 2x^2` plus those errors, which [`GUARD_MARGIN_BITS`] bounds.
fn guard_log_delta(layout: &ReplicatedLayout, log_n: usize) -> usize {
    let guard_bits = ShapingProfile::<Standard>::new(layout).guard_bits();
    let degree_bits = (log_n as f64 - 12f64.ckks_log2()) / 2.0;
    28.max((guard_bits + degree_bits + GUARD_MARGIN_BITS).ceil() as usize)
}

/// Bits by which a unit's suppression must exceed a replicated preset's precision. The bootstrapping falls short of
/// the suppression by up to 5 bits: units of about 20 bits measure 16 to 19 bits on the logN14 preset.
const SUPPRESSION_MARGIN_BITS: usize = 8;

impl EvalModSpec {
    /// This spec with coefficients for a polynomial fitted at any scale: those of [`optimized_han_ki`] in place of the
    /// fixed ones of [`compact_cosine`].
    fn with_fitted_coefficients(self) -> Self {
        let fitted = optimized_han_ki();
        match self.eval_mod_type {
            EvalModType::CompactCos => Self {
                coeffs_log_delta: fitted.coeffs_log_delta,
                coeffs_log_budget: fitted.coeffs_log_budget,
                ..self
            },
            EvalModType::CompactCosScaled(_) => Self {
                coeffs_log_delta: fitted.coeffs_log_delta,
                coeffs_log_budget: fitted.coeffs_log_budget,
                log_delta: fitted.log_delta,
                ..self
            },
            _ => self,
        }
    }

    /// The EvalMod plan of this spec at the message ratio `2^log_msg_ratio`.
    pub(crate) fn plan(&self, log_msg_ratio: usize) -> EvalModPlan {
        EvalModPlan {
            eval_mod_type: self.eval_mod_type,
            log_msg_ratio,
            f_mod_degree: self.degree,
            f_mod_interval: self.interval,
            f_mod_log_interval_reduction: self.log_interval_reduction,
            f_mod_inv_degree: self.inverse_degree,
            scaling: match self.eval_mod_type {
                // The relabel by the message ratio that ends the raise lands on the unit circle.
                EvalModType::ExpCmplx => Some(std::f64::consts::TAU / (log_msg_ratio as f64).ckks_exp2()),
                _ => self.scaling,
            },
            split_strategy: self.split_strategy,
            coeffs_meta: CoeffsMeta::from_delta_budget(self.coeffs_log_delta, self.coeffs_log_budget),
            f_mod_log_delta: self.log_delta,
            packed: self.packed,
        }
    }
}

const fn optimized_han_ki() -> EvalModSpec {
    EvalModSpec {
        eval_mod_type: EvalModType::CosHKEven,
        degree: 30,
        interval: 16,
        log_interval_reduction: 3,
        inverse_degree: None,
        scaling: None,
        split_strategy: SplitStrategy::MinDepth,
        coeffs_log_delta: 42,
        coeffs_log_budget: 4,
        log_delta: 58,
        packed: false,
    }
}

/// [`optimized_han_ki`] with the per-level scaled compact cosine (`431` consumed bits vs `464`).
const fn compact_cosine_scaled() -> EvalModSpec {
    EvalModSpec {
        eval_mod_type: EvalModType::CompactCosScaled([52, 58, 58, 58, 54, 51, 50, 50]),
        degree: 32,
        coeffs_log_delta: 44,
        coeffs_log_budget: 8,
        log_delta: 52,
        ..optimized_han_ki()
    }
}

/// Builds the preset of `spec`, its security refusals naming `op`, the public method that
/// constructs or re-derives it.
pub(crate) fn build(op: &'static str, spec: PresetSpec) -> Result<BootstrappingPreset> {
    ensure!(spec.base2k > 0, "bootstrapping preset base2k must be nonzero");
    ensure!(spec.rank == 1, "bootstrapping presets currently require rank 1");
    ensure!(
        spec.max_dsize != Some(0),
        "bootstrapping preset key dsize cap must be nonzero"
    );
    ensure!(
        spec.dense_to_sparse_dsize > 0,
        "bootstrapping preset dense-to-sparse dsize must be nonzero"
    );
    let log_n = u32::try_from(spec.log_n).context("bootstrapping preset log_n does not fit u32")?;
    let n = 1usize
        .checked_shl(log_n)
        .context("bootstrapping preset ring degree overflow")?;
    ensure!(n <= u32::MAX as usize, "bootstrapping preset ring degree does not fit u32");
    if let SlotLayout::Replicated(layout) = spec.slot_layout {
        let suppression = ShapingProfile::<Standard>::new(&layout).suppression_bits();
        let needed = spec.log2_precision + SUPPRESSION_MARGIN_BITS;
        ensure!(
            suppression >= needed as f64,
            "{} guarantees {} bits, which needs a unit suppressing {needed} bits, but it suppresses {suppression:.2}",
            spec.name,
            spec.log2_precision
        );
    }
    let schedule = |fixed: &[(usize, usize)]| match spec.slot_layout {
        SlotLayout::Full => fixed.to_vec(),
        SlotLayout::Replicated(layout) => split_depth(layout.log_k(), spec.transform_factors)
            .into_iter()
            .map(|depth| (depth, 1))
            .collect(),
    };
    let slots_to_coeffs = DFTPlan::new(
        DFTType::Decode,
        schedule(spec.s2c_schedule),
        DFTOutputFormat::SplitRealAndImag,
        CoeffsMeta::from_delta_budget(spec.s2c_log_delta, spec.s2c_log_budget).with_fewest_limbs(),
    )?
    .with_scaling(match spec.pipeline {
        BootstrappingPipeline::C2SFirst => (spec.log_msg_ratio as f64).ckks_exp2(),
        BootstrappingPipeline::S2CFirst => 0.5,
    })?
    .with_power_of_two_keys(spec.power_of_two_keys)
    .with_placement_factors(spec.placement_factors);
    let coeffs_to_slots = DFTPlan::new(
        DFTType::Encode,
        schedule(spec.c2s_schedule),
        DFTOutputFormat::SplitRealAndImag,
        CoeffsMeta::from_delta_budget(spec.c2s_log_delta, spec.c2s_log_budget).with_fewest_limbs(),
    )?
    .with_power_of_two_keys(spec.power_of_two_keys)
    .with_centered_groups(spec.c2s_centered_groups)
    .with_placement_factors(spec.placement_factors);
    // Factored maps fit each factor's giant step to its diagonals.
    let (slots_to_coeffs, coeffs_to_slots) = match spec.placement_factors {
        0 => (slots_to_coeffs, coeffs_to_slots),
        _ => (
            slots_to_coeffs.with_optimal_bsgs(spec.log_n),
            coeffs_to_slots.with_optimal_bsgs(spec.log_n),
        ),
    };
    let coeffs_to_slots = match spec.c2s_last_log_delta {
        Some(log_delta) => coeffs_to_slots.with_last_factor_log_delta(log_delta),
        None => coeffs_to_slots,
    };
    let coeffs_to_slots = if spec.c2s_first_factor_on_raise {
        coeffs_to_slots.with_first_factor_on_raise()
    } else {
        coeffs_to_slots
    };
    let plan = BootstrappingPlan::new(
        spec.pipeline,
        BootstrappingTechniques {
            sparse_secret_encapsulation: Some(SparseSecretEncapsulation {
                hamming_weight: spec.sparse_hamming_weight,
            }),
            eval_round_plus: match spec.c2s_bypass_log_delta {
                Some(log_delta) => Some(EvalRoundPlus {
                    coeffs_to_slots_bypass: DFTPlan::new(
                        DFTType::Encode,
                        spec.c2s_schedule.to_vec(),
                        DFTOutputFormat::SplitRealAndImag,
                        CoeffsMeta::from_delta_budget(log_delta, spec.c2s_log_budget).with_fewest_limbs(),
                    )?
                    .with_scaling(1.0)?
                    .with_power_of_two_keys(spec.power_of_two_keys),
                }),
                None => None,
            },
        },
        coeffs_to_slots,
        spec.eval_mod.plan(spec.log_msg_ratio),
        slots_to_coeffs,
    )?;
    let plan = if spec.c2s_guard_bits == 0 {
        plan
    } else {
        plan.with_c2s_guard_bits(spec.c2s_guard_bits)?
    };
    let plan = plan
        .with_eval_mod_ring(spec.eval_mod_ring)?
        .with_log_gap(spec.log_gap)?
        .with_slot_layout(spec.slot_layout, spec.log_n)?
        .with_log_subring_gap(spec.log_secret_gap)?
        .with_split_first_factor(spec.split_first_factor)?
        .with_grouped_public_fft_raise(spec.grouped_public_fft_raise)?
        .with_direct_s2c(spec.s2c_direct)?
        .with_input_log_amplify(spec.input_log_amplify)?
        .with_working_bits(spec.working_bits)?
        .with_s2c_guard_bits(spec.s2c_guard_bits)?;
    finish(op, spec, n, plan)
}

/// The preset of `plan`: its widths, and its keys under the modulus bounds of `spec`.
fn finish(op: &'static str, spec: PresetSpec, n: usize, plan: BootstrappingPlan) -> Result<BootstrappingPreset> {
    let log_modulus = spec
        .log_delta
        .checked_add(spec.s2c_guard_bits + spec.working_bits + spec.log_msg_ratio)
        .context("bootstrapping preset input modulus overflow")?;
    let input_k = plan.input_k(log_modulus) + spec.input_headroom;
    let output_k = spec.output_k;
    ensure!(
        output_k >= input_k,
        "bootstrapping preset output width {output_k} is below its input width {input_k}"
    );
    let bootstrap_k = plan.bootstrap_k(output_k, spec.log_delta);
    let refused = |source| CKKSCompositionError::SecurityLevelNotMet { op, source };
    let (dense_log_modulus, sparse_log_modulus) = spec.log_modulus_bounds(n).map_err(refused)?;
    let keys_layout =
        spec.key_policy(dense_log_modulus, sparse_log_modulus)
            .keys_layout(&plan, bootstrap_k, input_k, spec.log_delta)?;

    let preset = BootstrappingPreset {
        spec,
        n,
        plan,
        keys_layout,
        input_k,
        output_k,
        bootstrap_k,
        dense_log_modulus,
        sparse_log_modulus,
    };
    match spec.bounds {
        ModulusBounds::RlweParams128 => preset.validate_security_128(preset.dense_secret()).map_err(refused)?,
        #[cfg(feature = "test-utils")]
        ModulusBounds::Placeholder { .. } => {}
    }
    Ok(preset)
}

/// The raised ciphertext and every key, under `dense` and the sparse secret of the plan (see
/// [`BootstrappingPlan::secrets`]).
impl ValidateSecurity for BootstrappingPreset {
    type Secrets = SecretDescription;

    fn moduli(&self, dense: &SecretDescription) -> Vec<Modulus> {
        let mut moduli = vec![Modulus {
            what: "raised ciphertext",
            secret: *dense,
            n: self.n(),
            log_q: self.bootstrap_k,
        }];
        moduli.extend(self.keys_layout.moduli(&self.plan.secrets(*dense)));
        moduli
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CKKSCompositionError,
        layouts::{CKKSFoldKeysLayout, FoldSecrets, RingSwitchKeys},
    };
    use poulpy_core::{
        CoreError,
        layouts::{Dnum, GGLWELayout, LWEInfos},
    };

    /// Bound of `secret` in the table the presets read.
    fn bound(secret: SecretDescription) -> usize {
        RlweParams.max_log_q(128, secret).unwrap()
    }

    /// Gadget precision of `key` (see [`poulpy_core::layouts::GGLWELayout::gadget_k`]).
    fn gadget_k<K: GGLWEInfos>(key: &K) -> usize {
        key.gglwe_layout().gadget_k().as_usize()
    }
    use crate::CKKSInfos;
    use crate::presets::first_factor::FIRST_FACTOR_GUARD_BITS;

    #[test]
    fn n15_d35_k180_p18_c2s_is_composable_and_within_bounds() {
        let preset = n15_d35_k180_p18_c2s().unwrap();

        assert_eq!(preset.n(), 1 << 15);
        assert_eq!(preset.plan().pipeline(), BootstrappingPipeline::C2SFirst);
        assert_eq!(preset.plan().eval_mod().eval_mod_type, EvalModType::CosHKEven);
        assert_eq!(preset.plan().eval_mod().consumed_bits(), 424);
        assert_eq!(preset.plan().coeffs_to_slots().consumed_bits(), 100);
        assert_eq!(preset.plan().slots_to_coeffs().consumed_bits(), 58);
        assert_eq!((preset.input_k(), preset.output_k(), preset.bootstrap_k()), (40, 180, 780));
        assert_eq!(preset.log2_precision(), Some(18));
        assert_eq!(preset.output_layout().log_delta(), 35);
        assert_eq!(preset.input_layout().meta(), preset.output_layout().meta());
        assert_eq!(
            preset.output_layout().log_budget() - preset.input_layout().log_budget(),
            4 * preset.log_delta()
        );
        let keys = preset.keys_layout();
        let encapsulation = keys.encapsulation.as_ref().unwrap();
        let wide = preset.widest_rotation_key();
        assert_eq!(wide.dsize().as_usize(), 1);
        assert_eq!(gadget_k(wide), 780);
        assert_eq!(wide.k_aux.as_usize(), 67);
        assert_eq!(wide.k().as_usize(), 847);
        // EvalMod starts 100 bits below the raised width: room for a 2-limb digit.
        assert_eq!(key_shapes([&keys.tensor_key]), [(104, 7)]);
        // The raise switches to the dense secret: two rows under the raised ciphertext, ending at the
        // raised width, at the modulus a key covering it would have.
        assert_eq!(sparse_to_dense_shape(&preset), (52, 2, 676, 847));
        assert_eq!(encapsulation.dense_to_sparse.k().as_usize(), 119);
        // Under a cap of one limb every high-modulus key takes one, and a wider
        // dense-to-sparse digit leaves less than a digit of guard under the sparse bound.
        let capped = preset.with_dsizes(1, 1).unwrap();
        assert!(
            capped
                .keys_layout()
                .rotation_key_layouts()
                .all(|key| key.dsize().as_usize() == 1)
        );
        assert!(preset.with_dsizes(1, 2).is_err());
    }

    #[test]
    fn n16_d35_k636_p20_c2s_is_composable_and_within_bounds() {
        let preset = n16_d35_k636_p20_c2s().unwrap();

        assert_eq!(preset.plan().pipeline(), BootstrappingPipeline::C2SFirst);
        assert_eq!(preset.plan().eval_mod().eval_mod_type, EvalModType::CosHKEven);
        assert_eq!(preset.plan().eval_mod().consumed_bits(), 464);
        assert_eq!(preset.plan().coeffs_to_slots().consumed_bits(), 153);
        assert_eq!(preset.plan().slots_to_coeffs().consumed_bits(), 105);
        assert_eq!((preset.input_k(), preset.output_k(), preset.bootstrap_k()), (41, 636, 1381));
        assert_eq!(preset.log2_precision(), Some(20));
        assert_eq!(preset.output_layout().log_delta(), 35);
        assert_eq!(preset.input_layout().meta(), preset.output_layout().meta());
        // 17 rescales at the input scale before the next bootstrap.
        assert_eq!(
            preset.output_layout().log_budget() - preset.input_layout().log_budget(),
            17 * preset.log_delta()
        );

        assert_layouts_within_bounds(&preset, (208, 7, 224, 1680));
        assert_eq!(sparse_to_dense_shape(&preset), (104, 1, 1277, 1501));
        // The three CoeffsToSlots factors run at 1381, 1330 and 1279 bits, the
        // conjugation below them, and SlotsToCoeffs after EvalMod.
        let keys = preset.keys_layout();
        assert_eq!(
            key_shapes(keys.rotation_key_layouts()),
            [(208, 7), (260, 5), (416, 3), (780, 1), (728, 1)]
        );
        assert_eq!(key_shapes([&keys.tensor_key]), [(416, 3)]);
    }

    #[test]
    fn n16_d35_k733_p20_s2c_is_composable_and_within_bounds() {
        let preset = n16_d35_k733_p20_s2c().unwrap();

        assert_eq!(preset.plan().pipeline(), BootstrappingPipeline::S2CFirst);
        assert_eq!(preset.plan().eval_mod().eval_mod_type, EvalModType::CosHKEven);
        assert_eq!(preset.plan().eval_mod().consumed_bits(), 464);
        assert_eq!(preset.plan().coeffs_to_slots().consumed_bits(), 150);
        assert_eq!(preset.plan().c2s_guard_bits(), 6);
        assert_eq!(preset.plan().slots_to_coeffs().consumed_bits(), 90);
        assert_eq!((preset.input_k(), preset.output_k(), preset.bootstrap_k()), (138, 733, 1353));
        assert_eq!(preset.log2_precision(), Some(20));
        assert_eq!(
            preset.output_layout().log_budget() - preset.input_layout().log_budget(),
            17 * preset.log_delta()
        );

        assert_layouts_within_bounds(&preset, (208, 7, 224, 1680));
        assert_eq!(sparse_to_dense_shape(&preset), (104, 1, 1249, 1473));
        // The three CoeffsToSlots factors run at 1353, 1303 and 1253 bits, the
        // conjugation and the first EvalMod level below them; SlotsToCoeffs runs
        // on the 138-bit input.
        let keys = preset.keys_layout();
        assert_eq!(
            key_shapes(keys.rotation_key_layouts()),
            [(208, 7), (260, 5), (416, 3), (156, 1), (104, 1)]
        );
        assert_eq!(key_shapes([&keys.tensor_key]), [(416, 3)]);
        assert_eq!(keys.rotation_keys[&-1].gglwe_layout().max_input_k().as_usize(), 1248);
        assert!(keys.tensor_key.gglwe_layout().max_input_k().as_usize() >= 1207);

        // A cap of four limbs keeps the keys of the raised width and narrows the digits of the others.
        let capped = preset.with_dsizes(4, 1).unwrap();
        assert_eq!(
            key_shapes(capped.keys_layout().rotation_key_layouts()),
            [(208, 7), (208, 6), (156, 1), (104, 1)]
        );
        assert_eq!(key_shapes([&capped.keys_layout().tensor_key]), [(208, 6)]);
    }

    #[test]
    fn with_log_n_takes_the_bounds_of_its_degree() {
        const C2S: &[(usize, usize)] = &[(3, 1), (3, 1024), (3, 128), (3, 16), (2, 2)];
        const S2C: &[(usize, usize)] = &[(4, 4), (4, 64), (6, 2048)];
        let wide = n16_d35_k685_p19_s2c_ffr_ci_subring()
            .unwrap()
            .with_log_subring_gap(0)
            .unwrap()
            .with_slots_to_coeffs(&S2C_SCHEDULE)
            .unwrap()
            .with_eval_mod_ring(EvalModRing::Standard)
            .unwrap();
        let Err(err) = wide.with_log_n(15, C2S, S2C) else {
            panic!("the widths of a logN16 preset exceed the logN15 bound");
        };
        assert_eq!(
            err.to_string(),
            format!(
                "rotation key: a digit of 52 bits on a 1120-bit input needs a modulus of 1196 bits, above {}",
                bound(wide.spec.dense_secret(1 << 15))
            )
        );
        // The table has no row at degree 2^11, which schedules of ten layers fill.
        const C2S_11: &[(usize, usize)] = &[(3, 1), (3, 64), (2, 8), (2, 2)];
        const S2C_11: &[(usize, usize)] = &[(3, 4), (3, 32), (4, 512)];
        let err = wide
            .with_log_n(11, C2S_11, S2C_11)
            .expect_err("a dense secret of degree 2^11 validates");
        let (op, source) = security_refusal(&err);
        assert_eq!(op, "with_log_n");
        assert_eq!(
            source,
            &CoreError::SecurityUnsupported {
                target_bits: 128,
                secret: wide.spec.dense_secret(1 << 11),
                reason: "the table has no bound for this secret at this degree",
            }
        );

        let scales = PresetScales {
            log_delta: 28,
            log_msg_ratio: 1,
            c2s_guard_bits: 4,
            c2s_log_delta: 34,
            s2c_log_delta: 16,
            eval_mod_log_delta: 36,
            eval_mod_coeffs_log_delta: 30,
        };
        let narrow = wide
            .with_eval_mod_exponential(14, 15, 4)
            .unwrap()
            .with_scales(scales)
            .unwrap();
        let narrow = narrow.with_output_k(narrow.input_k() + 5 * narrow.log_delta()).unwrap();
        let halved = narrow.with_log_n(15, C2S, S2C).unwrap();
        assert_eq!(halved.n(), 1 << 15);
        assert_eq!(
            (halved.max_dense_modulus(), halved.max_sparse_modulus()),
            (bound(halved.dense_secret()), bound(halved.sparse_secret()))
        );
        assert_eq!(
            (halved.input_k(), halved.output_k(), halved.bootstrap_k()),
            // The N15 schedule has two more paid CoeffsToSlots factors than the N16 preset.
            (
                narrow.input_k(),
                narrow.output_k(),
                narrow.bootstrap_k() + 2 * scales.c2s_log_delta
            )
        );
    }

    #[test]
    fn exponential_eval_mod_lands_on_the_unit_circle() {
        let preset = n16_d35_k733_p20_s2c().unwrap();
        let scales = PresetScales {
            log_msg_ratio: 1,
            ..preset.scales()
        };
        let preset = preset
            .with_scales(scales)
            .unwrap()
            .with_eval_mod_exponential(14, 15, 4)
            .unwrap();
        let eval_mod = preset.plan().eval_mod();
        assert_eq!(eval_mod.eval_mod_type, EvalModType::ExpCmplx);
        assert_eq!(eval_mod.scaling, Some(std::f64::consts::PI));
        assert_eq!(eval_mod.eval_depth(), 8);

        let han_ki = preset.with_eval_mod_polynomial(14, 26, 3).unwrap();
        assert_eq!(han_ki.plan().eval_mod().eval_mod_type, EvalModType::CosHKEven);
        assert_eq!(han_ki.plan().eval_mod().scaling, None);
    }

    #[test]
    fn n16_d35_k685_p19_s2c_ffr_ci_subring_is_composable_and_within_bounds() {
        let preset = n16_d35_k685_p19_s2c_ffr_ci_subring().unwrap();

        assert_eq!(preset.plan().pipeline(), BootstrappingPipeline::S2CFirst);
        assert_eq!(
            preset.plan().eval_mod().eval_mod_type,
            EvalModType::CompactCosScaled([52, 58, 58, 58, 54, 51, 50, 50])
        );
        assert_eq!(preset.plan().eval_mod().eval_depth(), 8);
        assert_eq!(preset.plan().eval_mod().max_ciphertext_products(), 9);
        assert_eq!(preset.plan().eval_mod().consumed_bits(), 431);
        assert_eq!(preset.plan().eval_mod_ring().consumed_bits(), 77);
        assert_eq!(preset.plan().coeffs_to_slots().consumed_bits(), 86);
        assert_eq!(preset.plan().c2s_guard_bits(), 4);
        assert_eq!(preset.plan().slots_to_coeffs().consumed_bits(), 105);
        assert_eq!(preset.plan().input_log_amplify(), 2);
        assert!(preset.plan().grouped_public_fft_raise());
        assert!(preset.plan().s2c_direct());
        assert!(preset.plan().coeffs_to_slots().centered_groups);
        assert_eq!((preset.input_k(), preset.output_k(), preset.bootstrap_k()), (153, 685, 1283));
        assert_eq!(preset.log2_precision(), Some(19));
        assert!(preset.output_layout().log_budget() - preset.input_layout().log_budget() >= 15 * preset.log_delta());
        assert_eq!(preset.output_layout().log_budget() - preset.input_layout().log_budget(), 532);

        // The keys of the raised width, under the dense bound.
        let keys = preset.keys_layout();
        let wide = preset.widest_rotation_key();
        assert_eq!(
            (
                wide.k_digit.as_usize(),
                wide.dnum.as_usize(),
                wide.k_aux.as_usize(),
                wide.k().as_usize()
            ),
            (260, 5, 276, 1576)
        );
        assert!(wide.k_aux >= wide.k_digit);
        // 2 baby keys of factor 1 cover 1283 bits (`(260, 5)`); the other 10 wide keys cover <= 1240 bits (`(416, 3)`).
        assert_eq!(keys.rotation_keys.len(), 12);
        assert_eq!(key_shapes(keys.rotation_key_layouts()), [(260, 5), (416, 3)]);
        assert_eq!(key_shapes([&keys.tensor_key]), [(416, 3)]);
        assert!(keys.tensor_key.gglwe_layout().max_input_k().as_usize() >= 1152);
        // First-factor grouped public-FFT raise: 64 single-digit offset keys ending at bootstrap_k = 1283.
        assert!(keys.grouped_first_factor_batch);
        assert_eq!(preset.plan().first_factor_galois(16).len(), 64);
        let first = keys.first_factor_key.unwrap();
        assert_eq!(
            (first.k_digit.as_usize(), first.dnum.as_usize(), first.k_offset.as_usize()),
            (52, 1, 1231)
        );
        // Three direct weighted-key S2C stages (63 + 63 + 32 rows).
        assert_eq!(keys.direct_s2c_stages.len(), 3);
        let stage_shapes: Vec<_> = keys
            .direct_s2c_stages
            .iter()
            .map(|s| (s.input_limbs, s.key_limbs, s.galois_elements.len()))
            .collect();
        assert_eq!(stage_shapes, [(3, 6, 63), (3, 5, 63), (2, 4, 32)]);
        // Fused CI conversion: 3 degree-2N trace keys + 1 degree-2N return embed key.
        assert!(keys.conversion_keys.is_none());
        let fused = keys.fused_ci_conversion.as_ref().unwrap();
        assert_eq!(
            (key_shapes([&fused.trace_key]), key_shapes([&fused.embed_key])),
            (vec![(416, 3)], vec![(728, 1)])
        );
        assert_eq!(
            (
                fused.trace_key.gglwe_layout().max_input_k().as_usize(),
                fused.embed_key.gglwe_layout().max_input_k().as_usize()
            ),
            (1248, 728)
        );
    }

    /// `(k_digit, dnum, k_offset, k)` of the sparse-to-dense key, whose rows end at the raised width.
    fn sparse_to_dense_shape(preset: &BootstrappingPreset) -> (usize, usize, usize, usize) {
        let key = preset.keys_layout().encapsulation.unwrap().sparse_to_dense.unwrap();
        let gadget = gadget_k(&key);
        assert_eq!(key.k_offset.as_usize() + gadget, preset.bootstrap_k());
        assert!(gadget >= preset.plan().raised_window(preset.spec.log_delta + preset.spec.log_msg_ratio));
        (
            key.k_digit.as_usize(),
            key.dnum.as_usize(),
            key.k_offset.as_usize(),
            key.k().as_usize(),
        )
    }

    /// `(k_digit, dnum)` of each key, widest input first.
    fn key_shapes<'a, K: GGLWEInfos + LWEInfos + 'a>(keys: impl IntoIterator<Item = &'a K>) -> Vec<(usize, usize)> {
        let mut keys: Vec<&K> = keys.into_iter().collect();
        keys.sort_by_key(|key| core::cmp::Reverse(key.gglwe_layout().max_input_k()));
        keys.iter()
            .map(|key| (key.k_digit().as_usize(), key.dnum().as_usize()))
            .collect()
    }

    /// `(k_digit, dnum, k_aux, k)` of the keys used at the raised width, each
    /// guarded by at least a digit under the dense bound, which a cap of their
    /// own digit keeps.
    fn assert_layouts_within_bounds(preset: &BootstrappingPreset, wide: (usize, usize, usize, usize)) {
        let keys = preset.keys_layout();
        let encapsulation = keys.encapsulation.as_ref().unwrap();

        let key = preset.widest_rotation_key();
        assert_eq!(
            (
                key.k_digit.as_usize(),
                key.dnum.as_usize(),
                key.k_aux.as_usize(),
                key.k().as_usize()
            ),
            wide
        );
        assert!(key.k_aux >= key.k_digit);
        // One row under the raised ciphertext, below the modulus of the keys covering the raised width.
        assert!(encapsulation.sparse_to_dense.unwrap().k() <= key.k());
        let capped = preset.with_dsizes(key.dsize().as_usize(), 1).unwrap();
        assert_eq!(capped.widest_rotation_key(), key);
        assert!(
            capped
                .keys_layout()
                .rotation_key_layouts()
                .all(|other| other.dsize() <= key.dsize())
        );

        assert_eq!(encapsulation.dense_to_sparse.dsize().as_usize(), 1);
        assert_eq!(gadget_k(&encapsulation.dense_to_sparse), 52);
        assert_eq!(encapsulation.dense_to_sparse.k_aux.as_usize(), 68);
        assert_eq!(encapsulation.dense_to_sparse.k().as_usize(), 120);
    }

    #[test]
    fn first_factor_on_raise_saves_one_factor_of_width() {
        const SCHEDULE: [(usize, usize); 3] = [(3, 1), (6, 512), (6, 8)];
        // Three factors of CoeffsToSlots, of which the raise takes the first.
        let base = n16_d35_k636_p20_c2s().unwrap();
        let preset = base.with_first_factor_on_raise(&SCHEDULE).unwrap();

        // The factor costs no modulus; the widths the application sees do not move.
        assert_eq!(preset.bootstrap_k() + 51, base.bootstrap_k());
        assert_eq!((preset.input_k(), preset.output_k()), (base.input_k(), base.output_k()));
        let c2s = preset.plan().coeffs_to_slots();
        assert!(c2s.first_factor_on_raise());
        assert_eq!(c2s.consumed_bits(), 2 * 51);
        assert_eq!(c2s.num_evaluated_factors(), 2);

        // One key per diagonal, its rows under a term of three limbs and ending at the
        // working width of the raise, the raised width and its guard.
        let keys = preset.keys_layout();
        let key = keys.first_factor_key.unwrap();
        let work = (preset.bootstrap_k() + FIRST_FACTOR_GUARD_BITS).div_ceil(52) * 52;
        assert_eq!(key.k_offset.as_usize() + 3 * 52, work);
        assert_eq!((key.k_digit.as_usize(), key.dnum.as_usize()), (156, 1));
        assert_eq!(key.k_offset.as_usize() + gadget_k(&key), work);
        assert!(base.keys_layout().first_factor_key.is_none());
        // The first-factor keys switch to the dense secret: no sparse-to-dense key.
        assert!(keys.encapsulation.unwrap().sparse_to_dense.is_none());
        assert!(base.keys_layout().encapsulation.unwrap().sparse_to_dense.is_some());

        // The first paid factor runs at the raised width, where the first factor ran before.
        assert!(preset.widest_rotation_key().gglwe_layout().max_input_k().as_usize() >= preset.bootstrap_k());
        assert!(preset.with_dsizes(4, 1).unwrap().keys_layout().first_factor_key.is_some());
    }

    /// Bytes of the coefficients of a key of layout `key`, 8 per coefficient.
    fn key_bytes<K: GGLWEInfos + LWEInfos>(key: &K) -> usize {
        key.n().as_usize() * key.dnum().as_usize() * key.rank_in().as_usize() * (key.rank_out().as_usize() + 1) * key.size() * 8
    }

    /// Bytes of the coefficients of a direct weighted-key S2C stage, 8 per coefficient.
    fn direct_s2c_bytes(preset: &BootstrappingPreset) -> usize {
        preset
            .keys_layout()
            .direct_s2c_stages
            .iter()
            .map(|stage| stage.galois_elements.len() * stage.n.as_usize() * (stage.rank.as_usize() + 1) * stage.key_limbs * 8)
            .sum()
    }

    /// Bytes of the coefficients of the key set a preset generates, by kind:
    /// rotation keys, tensor key, encapsulation keys, first-factor keys and the
    /// trace and embed keys of EvalMod on the CI ring (standard or fused).
    fn key_set_bytes(preset: &BootstrappingPreset) -> [usize; 5] {
        let (keys, plan, log_n) = (preset.keys_layout(), preset.plan(), preset.log_n());
        let rotations = keys.rotation_keys.values().map(key_bytes).sum();
        let encapsulation = keys.encapsulation.as_ref().map_or(0, |encaps| {
            key_bytes(&encaps.dense_to_sparse) + encaps.sparse_to_dense.as_ref().map_or(0, key_bytes)
        });
        let first_factor = keys
            .first_factor_key
            .as_ref()
            .map_or(0, |key| plan.first_factor_galois(log_n).len() * key_bytes(key));
        let conversion = keys
            .conversion_keys
            .map_or(0, |(trace, embed)| key_bytes(&trace) + key_bytes(&embed))
            + keys
                .fused_ci_conversion
                .as_ref()
                .map_or(0, |fused| 3 * key_bytes(&fused.trace_key) + key_bytes(&fused.embed_key));
        [
            rotations,
            key_bytes(&keys.tensor_key),
            encapsulation,
            first_factor,
            conversion,
        ]
    }

    #[test]
    fn shaped_first_factor_has_distinct_restrictions_but_two_trace_rotations_fix_the_subring() {
        use poulpy_core::layouts::galois_rotation;
        let layout = crate::shaping::ShapingUnit::U32_45.layout(10).unwrap();
        let preset = n16_d20_k763_p22_s2c_ffr_factored_subring(layout).unwrap();
        let plan = preset.plan();
        assert!(!plan.splits_first_factor());
        assert_eq!((plan.log_gap(), plan.log_secret_gap(), plan.log_group_size()), (0, 2, 0));
        assert_eq!(plan.mod_raise().log_gap(), 2);
        assert_eq!(preset.max_sparse_modulus(), 62);
        assert_eq!(preset.sparse_secret().n, 1 << 14);
        assert_eq!(plan.secrets(preset.dense_secret()).sparse, preset.sparse_secret());
        preset.validate_security_128(preset.dense_secret()).unwrap();
        let rotations: Vec<_> = plan
            .first_factor_galois(16)
            .into_iter()
            .map(|p| galois_rotation(p, 1 << 15))
            .collect();
        assert_eq!(rotations, (0..1024).step_by(32).collect::<Vec<_>>());
        let trace: Vec<_> = plan
            .coeffs_to_slots()
            .trace_levels(16)
            .unwrap()
            .map(|level| 1usize << (level - 1))
            .collect();
        assert_eq!(trace, [1024, 2048, 4096]);
        let original = preset.with_log_subring_gap(0).unwrap();
        let base = original.plan();
        assert_eq!(base.coeffs_to_slots().trace_levels(16), Some(11..16));
        assert_eq!(
            plan.slots_to_coeffs().trace_levels(16),
            base.slots_to_coeffs().trace_levels(16)
        );
        assert_eq!(plan.first_factor_galois(16), base.first_factor_galois(16));
        assert_eq!(plan.consumed_bits(), base.consumed_bits());
        assert_eq!(original.keys_layout().rotation_keys.len(), 81);
        assert_eq!(key_set_bytes(&original).iter().sum::<usize>() >> 20, 4986);
        assert_eq!(key_set_bytes(&preset).iter().sum::<usize>() >> 20, 4834);
        let widths = plan.key_widths(16, preset.bootstrap_k(), preset.input_k(), preset.log_delta());
        let rotation = |r| crate::galois_element(r, 2 * preset.n() as i64);
        assert!(!widths.rotation_keys.contains_key(&rotation(8192)));
        // Packing still uses the half rotation after EvalMod.
        assert_eq!(widths.rotation_keys[&rotation(16384)], 779);
        assert!(preset.with_log_subring_gap(3).is_err());
        assert!(preset.with_log_subring_gap(usize::MAX).is_err());
        assert!(plan.clone().with_log_gap(1).is_err());
        assert!(
            original
                .keys_layout()
                .validate_security_128(plan.secrets(preset.dense_secret()))
                .is_err()
        );
    }

    #[test]
    fn replicated_projection_is_limited_by_the_trace_and_the_inbound_key() {
        let layout = crate::shaping::ShapingUnit::U32_45.layout(6).unwrap();
        let factored = n16_d20_k763_p22_s2c_ffr_factored_subring(layout).unwrap();
        let half = factored.with_log_subring_gap(1).unwrap();
        assert_eq!(half.plan().coeffs_to_slots().trace_levels(16), Some(7..15));
        assert_eq!(half.plan().mod_raise().log_gap(), 1);
        assert_eq!(half.max_sparse_modulus(), 128);
        assert_eq!(half.keys_layout().encapsulation.unwrap().dense_to_sparse.k().as_usize(), 120);
        for dense in [n14_d20_k109_p22_s2c(layout).unwrap(), n15_d20_k389_p21_s2c(layout).unwrap()] {
            assert!(dense.with_log_subring_gap(1).is_err());
        }
        let smaller = |log_n, log_secret_gap| {
            build(
                "factored",
                PresetSpec {
                    log_n,
                    log_secret_gap,
                    output_k: 389,
                    derived: true,
                    ..factored.spec
                },
            )
        };
        let n15 = smaller(15, 1).unwrap();
        n15.validate_security_128(n15.dense_secret()).unwrap();
        assert_eq!(n15.max_sparse_modulus(), 62);
        assert!(smaller(15, 2).is_err());
        assert_eq!(bound(SecretDescription::new(1 << 13, Distribution::TernaryFixed(32))), 31);
        // Both trace levels of a maximal R=4 batch can be projected, leaving an empty trace.
        let full = crate::shaping::ShapingUnit::U8_40.layout(13).unwrap();
        let plan = n16_d20_k763_p22_s2c_ffr_factored_subring(full).unwrap();
        assert_eq!(plan.plan().coeffs_to_slots().trace_levels(16), Some(14..14));
        assert!(plan.plan().clone().with_log_subring_gap(3).is_err());
    }

    #[test]
    fn full_slots_group_switches_only_on_the_ephemeral_subring() {
        let grouped = n16_d35_k685_p19_s2c_ffr_ci_subring().unwrap();
        let base = grouped.with_log_subring_gap(0).unwrap();
        assert_eq!(grouped.base2k(), 52);
        assert!(grouped.plan().grouped_public_fft_raise());
        assert!(!grouped.plan().splits_first_factor());
        assert!(grouped.with_power_of_two_keys().unwrap().plan().grouped_public_fft_raise());
        assert!(!base.plan().grouped_public_fft_raise());
        assert!(!base.plan().splits_first_factor());
        let plan = grouped.plan();
        assert_eq!((plan.log_gap(), plan.log_secret_gap()), (0, 2));
        assert_eq!(plan.coeffs_to_slots().log_slots(), 15);
        assert_eq!(plan.slots_to_coeffs().log_slots(), 15);
        assert_eq!(
            (grouped.input_k(), grouped.output_k(), grouped.bootstrap_k()),
            (153, 685, 1283)
        );
        assert_eq!(grouped.dense_secret(), base.dense_secret());
        assert_eq!(
            grouped.sparse_secret(),
            SecretDescription::new(1 << 14, Distribution::TernaryFixed(32))
        );
        assert_eq!((grouped.max_dense_modulus(), grouped.max_sparse_modulus()), (1707, 62));
        let all = base.plan().first_factor_galois(16);
        let reps = plan.first_factor_galois(16);
        assert_eq!(all.len(), 256);
        assert_eq!(reps.len(), 64);
        assert_eq!(reps, all[..64]);
        for (i, &p) in all.iter().enumerate() {
            assert_eq!(p.rem_euclid(1 << 15), reps[i % reps.len()].rem_euclid(1 << 15));
        }
        let inbound = grouped.keys_layout().encapsulation.unwrap().dense_to_sparse;
        assert_eq!(
            (inbound.k_digit.as_usize(), inbound.dnum.as_usize(), inbound.k_aux.as_usize()),
            (6, 8, 14)
        );
        let short = grouped
            .with_first_factor_on_raise(&[(3, 1), (3, 2048), (3, 256), (3, 32), (3, 4)])
            .unwrap();
        assert_eq!(short.bootstrap_k(), 1283 + 2 * 43);
        assert_eq!(short.plan().first_factor_galois(16).len(), 2);
        let previous = short.with_log_subring_gap(0).unwrap();
        assert_eq!(previous.plan().first_factor_galois(16).len(), 8);
        assert!(key_set_bytes(&grouped).iter().sum::<usize>() < key_set_bytes(&base).iter().sum::<usize>());
    }

    #[test]
    fn split_raise_is_an_explicit_choice_at_fixed_scales() {
        let split = n16_d35_k685_p19_s2c_ffr_ci_subring()
            .unwrap()
            .with_first_factor_on_raise(&[(5, 1), (3, 256), (3, 32), (4, 4)])
            .unwrap()
            .with_split_first_factor(true)
            .unwrap();
        assert!(split.plan().splits_first_factor());
        assert!(!split.plan().grouped_public_fft_raise());
        let merged = split.with_split_first_factor(false).unwrap();
        assert!(!merged.plan().splits_first_factor());
        assert!(!merged.plan().grouped_public_fft_raise());
        assert_eq!(merged.bootstrap_k(), split.bootstrap_k());
        assert_eq!(merged.plan().first_factor_galois(16), split.plan().first_factor_galois(16));
        assert_eq!(merged.keys_layout().first_factor_key.unwrap().k_digit.as_usize(), 156);
        let again = merged.with_split_first_factor(true).unwrap();
        assert!(again.plan().splits_first_factor());
        assert_eq!(again.keys_layout().first_factor_key, split.keys_layout().first_factor_key);
        for gap in [0, 5] {
            let err = merged
                .plan()
                .clone()
                .with_log_subring_gap(gap)
                .unwrap()
                .with_split_first_factor(true)
                .unwrap_err();
            assert!(
                matches!(err.downcast_ref::<CKKSCompositionError>(), Some(CKKSCompositionError::InvalidPlan {plan: "BootstrappingPlan", reason}) if reason.contains("split raise"))
            );
            assert!(split.plan().clone().with_log_subring_gap(gap).is_err());
        }
    }

    #[test]
    fn split_raise_falls_back_when_the_first_factor_scaling_changes() {
        let preset = n16_d35_k685_p19_s2c_ffr_ci_subring()
            .unwrap()
            .with_first_factor_on_raise(&[(5, 1), (3, 256), (3, 32), (4, 4)])
            .unwrap()
            .with_split_first_factor(true)
            .unwrap();
        let depths = |p: &BootstrappingPreset| p.plan().c2s_for_compilation().schedule().depths();
        assert_eq!(depths(&preset), [2, 3, 3, 3, 4]);
        let mut scales = preset.scales();
        scales.c2s_log_delta = 47;
        // The Han–Ki fit drops the gain of the compact cosine from the scaling, even at the same interval.
        for merged in [
            preset.with_scales(scales).unwrap(),
            preset.with_eval_mod_polynomial(8, 30, 3).unwrap(),
            preset.with_eval_mod_polynomial(16, 30, 3).unwrap(),
        ] {
            assert_eq!(depths(&merged), [5, 3, 3, 4]);
            assert_eq!(merged.plan().first_factor_galois(16).len(), 8);
            assert_eq!(merged.log2_precision(), None);
        }
    }

    /// The compact cosine takes one message ratio and one coefficient scale, and a preset re-derived with another
    /// polynomial takes the coefficients of the Han–Ki presets, then any scales.
    #[test]
    fn compact_cosine_keeps_its_parameters_to_itself() {
        let preset = n16_d35_k685_p19_s2c_ffr_ci_subring().unwrap();
        let scales = preset.scales();
        for refused in [
            PresetScales {
                log_msg_ratio: 12,
                ..scales
            },
            PresetScales {
                eval_mod_coeffs_log_delta: 42,
                ..scales
            },
        ] {
            let err = preset.with_scales(refused).unwrap_err().to_string();
            assert!(err.starts_with("CompactCos takes K = 16"), "{err}");
        }
        let kept = PresetScales {
            eval_mod_log_delta: 60,
            ..scales
        };
        let kept = preset.with_scales(kept).unwrap();
        assert_eq!(kept.plan().eval_mod().eval_mod_type, EvalModType::CompactCos);

        let han_ki = *n16_d35_k733_p20_s2c().unwrap().plan().eval_mod();
        let refitted = preset.with_eval_mod_polynomial(16, 30, 3).unwrap();
        assert_eq!(*refitted.plan().eval_mod(), han_ki);
        let narrower = PresetScales {
            log_msg_ratio: 12,
            ..refitted.scales()
        };
        assert_eq!(refitted.with_scales(narrower).unwrap().log_msg_ratio(), 12);
        let exponential = preset
            .with_log_subring_gap(0)
            .and_then(|preset| preset.with_eval_mod_ring(EvalModRing::Standard))
            .and_then(|preset| preset.with_eval_mod_exponential(16, 30, 3))
            .unwrap();
        assert_eq!(exponential.plan().eval_mod().coeffs_meta, han_ki.coeffs_meta);
    }

    #[test]
    fn grouped_raise_checks_the_inbound_key_at_the_smaller_degree() {
        let grouped = n16_d35_k685_p19_s2c_ffr_ci_subring().unwrap();
        let secrets = grouped.plan().secrets(grouped.dense_secret());
        assert_eq!(secrets.sparse, grouped.sparse_secret());
        grouped.validate_security_128(secrets.dense).unwrap();
        let mut keys = grouped.keys_layout().clone();
        let base = grouped.with_log_subring_gap(0).unwrap();
        for log_q in [63, 120] {
            let inbound = &mut keys.encapsulation.as_mut().unwrap().dense_to_sparse;
            if log_q == 63 {
                inbound.k_aux.0 += 1;
            } else {
                *inbound = base.keys_layout().encapsulation.unwrap().dense_to_sparse;
            }
            assert_eq!(
                keys.validate_security_128(secrets),
                Err(CoreError::SecurityBoundExceeded {
                    target_bits: 128,
                    secret: secrets.sparse,
                    what: "dense-to-sparse key".into(),
                    log_q,
                    max_log_q: 62,
                })
            );
        }
        assert!(base.with_log_subring_gap(3).is_err());
        assert!(base.with_log_subring_gap(usize::MAX).is_err());
        assert!(grouped.with_dsizes(4, 2).is_err());
        assert!(grouped.with_first_factor_on_raise(&[(1, 1), (7, 128), (7, 1)]).is_err());
        let ordinary = n16_d35_k636_p20_c2s().unwrap();
        assert!(ordinary.with_log_subring_gap(1).is_err());
        let c2s = ordinary
            .with_first_factor_on_raise(&[(5, 1), (5, 256), (5, 8)])
            .unwrap()
            .with_log_subring_gap(2)
            .unwrap();
        let inbound = c2s.keys_layout().encapsulation.unwrap().dense_to_sparse;
        assert_eq!(
            (inbound.k_digit.as_usize(), inbound.dnum.as_usize(), inbound.k_aux.as_usize()),
            (14, 3, 20)
        );
        assert_eq!(c2s.plan().first_factor_galois(16).len(), 8);
        c2s.validate_security_128(c2s.dense_secret()).unwrap();
        let n15 = n15_d35_k180_p18_c2s()
            .unwrap()
            .with_first_factor_on_raise(&[(7, 1), (7, 16)])
            .unwrap();
        assert!(n15.with_log_subring_gap(2).is_err());
        let n15 = n15.with_log_subring_gap(1).unwrap();
        assert_eq!(n15.sparse_secret(), secrets.sparse);
        assert_eq!(n15.plan().first_factor_galois(15).len(), 64);
        n15.validate_security_128(n15.dense_secret()).unwrap();
    }

    #[test]
    fn first_factor_on_raise_trades_key_size_for_width() {
        let mib = |bytes: usize| {
            assert!(bytes.is_multiple_of(1 << 20));
            bytes >> 20
        };
        let base = n16_d35_k636_p20_c2s().unwrap();
        let preset = base.with_first_factor_on_raise(&[(3, 1), (6, 512), (6, 8)]).unwrap();
        assert_eq!(preset.bootstrap_k() + 51, base.bootstrap_k());
        assert_eq!((preset.input_k(), preset.output_k()), (base.input_k(), base.output_k()));
        // 51 rotation keys, the tensor key and the encapsulation keys: 7380 MiB.
        assert_eq!(key_set_bytes(&base).map(mib), [7249, 99, 32, 0, 0]);
        // The two remaining factors of six layers take 60 rotation keys, and the eight
        // diagonals of the first one a key of 30 MiB each in place of the
        // sparse-to-dense key of 29: 7388 MiB.
        assert_eq!(key_set_bytes(&preset).map(mib), [7046, 99, 3, 240, 0]);
    }

    #[test]
    fn a_gap_below_the_sparse_bound_of_its_keys_is_refused() {
        const C2S: &[(usize, usize)] = &[(3, 1), (3, 256), (2, 32), (2, 8), (2, 2)];
        const S2C: &[(usize, usize)] = &[(3, 4), (3, 32), (6, 2048)];
        // The sparse secret of degree 2^13 is bounded below the 48-bit input of the dense-to-sparse key, which no
        // digit fits. The shaping refuses it before the validation sees a key.
        let preset = n16_d35_k733_p20_s2c().unwrap();
        let Err(err) = preset.with_log_gap(3, C2S, S2C) else {
            panic!("the dense-to-sparse key fits the bound of degree 2^13");
        };
        assert_eq!(
            err.to_string(),
            format!(
                "dense-to-sparse key: a digit of 52 bits on a 48-bit input needs a modulus of 104 bits, above {}",
                bound(preset.spec.sparse_secret(1 << 13))
            )
        );
    }

    #[test]
    fn a_gap_to_a_degree_without_bounds_is_refused_by_the_validation() {
        const C2S: &[(usize, usize)] = &[(3, 1), (3, 64), (2, 8), (2, 2)];
        const S2C: &[(usize, usize)] = &[(3, 4), (3, 32), (4, 512)];
        // The table has no row at degree 2^11, where a gap of 5 puts the sparse secret.
        let preset = n16_d35_k733_p20_s2c().unwrap();
        let Err(err) = preset.with_log_gap(5, C2S, S2C) else {
            panic!("a sparse secret of degree 2^11 validates");
        };
        let (op, source) = security_refusal(&err);
        assert_eq!(op, "with_log_gap");
        assert_eq!(
            source,
            &CoreError::SecurityUnsupported {
                target_bits: 128,
                secret: preset.spec.sparse_secret(1 << 11),
                reason: "the table has no bound for this secret at this degree",
            }
        );
    }

    #[test]
    fn fold_keys_are_checked_under_the_secret_of_their_samples() {
        // Inputs of degree 2^14 folded into the logN16 C2S-first preset: the outbound key covers the
        // 636-bit output under the input secret, bounded below it at that degree.
        let preset = n16_d35_k636_p20_c2s().unwrap();
        let key = |n: u32, dnum: u32| GGLWELayout {
            n: Degree(n),
            base2k: Base2K(52),
            dnum: Dnum(dnum),
            k_aux: TorusPrecision(52 + 16),
            rank_in: Rank(1),
            rank_out: Rank(1),
            k_digit: TorusPrecision(52),
            k_offset: TorusPrecision(0),
            stride: 1,
        };
        let input = preset.spec.dense_secret(1 << 14);
        let bootstrap = preset.dense_secret();
        let mut fold = CKKSFoldKeysLayout {
            ring_switch: Some(RingSwitchKeys {
                inbound: key(1 << 16, 2),
                outbound: key(1 << 16, 13),
            }),
            automorphism: Some(key(1 << 14, 2)),
        };
        let secrets = FoldSecrets { input, bootstrap };
        assert_eq!(
            fold.validate_security_128(secrets),
            Err(CoreError::SecurityBoundExceeded {
                target_bits: 128,
                secret: input,
                what: "outbound ring-switch key".into(),
                log_q: 13 * 52 + 68,
                max_log_q: bound(input),
            })
        );
        // Under that bound, every key validates.
        fold.ring_switch.as_mut().unwrap().outbound = key(1 << 16, 6);
        assert_eq!(fold.validate_security_128(secrets), Ok(()));
    }

    /// The `op` and source of the [`CKKSCompositionError::SecurityLevelNotMet`] `err` holds.
    fn security_refusal(err: &anyhow::Error) -> (&'static str, &CoreError) {
        match err.downcast_ref::<CKKSCompositionError>() {
            Some(CKKSCompositionError::SecurityLevelNotMet { op, source }) => (op, source),
            _ => panic!("expected a security refusal, got {err:#}"),
        }
    }

    #[test]
    fn presets_validate_the_raised_ciphertext_and_every_key() {
        let layout = crate::shaping::ShapingUnit::U32_45.layout(4).unwrap();
        let replicated = [
            n14_d20_k109_p22_s2c,
            n15_d20_k389_p21_s2c,
            n16_d20_k763_p22_s2c_ffr_factored_subring,
        ]
        .map(|build| build(layout).unwrap());
        for preset in all().unwrap().into_iter().chain(replicated) {
            assert_eq!(
                (preset.dense_secret_hamming_weight(), preset.sparse_secret_hamming_weight()),
                (1024, 32)
            );
            let dense = preset.dense_secret();
            assert_eq!(preset.validate_security_128(dense), Ok(()));
            // Every key is listed: the rotation keys and one tensor key, with the encapsulation of every preset.
            let moduli = preset.moduli(&dense);
            assert_eq!(moduli[0].log_q, preset.bootstrap_k());
            let keys = preset.keys_layout();
            assert_eq!(
                moduli.iter().filter(|m| m.what == "rotation key").count(),
                keys.rotation_key_layouts().count()
            );
            assert!(
                moduli
                    .iter()
                    .any(|m| m.what == "dense-to-sparse key" && m.secret == preset.sparse_secret())
            );
        }
        // With a gap, the sparse secret lives on the subring.
        const C2S: &[(usize, usize)] = &[(3, 1), (3, 1024), (3, 128), (3, 16), (2, 2)];
        const S2C: &[(usize, usize)] = &[(4, 4), (4, 64), (6, 2048)];
        let preset = n16_d35_k733_p20_s2c().unwrap();
        let gapped = preset.with_log_gap(1, C2S, S2C).unwrap();
        assert_eq!(
            gapped.plan().secrets(gapped.dense_secret()).sparse,
            preset.spec.sparse_secret(1 << 15)
        );
        assert_eq!(gapped.validate_security_128(gapped.dense_secret()), Ok(()));
        let secrets = gapped.plan().secrets(gapped.dense_secret());
        let mut keys = gapped.keys_layout().clone();
        let inbound = &mut keys.encapsulation.as_mut().unwrap().dense_to_sparse;
        let limit = gapped.max_sparse_modulus();
        inbound.k_aux.0 += (limit + 1 - inbound.k().as_usize()) as u32;
        assert_eq!(
            keys.validate_security_128(secrets),
            Err(CoreError::SecurityBoundExceeded {
                target_bits: 128,
                secret: secrets.sparse,
                what: "dense-to-sparse key".into(),
                log_q: limit + 1,
                max_log_q: limit,
            })
        );
    }

    #[test]
    fn a_key_one_bit_over_its_bound_or_an_unbounded_secret_is_refused() {
        let preset = n15_d35_k180_p18_c2s().unwrap();
        let secrets = preset.plan().secrets(preset.dense_secret());
        let mut keys = preset.keys_layout().clone();
        // Widen the widest rotation key's guard to one bit past the dense bound.
        let wide = *preset.widest_rotation_key();
        let over = preset.max_dense_modulus() + 1 - wide.k().as_usize();
        for key in keys.rotation_keys.values_mut().filter(|key| **key == wide) {
            key.k_aux = TorusPrecision(wide.k_aux.0 + over as u32);
        }
        assert_eq!(
            keys.validate_security_128(secrets),
            Err(CoreError::SecurityBoundExceeded {
                target_bits: 128,
                secret: secrets.dense,
                what: "rotation key".into(),
                log_q: preset.max_dense_modulus() + 1,
                max_log_q: preset.max_dense_modulus(),
            })
        );
        // A dense secret the table has no cell for, such as a structured one, validates nothing.
        let block = SecretDescription::new(preset.n(), Distribution::BinaryBlock(8));
        assert_eq!(
            preset.validate_security_128(block),
            Err(CoreError::SecurityUnsupported {
                target_bits: 128,
                secret: block,
                reason: "the table has no secret of this distribution",
            })
        );
        // A dense secret of weight 192 at 2^16 is bounded below the keys of the logN16 presets.
        let preset = n16_d35_k636_p20_c2s().unwrap();
        let light = SecretDescription::new(preset.n(), Distribution::TernaryFixed(192));
        assert!(matches!(
            preset.validate_security_128(light),
            Err(CoreError::SecurityBoundExceeded { max_log_q, .. }) if max_log_q == bound(light)
        ));
    }

    #[test]
    fn a_circuit_trims_n16_d35_k685_p19_s2c_ffr_ci_subring_to_what_it_spends() {
        // The extra headroom brings the switch to 68 bits. Use a larger secret subring.
        assert!(
            n16_d35_k685_p19_s2c_ffr_ci_subring()
                .unwrap()
                .with_input_headroom(20)
                .is_err()
        );
        let preset = n16_d35_k685_p19_s2c_ffr_ci_subring()
            .unwrap()
            .with_slots_to_coeffs(&S2C_SCHEDULE)
            .unwrap()
            .with_log_subring_gap(1)
            .unwrap()
            .with_input_headroom(20)
            .unwrap()
            .with_output_k(467)
            .unwrap();
        // Three factors of 35 bits below the input, 20 for the circuit, 48 at the raise.
        assert_eq!((preset.input_k(), preset.output_k(), preset.bootstrap_k()), (173, 467, 1065));
        // Every rotation key fits in at most three digits, and giant keys in two.
        let keys = preset.keys_layout();
        assert!(keys.rotation_keys.values().all(|key| key.dnum.as_usize() <= 3));
        assert!(keys.rotation_keys.values().any(|key| key.dnum.as_usize() == 2));
        let Err(err) = n16_d35_k636_p20_c2s().unwrap().with_input_headroom(20) else {
            panic!("a C2S-first preset takes no headroom");
        };
        assert_eq!(
            err.to_string(),
            "only an S2C-first bootstrap runs a circuit between SlotsToCoeffs and the raise"
        );
        // Two paid C2S factors of 34 bits instead of 43, then one squaring (30 bits vs CompactCosScaled).
        let scales = PresetScales {
            c2s_log_delta: 34,
            ..preset.scales()
        };
        let narrower = preset.with_scales(scales).unwrap();
        assert_eq!(narrower.bootstrap_k(), 1065 - 2 * 9);
        let shallower = narrower.with_eval_mod_polynomial(14, 26, 2).unwrap();
        assert_eq!(shallower.bootstrap_k(), narrower.bootstrap_k() - 431 + 7 * 58);
    }

    #[test]
    fn n16_d35_k685_p19_s2c_ffr_ci_subring_runs_eval_mod_on_the_ci_ring() {
        let preset = n16_d35_k685_p19_s2c_ffr_ci_subring().unwrap();
        assert_eq!((preset.input_k(), preset.output_k(), preset.bootstrap_k()), (153, 685, 1283));
        assert_eq!(preset.plan().eval_mod_ring().consumed_bits(), 77);
        // The tensor key is of the CI ring of degree N, the fused conversion keys of degree 2N.
        let keys = preset.keys_layout();
        let fused = keys.fused_ci_conversion.as_ref().unwrap();
        assert_eq!(
            (
                keys.tensor_key.n.as_usize(),
                fused.trace_key.n.as_usize(),
                fused.embed_key.n.as_usize()
            ),
            (1 << 16, 1 << 17, 1 << 17)
        );
    }

    #[test]
    fn folding_u_narrows_n16_d35_k685_p19_s2c_ffr_ci_subring() {
        let preset = n16_d35_k685_p19_s2c_ffr_ci_subring().unwrap();
        let folded = preset
            .with_eval_mod_ring(EvalModRing::ConjugateInvariant {
                pre: CIConversion::Folded,
                post: CIConversion::Product { log_delta: 38 },
            })
            .unwrap();
        // Replacing the 45-bit fused butterfly pre-conversion with `Folded` and a 38-bit post saves 39 bits.
        assert_eq!((folded.input_k(), folded.output_k(), folded.bootstrap_k()), (153, 685, 1244));
        assert_eq!(folded.plan().eval_mod_ring().consumed_bits(), 38);
        assert!(folded.keys_layout().conversion_keys.is_some());
        assert!(folded.keys_layout().fused_ci_conversion.is_none());
        assert!(key_set_bytes(&folded)[4] < key_set_bytes(&preset)[4]);
    }

    #[test]
    fn power_of_two_keys_reduce_the_rotation_keys_of_n16_d35_k685_p19_s2c_ffr_ci_subring() {
        let preset = n16_d35_k685_p19_s2c_ffr_ci_subring().unwrap();
        let powers = preset.with_power_of_two_keys().unwrap();
        let count = |p: &BootstrappingPreset| p.plan().galois_elements(p.log_n(), 2 * p.n() as i64).len();
        // Direct S2C drops off under power-of-two keys (so S2C shares the 19 power-of-two keys with C2S),
        // while keeping every width, grouped public-FFT raise, fused CI conversion, and CompactCosScaled intact.
        assert_eq!((count(&preset), count(&powers)), (12, 19));
        assert!(!powers.plan().s2c_direct());
        assert!(!powers.plan().coeffs_to_slots().centered_groups);
        assert!(powers.plan().grouped_public_fft_raise());
        assert!(powers.keys_layout().fused_ci_conversion.is_some());
        assert_eq!((powers.input_k(), powers.output_k(), powers.bootstrap_k()), (153, 685, 1283));
        powers.validate_security_128(powers.dense_secret()).unwrap();
    }

    #[test]
    fn n16_d35_k685_p19_s2c_ffr_ci_subring_has_a_smaller_key_set() {
        let mib = |bytes: usize| {
            assert!(bytes.is_multiple_of(1 << 20));
            bytes >> 20
        };
        // Rotation keys with conjugation, the tensor key and the encapsulation keys: 7092 MiB.
        assert_eq!(key_set_bytes(&n16_d35_k733_p20_s2c().unwrap()).map(mib), [6961, 99, 32, 0, 0]);
        // 12 wide rotation keys, CI tensor key, dense-to-sparse key, 64 single-digit grouped raise keys,
        // 3 fused trace + 1 return embed key, plus 3 direct S2C stages (821 MiB).
        let preset = n16_d35_k685_p19_s2c_ffr_ci_subring().unwrap();
        let parts = key_set_bytes(&preset).map(mib);
        let s2c_mib = mib(direct_s2c_bytes(&preset));
        assert_eq!(parts, [1300, 99, 16, 1664, 652]);
        assert_eq!(s2c_mib, 821);
        let total_raw_mib: usize = parts.iter().sum::<usize>() + s2c_mib;
        // Total prepared NTT4x30 keys (~2x raw i64) stay well below 11 GiB (even with an application tensor key).
        assert_eq!(total_raw_mib, 4552);
        assert!(total_raw_mib < key_set_bytes(&n16_d35_k733_p20_s2c().unwrap()).iter().sum::<usize>() >> 20);
        // Comparing against a standard non-grouped five-factor schedule without direct S2C.
        let without = build(
            "test",
            PresetSpec {
                log_secret_gap: 0,
                c2s_schedule: &[(3, 8), (3, 2048), (3, 256), (3, 32), (3, 4)],
                c2s_first_factor_on_raise: false,
                grouped_public_fft_raise: false,
                c2s_centered_groups: false,
                s2c_direct: false,
                split_first_factor: false,
                power_of_two_keys: false,
                eval_mod_ring: EvalModRing::ConjugateInvariant {
                    pre: CIConversion::Product { log_delta: 45 },
                    post: CIConversion::Product { log_delta: 32 },
                },
                ..preset.spec
            },
        )
        .unwrap();
        assert!(total_raw_mib < (key_set_bytes(&without).iter().sum::<usize>() >> 20));
    }

    #[test]
    fn n16_d35_k685_p19_s2c_ffr_ci_subring_rederivations_fallback_cleanly() {
        let preset = n16_d35_k685_p19_s2c_ffr_ci_subring().unwrap();
        // with_power_of_two_keys
        let pow2 = preset.with_power_of_two_keys().unwrap();
        pow2.validate_security_128(pow2.dense_secret()).unwrap();
        // with_scales (changing eval_mod_log_delta falls back from CompactCosScaled to CompactCos)
        let mut scales = preset.scales();
        scales.eval_mod_log_delta = 58;
        let rescaled = preset.with_scales(scales).unwrap();
        assert_eq!(rescaled.plan().eval_mod().eval_mod_type, EvalModType::CompactCos);
        rescaled.validate_security_128(rescaled.dense_secret()).unwrap();
        // with_eval_mod_polynomial
        let poly = preset.with_eval_mod_polynomial(16, 30, 3).unwrap();
        assert_eq!(poly.plan().eval_mod().eval_mod_type, EvalModType::CosHKEven);
        poly.validate_security_128(poly.dense_secret()).unwrap();
        // with_output_k
        let narrow = preset.with_output_k(545).unwrap();
        assert_eq!(narrow.output_k(), 545);
        assert!(narrow.plan().grouped_public_fft_raise());
        assert!(narrow.plan().s2c_direct());
        narrow.validate_security_128(narrow.dense_secret()).unwrap();
        // with_log_subring_gap(0) and (1)
        let gap0 = preset.with_log_subring_gap(0).unwrap();
        assert!(!gap0.plan().grouped_public_fft_raise());
        gap0.validate_security_128(gap0.dense_secret()).unwrap();
        let gap1 = preset.with_log_subring_gap(1).unwrap();
        assert!(gap1.plan().grouped_public_fft_raise());
        gap1.validate_security_128(gap1.dense_secret()).unwrap();
        // with_split_first_factor(true) and (false)
        let split = preset.with_split_first_factor(true).unwrap();
        assert!(split.plan().splits_first_factor());
        assert!(!split.plan().grouped_public_fft_raise());
        split.validate_security_128(split.dense_secret()).unwrap();
        let unsplit = split.with_split_first_factor(false).unwrap();
        assert!(!unsplit.plan().splits_first_factor());
        unsplit.validate_security_128(unsplit.dense_secret()).unwrap();
        // with_base2k(18) drops grouped_public_fft_raise (raised_small = 52 > 18) while remaining valid
        let b18 = preset.with_base2k(18).unwrap();
        assert_eq!(b18.base2k(), 18);
        assert!(!b18.plan().grouped_public_fft_raise());
        b18.validate_security_128(b18.dense_secret()).unwrap();
        // with_eval_mod_ring(Standard) resets input_log_amplify cleanly
        let std_ring = preset.with_eval_mod_ring(EvalModRing::Standard).unwrap();
        assert_eq!(std_ring.plan().input_log_amplify(), 0);
        std_ring.validate_security_128(std_ring.dense_secret()).unwrap();
    }

    #[test]
    fn all_lists_every_preset_once() {
        let names: Vec<&str> = all().unwrap().iter().map(|p| p.name().unwrap()).collect();
        assert_eq!(
            names,
            [
                "n16_d35_k636_p20_c2s",
                "n16_d35_k733_p20_s2c",
                "n15_d35_k180_p18_c2s",
                "n16_d35_k685_p19_s2c_ffr_ci_subring",
            ]
        );
    }

    #[test]
    fn rederived_key_shape_keeps_widths_and_revalidates() {
        for (preset, fft_dsize) in [
            (n16_d35_k636_p20_c2s().unwrap(), 7),
            (n16_d35_k733_p20_s2c().unwrap(), 7),
            (n15_d35_k180_p18_c2s().unwrap(), 2),
        ] {
            let widths = (preset.input_k(), preset.output_k(), preset.bootstrap_k());

            let fft = preset.with_base2k(18).unwrap().with_dsizes(fft_dsize, 1).unwrap();
            assert_eq!((fft.input_k(), fft.output_k(), fft.bootstrap_k()), widths);
            assert_eq!(
                (fft.base2k(), fft.key_dsize(), fft.dense_to_sparse_dsize()),
                (18, fft_dsize, 1)
            );
            assert_eq!(fft.bootstrap_layout().glwe_layout.base2k.as_usize(), 18);
            let (keys, wide) = (fft.keys_layout(), fft.widest_rotation_key());
            assert_eq!(wide.dnum.as_usize(), preset.bootstrap_k().div_ceil(fft_dsize * 18));
            // A digit and `log_n` bits of guard, or what the bound leaves.
            let gadget = wide.dnum.as_usize() * fft_dsize * 18;
            assert_eq!(
                wide.k_aux.as_usize(),
                (fft_dsize * 18 + preset.log_n()).min(fft.max_dense_modulus() - gadget)
            );

            let small_key = &keys.encapsulation.as_ref().unwrap().dense_to_sparse;
            assert_eq!(
                small_key.k().as_usize(),
                preset.log_modulus().div_ceil(18) * 18 + 18 + preset.log_n()
            );

            // A cap at the widest digit changes no key, and an oversized dense-to-sparse digit is rejected.
            let widest = preset
                .keys_layout()
                .rotation_key_layouts()
                .map(|key| key.dsize().as_usize())
                .max();
            let uncapped = preset.with_dsizes(widest.unwrap(), 1).unwrap();
            assert!(
                uncapped
                    .keys_layout()
                    .rotation_key_layouts()
                    .eq(preset.keys_layout().rotation_key_layouts())
            );
            assert!(preset.with_dsizes(1, 7).is_err());
        }
    }
}
