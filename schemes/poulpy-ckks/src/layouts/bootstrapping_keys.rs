//! Evaluation keys for CKKS bootstrapping.
//!
//! The bootstrapping pipelines consume four kinds of key material:
//!
//! - **rotation (automorphism) keys** for the two homomorphic DFTs — the union
//!   of the Galois elements of `CoeffsToSlots` (incl. the optional high-precision
//!   bypass) and `SlotsToCoeffs`;
//! - a **conjugation key** (Galois element `−1`) for the split `CoeffsToSlots`;
//! - a **tensor (relinearization) key** for EvalMod's `ct×ct` squaring, on the ring
//!   the plan runs EvalMod on;
//! - optionally, one **first-factor key** per distinct rotation of the raise secret in the first
//!   `CoeffsToSlots` factor, when the plan leaves that factor to the modulus
//!   raise ([`DFTPlan::with_first_factor_on_raise`](crate::layouts::DFTPlan::with_first_factor_on_raise));
//! - optionally, the **sparse-secret encapsulation** key-switching keys
//!   (`denseToSparse`, `sparseToDense`; <https://eprint.iacr.org/2022/024>),
//!   whose sparse ephemeral secret is sampled by
//!   [`BootstrappingContextPrepared::generate_keys`] and may be retained by capture.
//! - with EvalMod on the conjugate-invariant ring, the **trace** and **embedding**
//!   keys there and back.
//!
//! ## Unprepared vs prepared
//!
//! [`BootstrappingContextPrepared::generate_keys`] returns an **unprepared**
//! [`BootstrappingKeySet`] — the encrypted, *not yet preprocessed* keys. Keys are
//! kept unprepared on purpose: the unprepared form is what one serializes to send
//! online, and on accelerators (GPU) it is what lives in device memory, prepared
//! on the fly right before use.
//! It implements [`WriterTo`], and [`ReaderFrom`] into the set
//! [`BootstrappingPlan::alloc_keys`] allocates.
//!
//! [`BootstrappingKeySet::prepare`] produces a **prepared**
//! [`BootstrappingKeysPrepared`] bundle (everything preprocessed up front) for the
//! straightforward CPU path. [`BootstrappingKeysPrepared`] implements
//! [`BootstrappingKeys`], the pipeline-facing access trait; a custom key manager
//! (lazy / streaming / on-the-fly-prepared) can implement [`BootstrappingKeys`]
//! directly instead of materializing the whole bundle.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    io::{self, Read, Write},
};

use anyhow::Result;
use poulpy_core::{
    GGLWEBytesOf, GLWEAutomorphismKeyEncryptSk, GLWEBytesOf, GLWECIKeyEncryptSk, GLWECIWeightedConversion, GLWEDirectLinear,
    GLWEKeyswitchBatch, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk, ScratchArenaTakeGGLWE, ScratchArenaTakeGLWESecret,
    api::{
        GLWEAutomorphismKeyPreparedFactory, GLWECIKeyPreparedFactory, GLWESwitchingKeyPreparedFactory,
        GLWETensorKeyPreparedFactory,
    },
    layouts::{
        BackendGLWESecret, Degree, GGLWEBackendRef, GGLWEInfos, GGLWELayout, GGLWEPreparedToBackendMut,
        GGLWEPreparedToBackendRef, GGLWEToBackendRef, GGLWEViewMut, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc,
        GLWEAutomorphismKeyLayout, GLWEAutomorphismKeyPrepared, GLWECIEmbedKey, GLWECIEmbedKeyAlloc, GLWECIEmbedKeyPrepared,
        GLWECIKeyPrepared, GLWECITraceKey, GLWECITraceKeyAlloc, GLWECITraceKeyPrepared, GLWECIWeightedEmbedLayout,
        GLWECIWeightedEmbedPrepared, GLWECIWeightedTraceLayout, GLWECIWeightedTracePrepared, GLWEDirectLinearStage,
        GLWEDirectLinearStageBackendRef, GLWEDirectLinearStageLayout, GLWEDirectLinearStagePrepared, GLWEInfos,
        GLWEKeyswitchBatchPrepared, GLWESecretBackendRef, GLWESecretToBackendRef, GLWESwitchingKey, GLWESwitchingKeyAlloc,
        GLWESwitchingKeyDegrees, GLWESwitchingKeyDegreesMut, GLWESwitchingKeyLayout, GLWESwitchingKeyPrepared, GLWETensorKey,
        GLWETensorKeyAlloc, GLWETensorKeyLayout, GLWETensorKeyPrepared, GLWEToBackendRef, GetAutomorphismKey, GetGaloisElement,
        GetTensorKey, IntPolyInfos, LWEInfos, ModuleCoreAlloc, TorusPrecision, check_automorphism_key_map, galois_at,
        galois_of_rotation, galois_rotation,
        prepared::{
            GLWEAutomorphismKeyPreparedBackendRef, GLWEAutomorphismKeyPreparedToBackendRef, GLWETensorKeyPreparedToBackendRef,
        },
        read_automorphism_key_map, read_galois_map, write_galois_map,
    },
    security::{Modulus, SecretDescription, ValidateSecurity},
};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    api::{VecZnxAutomorphism, VecZnxSwitchRing},
    layouts::{
        Backend, ConjugateInvariant, CopyToHost, CyclotomicOrder, Data, DataView, HostDataMut, HostDataRef, MatZnx,
        MatZnxToBackendRef, Module, ReaderFrom, ScalarZnx, ScalarZnxBackendRef, ScratchArena, Standard, VecZnx, WriterTo,
        ZnxViewMut, ZnxWord, scalar_znx_as_vec_znx_backend_mut_from_mut, scalar_znx_as_vec_znx_backend_ref_from_ref,
    },
    source::Source,
};

use crate::{
    CKKSCompositionError,
    api::{CKKSEncodingHostOps, CKKSEncodingOps},
    layouts::{
        BootstrappingContextPrepared, BootstrappingPlan, CIConversion, CKKSPlaintextOwned, DFTPlan, EvalModRing,
        bootstrapping::{build_direct_s2c_diagonals, ci_post_gain, encode_ci_fused_trace_diagonal, encode_ci_post_plaintext},
    },
    oep::CKKSEncodingImpl,
};
use poulpy_core::api::{GLWESecretSampling, TransferInto};
use poulpy_core::{Distribution, GetDistribution, GetDistributionMut};

/// Prepared fused conjugate-invariant weighted trace and return-embedding key pair.
pub type FusedCIConversionPrepared<BE> = (
    GLWECIWeightedTracePrepared<<BE as Backend>::OwnedBuf, BE>,
    GLWECIWeightedEmbedPrepared<<BE as Backend>::OwnedBuf, BE>,
);

/// Borrowed pair of prepared fused conjugate-invariant weighted trace and embedding keys.
pub type FusedCIConversionPreparedRef<'a, BE> = (
    &'a GLWECIWeightedTracePrepared<<BE as Backend>::OwnedBuf, BE>,
    &'a GLWECIWeightedEmbedPrepared<<BE as Backend>::OwnedBuf, BE>,
);

/// Pipeline-facing access to the **prepared** keys of the linear stages of a CKKS
/// bootstrap: the raise and the homomorphic transforms, which every bootstrap runs
/// beside EvalMod.
///
/// The key types are associated (not fixed to a backend buffer), so an implementation
/// is free to back them with any data representation and to prepare them lazily / on
/// the fly. [`BootstrappingKeysPrepared`] is the eager in-memory implementation.
///
/// As a [`GetAutomorphismKey`] it answers with the rotation keys of the homomorphic DFT
/// stages, Galois element `−1` among them, so a DFT operation takes these keys directly.
pub trait BootstrappingLinearKeys<BE: Backend>: GetAutomorphismKey<BE> {
    /// The prepared key-switching key type for sparse-secret encapsulation.
    type SwitchingKey: GGLWEPreparedToBackendRef<BE> + GGLWEInfos;

    /// Logarithmic gap of the secret used to generate the encapsulation and return keys.
    /// Report zero for a full-degree secret or no encapsulation. Extra return keys are allowed.
    fn log_secret_gap(&self) -> usize;

    /// Sparse-secret encapsulation keys `(denseToSparse, sparseToDense)`, or
    /// `None` when the trick is disabled. There is no `sparseToDense` key when
    /// the first `CoeffsToSlots` factor is applied on the raise, whose keys
    /// switch to the dense secret instead.
    fn encapsulation_keys(&self) -> Option<(&Self::SwitchingKey, Option<&Self::SwitchingKey>)>;

    /// Key of the diagonal of Galois element `galois` (see [`poulpy_core::layouts::galois_parts`]) of a
    /// first `CoeffsToSlots` factor left to the modulus raise: a switching key with a
    /// row offset from the rotated raise secret to the dense one (see
    /// [`BootstrappingKeysLayout::first_factor_key`]). A grouped raise requests only the representatives
    /// in [`BootstrappingPlan::first_factor_galois`]. None by default.
    fn first_factor_key(&self, _galois: i64) -> Option<&Self::SwitchingKey> {
        None
    }

    /// Layouts of these keys, against whose scratch query the bootstrap checks its
    /// arena at entry, or `None`, the default, to leave the arena unchecked. When
    /// supplied, the first-factor layout must match every requested representative.
    fn keys_layout(&self) -> Option<&BootstrappingKeysLayout> {
        None
    }

    /// Prepared direct weighted-key stages replacing `SlotsToCoeffs` rotation keys when
    /// [`BootstrappingPlan::s2c_direct`] is enabled. `None` by default.
    fn direct_s2c_stages(&self) -> Option<&[GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE>]> {
        None
    }

    /// Prepared single-digit batched first-factor switching keys when
    /// [`BootstrappingPlan::grouped_public_fft_raise`] is enabled. `None` by default.
    fn first_factor_batch(&self) -> Option<&GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE>> {
        None
    }
}

/// The prepared keys of a CKKS bootstrap: the [linear keys](BootstrappingLinearKeys) and
/// EvalMod's relinearization key, on the ring the plan runs EvalMod on, with the conversion
/// keys on the conjugate-invariant ring. A key of the other ring is `None`, and a bootstrap
/// refuses the absence of one it reads.
pub trait BootstrappingKeys<BE: Backend>: BootstrappingLinearKeys<BE> {
    /// The prepared tensor (relinearization) key type for EvalMod on the standard ring.
    type TensorKey: GetTensorKey<BE>;

    /// The prepared tensor (relinearization) key type for EvalMod on the conjugate-invariant ring.
    type CITensorKey: GetTensorKey<BE, ConjugateInvariant>;

    /// The prepared trace key type, from `s(X²)` to the embedded CI secret.
    type TraceKey: GGLWEPreparedToBackendRef<BE> + GGLWEInfos;

    /// The prepared embedding key type, from the embedded CI secret to `s(X²)`.
    type EmbedKey: GGLWEPreparedToBackendRef<BE> + GGLWEInfos;

    /// Relinearization (tensor) key for EvalMod's `ct×ct` squaring on the standard ring,
    /// covering the widest ciphertext EvalMod relinearizes.
    fn tensor_key(&self) -> Option<&Self::TensorKey>;

    /// Relinearization (tensor) key for EvalMod on the conjugate-invariant ring, covering
    /// the widest ciphertext EvalMod relinearizes.
    fn ci_tensor_key(&self) -> Option<&Self::CITensorKey>;

    /// Trace and embedding keys of degree `2N`, with EvalMod on the conjugate-invariant ring.
    fn conversion_keys(&self) -> Option<(&Self::TraceKey, &Self::EmbedKey)>;

    /// Prepared fused conjugate-invariant weighted trace and embedding keys
    /// ([`CIConversion::FusedButterfly`]). `None` by default.
    fn fused_ci_conversion(&self) -> Option<FusedCIConversionPreparedRef<'_, BE>> {
        None
    }
}

/// Layout and deterministic diagonal parameters for fused conjugate-invariant conversions
/// ([`CIConversion::FusedButterfly`]): three degree-`2N` trace keys (`shift = 0, +1, -1`) and
/// one degree-`2N` return embedding key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedCIConversionLayout {
    /// Layout of each of the 3 degree-`2N` trace keys.
    pub trace_key: GLWESwitchingKeyLayout,
    /// Layout of the degree-`2N` return embedding key.
    pub embed_key: GLWESwitchingKeyLayout,
    /// Scale exponent of the 3 fused final-butterfly trace diagonals `D_0, D_{+1}, D_{-1}`.
    pub pre_log_delta: usize,
    /// Scale exponent of the return plaintext `v`.
    pub post_log_delta: usize,
    /// Pre-S2C input amplification exponent (`0` for standard `2.0` gain).
    pub input_log_amplify: usize,
    /// EvalMod message ratio exponent (used with `input_log_amplify > 0`).
    pub log_msg_ratio: usize,
}

/// Unprepared keys for fused conjugate-invariant conversions ([`CIConversion::FusedButterfly`]):
/// three degree-`2N` trace keys (`shift = 0, +1, -1`) and one degree-`2N` return embedding key.
pub struct FusedCIConversionKeys<D: Data, W: ZnxWord> {
    /// Three trace keys encrypting `sk_dense`, `phi_5(sk_dense)`, and `phi_{5^-1}(sk_dense)` under `sk_ci`.
    pub trace_keys: [GLWECITraceKey<D, W>; 3],
    /// Return embedding key encrypting `sk_ci` under `sk_dense`.
    pub embed_key: GLWECIEmbedKey<D, W>,
    /// Deterministic diagonal and gain parameters baked into prepared storage.
    pub pre_log_delta: usize,
    pub post_log_delta: usize,
    pub input_log_amplify: usize,
    pub log_msg_ratio: usize,
}

impl<D: HostDataRef, W: ZnxWord> PartialEq for FusedCIConversionKeys<D, W> {
    fn eq(&self, other: &Self) -> bool {
        self.pre_log_delta == other.pre_log_delta
            && self.post_log_delta == other.post_log_delta
            && self.input_log_amplify == other.input_log_amplify
            && self.log_msg_ratio == other.log_msg_ratio
            && self.trace_keys[0] == other.trace_keys[0]
            && self.trace_keys[1] == other.trace_keys[1]
            && self.trace_keys[2] == other.trace_keys[2]
            && self.embed_key == other.embed_key
    }
}

impl<D: HostDataRef, W: ZnxWord> Eq for FusedCIConversionKeys<D, W> {}

fn write_u64_le<Wr: Write>(writer: &mut Wr, val: u64) -> io::Result<()> {
    writer.write_all(&val.to_le_bytes())
}

fn read_u64_le<R: Read>(reader: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

impl<D: HostDataRef, W: ZnxWord> WriterTo for FusedCIConversionKeys<D, W> {
    fn write_to<Wr: Write>(&self, writer: &mut Wr) -> io::Result<()> {
        write_u64_le(writer, self.pre_log_delta as u64)?;
        write_u64_le(writer, self.post_log_delta as u64)?;
        write_u64_le(writer, self.input_log_amplify as u64)?;
        write_u64_le(writer, self.log_msg_ratio as u64)?;
        for key in &self.trace_keys {
            key.write_to(writer)?;
        }
        self.embed_key.write_to(writer)
    }
}

impl<D: HostDataMut, W: ZnxWord> ReaderFrom for FusedCIConversionKeys<D, W> {
    fn read_from<R: Read>(&mut self, reader: &mut R) -> io::Result<()> {
        let pre_log_delta = read_u64_le(reader)? as usize;
        let post_log_delta = read_u64_le(reader)? as usize;
        let input_log_amplify = read_u64_le(reader)? as usize;
        let log_msg_ratio = read_u64_le(reader)? as usize;
        if pre_log_delta != self.pre_log_delta
            || post_log_delta != self.post_log_delta
            || input_log_amplify != self.input_log_amplify
            || log_msg_ratio != self.log_msg_ratio
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "serialized FusedCIConversionKeys metadata does not match receiver",
            ));
        }
        for key in &mut self.trace_keys {
            key.read_from(reader)?;
        }
        self.embed_key.read_from(reader)
    }
}

/// Switching keys for the same ephemeral secret and the gap used to sample it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncapsulationKeys<K> {
    /// Switches from the dense secret to the sparse secret.
    pub dense_to_sparse: K,
    /// Switches back unless the first factor on the raise supplies the return keys.
    pub sparse_to_dense: Option<K>,
    log_secret_gap: usize,
}

impl<K> EncapsulationKeys<K> {
    /// The [secret gap](BootstrappingPlan::log_secret_gap) used for these keys.
    pub fn log_secret_gap(&self) -> usize {
        self.log_secret_gap
    }

    fn map<T>(&self, mut prepare: impl FnMut(&K) -> T) -> EncapsulationKeys<T> {
        EncapsulationKeys {
            dense_to_sparse: prepare(&self.dense_to_sparse),
            sparse_to_dense: self.sparse_to_dense.as_ref().map(prepare),
            log_secret_gap: self.log_secret_gap,
        }
    }
}

/// The **unprepared** bootstrapping keys: encrypted but not yet preprocessed.
///
/// This is the form produced by [`BootstrappingContextPrepared::generate_keys`] and the
/// form to serialize / store (incl. GPU device memory). Generic over the key data
/// buffer `D` (backend agnostic). Call [`Self::prepare`] to obtain the prepared
/// [`BootstrappingKeysPrepared`] the pipeline consumes, or prepare individual keys
/// on the fly.
pub struct BootstrappingKeySet<D: Data, W: ZnxWord> {
    /// Rotation keys indexed by Galois element (the engine-wide convention),
    /// conjugation (`−1`) among them.
    pub rotation_keys: HashMap<i64, GLWEAutomorphismKey<D, W>>,
    /// Relinearization (tensor) key for EvalMod on the standard ring, covering its widest ciphertext.
    pub tensor_key: Option<GLWETensorKey<D, W>>,
    /// Relinearization (tensor) key for EvalMod on the conjugate-invariant ring, covering its
    /// widest ciphertext.
    pub ci_tensor_key: Option<GLWETensorKey<D, W, ConjugateInvariant>>,
    /// Switching keys and secret gap for sparse-secret encapsulation, when enabled.
    pub encapsulation_keys: Option<EncapsulationKeys<GLWESwitchingKey<D, W>>>,
    /// First-factor keys by the Galois element of their diagonal, possibly none: switching keys from
    /// the rotated raise secret (the sparse one under encapsulation) to the
    /// dense one, see [`BootstrappingKeysLayout::first_factor_key`].
    pub first_factor_keys: HashMap<i64, GLWESwitchingKey<D, W>>,
    /// Trace and embedding keys of degree `2N` with EvalMod on the conjugate-invariant ring.
    pub conversion_keys: Option<(GLWECITraceKey<D, W>, GLWECIEmbedKey<D, W>)>,
    /// Unprepared direct weighted-key stages for `SlotsToCoeffs` (empty unless `s2c_direct`).
    pub direct_s2c_stages: Vec<GLWEDirectLinearStage<D, W>>,
    /// Whether `first_factor_keys` are prepared as a batched single-digit keyswitch table.
    pub grouped_first_factor_batch: bool,
    /// Unprepared fused conjugate-invariant conversion keys (`CIConversion::FusedButterfly`).
    pub fused_ci_conversion: Option<FusedCIConversionKeys<D, W>>,
}

/// The **prepared** (preprocessed) bootstrapping keys, ready for the pipeline.
///
/// Generic over the key data buffer `D`; implements [`BootstrappingKeys`]. Built
/// eagerly by [`BootstrappingKeySet::prepare`]. The plan's ring says which tensor key a
/// run reads: a single generic impl cannot serve both rings otherwise.
pub struct BootstrappingKeysPrepared<D: Data, BE: Backend> {
    /// Prepared rotation keys indexed by Galois element, conjugation among them.
    pub rotation_keys: HashMap<i64, GLWEAutomorphismKeyPrepared<D, BE>>,
    /// Prepared relinearization (tensor) key for EvalMod on the standard ring, covering its
    /// widest ciphertext.
    pub tensor_key: Option<GLWETensorKeyPrepared<D, BE>>,
    /// Prepared relinearization (tensor) key for EvalMod on the conjugate-invariant ring,
    /// covering its widest ciphertext.
    pub ci_tensor_key: Option<GLWETensorKeyPrepared<D, BE, ConjugateInvariant>>,
    /// Prepared switching keys and secret gap for sparse-secret encapsulation, when enabled.
    pub encapsulation_keys: Option<EncapsulationKeys<GLWESwitchingKeyPrepared<D, BE>>>,
    /// Prepared first-factor keys by the Galois element of their diagonal, possibly none.
    /// Empty when `first_factor_batch` is `Some` (zero duplicate memory).
    /// Replacements must preserve the layout recorded at preparation.
    pub first_factor_keys: HashMap<i64, GLWESwitchingKeyPrepared<D, BE>>,
    /// Prepared trace and embedding keys, with EvalMod on the conjugate-invariant ring.
    /// `None` when `fused_ci_conversion` is `Some` (zero duplicate memory).
    pub conversion_keys: Option<(GLWECITraceKeyPrepared<D, BE>, GLWECIEmbedKeyPrepared<D, BE>)>,
    /// Prepared direct weighted-key stages for `SlotsToCoeffs` (empty unless `s2c_direct`).
    pub direct_s2c_stages: Vec<GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE>>,
    /// Prepared single-digit batched first-factor switching keys (for grouped public-FFT raise).
    pub first_factor_batch: Option<GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE>>,
    /// Prepared fused conjugate-invariant weighted trace and embedding keys.
    pub fused_ci_conversion: Option<FusedCIConversionPrepared<BE>>,
    /// Deterministic metadata for `fused_ci_conversion`, recorded at preparation for `read_keys_layout`.
    pub(crate) fused_ci_meta: Option<FusedCIConversionLayout>,
    /// The layouts of these keys, read once at preparation: every step checks its arena against them, and a key
    /// replaced later does not update them.
    pub(crate) keys_layout: Option<BootstrappingKeysLayout>,
}

impl<D: Data, BE: Backend> BootstrappingKeysPrepared<D, BE>
where
    GLWEAutomorphismKeyPrepared<D, BE>: GLWEAutomorphismKeyPreparedToBackendRef<BE>,
    GLWESwitchingKeyPrepared<D, BE>: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
{
    /// The layouts of the keys of this bundle, `None` without a tensor key.
    fn read_keys_layout(&self) -> Option<BootstrappingKeysLayout> {
        let tensor_key = match (&self.tensor_key, &self.ci_tensor_key) {
            (Some(key), _) => key.gglwe_layout(),
            (None, Some(key)) => key.gglwe_layout(),
            (None, None) => return None,
        };
        let rotation_keys = self
            .rotation_keys
            .iter()
            .map(|(&p, key)| (p, key.gglwe_layout().into()))
            .collect();
        let switching = |key: &GLWESwitchingKeyPrepared<D, BE>| GLWESwitchingKeyLayout::from(key.gglwe_layout());
        let first_factor_key = self
            .first_factor_batch
            .as_ref()
            .map(|b| *b.key_layout())
            .or_else(|| self.first_factor_keys.values().next().map(switching));
        Some(BootstrappingKeysLayout {
            rotation_keys,
            tensor_key: tensor_key.into(),
            encapsulation: self.encapsulation_keys.as_ref().map(|keys| EncapsulationKeysLayout {
                dense_to_sparse: switching(&keys.dense_to_sparse),
                sparse_to_dense: keys.sparse_to_dense.as_ref().map(switching),
            }),
            first_factor_key,
            conversion_keys: self
                .conversion_keys
                .as_ref()
                .map(|(trace, embed)| (trace.gglwe_layout().into(), embed.gglwe_layout().into())),
            direct_s2c_stages: self.direct_s2c_stages.iter().map(|s| s.layout().clone()).collect(),
            grouped_first_factor_batch: self.first_factor_batch.is_some(),
            fused_ci_conversion: self.fused_ci_meta,
        })
    }
}

impl<D: Data, BE: Backend> GetAutomorphismKey<BE> for BootstrappingKeysPrepared<D, BE>
where
    GLWEAutomorphismKeyPrepared<D, BE>: GLWEAutomorphismKeyPreparedToBackendRef<BE>,
{
    fn lookup_automorphism_key(
        &self,
        p: i64,
        k: TorusPrecision,
    ) -> poulpy_core::Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE>> {
        self.rotation_keys.lookup_automorphism_key(p, k)
    }
}

impl<D: Data, BE: Backend> BootstrappingLinearKeys<BE> for BootstrappingKeysPrepared<D, BE>
where
    GLWEAutomorphismKeyPrepared<D, BE>: GLWEAutomorphismKeyPreparedToBackendRef<BE>,
    GLWESwitchingKeyPrepared<D, BE>: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
{
    type SwitchingKey = GLWESwitchingKeyPrepared<D, BE>;

    fn log_secret_gap(&self) -> usize {
        self.encapsulation_keys.as_ref().map_or(0, EncapsulationKeys::log_secret_gap)
    }

    fn encapsulation_keys(&self) -> Option<(&Self::SwitchingKey, Option<&Self::SwitchingKey>)> {
        self.encapsulation_keys
            .as_ref()
            .map(|keys| (&keys.dense_to_sparse, keys.sparse_to_dense.as_ref()))
    }

    fn first_factor_key(&self, galois: i64) -> Option<&Self::SwitchingKey> {
        self.first_factor_keys.get(&galois)
    }

    fn keys_layout(&self) -> Option<&BootstrappingKeysLayout> {
        self.keys_layout.as_ref()
    }

    fn direct_s2c_stages(&self) -> Option<&[GLWEDirectLinearStagePrepared<BE::OwnedBuf, BE>]> {
        (!self.direct_s2c_stages.is_empty()).then_some(self.direct_s2c_stages.as_slice())
    }

    fn first_factor_batch(&self) -> Option<&GLWEKeyswitchBatchPrepared<BE::OwnedBuf, BE>> {
        self.first_factor_batch.as_ref()
    }
}

impl<D: Data, BE: Backend> BootstrappingKeys<BE> for BootstrappingKeysPrepared<D, BE>
where
    GLWEAutomorphismKeyPrepared<D, BE>: GLWEAutomorphismKeyPreparedToBackendRef<BE>,
    GLWETensorKeyPrepared<D, BE>: GLWETensorKeyPreparedToBackendRef<BE>,
    GLWETensorKeyPrepared<D, BE, ConjugateInvariant>: GLWETensorKeyPreparedToBackendRef<BE, ConjugateInvariant>,
    GLWESwitchingKeyPrepared<D, BE>: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
    GLWECITraceKeyPrepared<D, BE>: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
    GLWECIEmbedKeyPrepared<D, BE>: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
{
    type TensorKey = GLWETensorKeyPrepared<D, BE>;
    type CITensorKey = GLWETensorKeyPrepared<D, BE, ConjugateInvariant>;
    type TraceKey = GLWECITraceKeyPrepared<D, BE>;
    type EmbedKey = GLWECIEmbedKeyPrepared<D, BE>;

    fn tensor_key(&self) -> Option<&Self::TensorKey> {
        self.tensor_key.as_ref()
    }

    fn ci_tensor_key(&self) -> Option<&Self::CITensorKey> {
        self.ci_tensor_key.as_ref()
    }

    fn conversion_keys(&self) -> Option<(&Self::TraceKey, &Self::EmbedKey)> {
        self.conversion_keys.as_ref().map(|(trace, embed)| (trace, embed))
    }

    fn fused_ci_conversion(&self) -> Option<FusedCIConversionPreparedRef<'_, BE>> {
        self.fused_ci_conversion.as_ref().map(|(trace, embed)| (trace, embed))
    }
}

/// Decodes a `CKKSPlaintextOwned<BE>` into its exact signed `i64` integer polynomial (via host
/// staging so device backends work identically) and passes it as a scratch-backed `ScalarZnx` to `f`.
fn with_plaintext_int_poly<BE: Backend<ZnxWord = i64>>(
    pt: &CKKSPlaintextOwned<BE>,
    scratch: &mut ScratchArena<'_, BE>,
    f: impl FnOnce(&ScalarZnxBackendRef<'_, BE, Standard>, &mut ScratchArena<'_, BE>),
) {
    let n = pt.n().as_usize();
    let base2k = pt.base2k().as_usize();
    let encoded_k = pt.encoded_k().as_usize();
    let size = pt.size();
    let pt_ref = GLWEToBackendRef::<BE, Standard>::to_backend_ref(pt);
    let shape = pt_ref.data().shape();
    let row_bytes = n * std::mem::size_of::<i64>();
    let mut host_znx = VecZnx::<AlignedBuf, i64, Standard>::from_data(
        alloc_aligned(VecZnx::<AlignedBuf, i64, Standard>::bytes_of(n, 1, size)),
        n,
        1,
        size,
    );
    for limb in 0..size {
        let off = shape.scalar_offset(0, limb) * std::mem::size_of::<i64>();
        let view = BE::region_ref(pt_ref.data().data(), off, row_bytes);
        BE::copy_view_to_host(&view, bytemuck::cast_slice_mut(host_znx.at_mut(0, limb)));
    }
    let mut ints = vec![0i64; n];
    host_znx.decode_vec_i64(base2k, 0, encoded_k, &mut ints);
    scratch.scope(|scratch| {
        let (mut region, mut rest) = scratch.take_region(BE::scalar_znx_bytes_of(n, 1));
        BE::copy_host_to_view(&mut region, bytemuck::cast_slice(&ints));
        let scalar_ref = ScalarZnx::<BE::BufRef<'_>, i64, Standard>::from_data(BE::view_ref_mut(&region), n, 1);
        f(&scalar_ref, &mut rest);
    });
}

impl<D: Data> BootstrappingKeySet<D, i64> {
    /// Preprocesses every key into a [`BootstrappingKeysPrepared`] bundle: the conversion
    /// keys at degree `2N`, direct S2C stages, batched first-factor keys, fused CI weighted
    /// conversion keys, and the tensor key of the set's ring.
    ///
    /// The keys are in the storage of `BE` and never leave it. [`Self::transfer_and_prepare`] takes the keys of
    /// another backend. A caller can instead prepare individual keys on the fly from the public fields.
    /// `scratch` holds [`BootstrappingKeysLayout::prepare_tmp_bytes`].
    ///
    /// # Errors
    ///
    /// Returns an error if encoding deterministic fused CI diagonal plaintexts fails.
    pub fn prepare<BE>(
        &self,
        module: &Module<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingKeysPrepared<BE::OwnedBuf, BE>>
    where
        BE: Backend<ZnxWord = i64>,
        GLWEAutomorphismKey<D, i64>: GGLWEToBackendRef<BE> + GetGaloisElement + GGLWEInfos,
        GLWETensorKey<D, i64>: GGLWEToBackendRef<BE> + GGLWEInfos,
        GLWETensorKey<D, i64, ConjugateInvariant>: GGLWEToBackendRef<BE, ConjugateInvariant> + GGLWEInfos,
        GLWESwitchingKey<D, i64>: GGLWEToBackendRef<BE> + GLWESwitchingKeyDegrees + GGLWEInfos,
        MatZnx<D, i64, Standard>: MatZnxToBackendRef<BE, Standard>,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
            + GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWETensorKeyPreparedFactory<BE>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWECIKeyPreparedFactory<BE>
            + GLWEDirectLinear<BE>
            + GLWEKeyswitchBatch<BE>
            + GLWECIWeightedConversion<BE>
            + CKKSEncodingOps<BE, f64>,
        Module<BE>: GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    {
        let mut rotation_keys = HashMap::with_capacity(self.rotation_keys.len());
        for (&p, atk) in &self.rotation_keys {
            let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(atk);
            module.glwe_automorphism_key_prepare(&mut prepared, atk, scratch);
            rotation_keys.insert(p, prepared);
        }

        let tensor_key = self.tensor_key.as_ref().map(|key| {
            let mut prepared = module.glwe_tensor_key_prepared_alloc_from_infos(key);
            module.glwe_tensor_key_prepare(&mut prepared, key, scratch);
            prepared
        });
        let ci_tensor_key = self.ci_tensor_key.as_ref().map(|key| {
            let mut prepared =
                <Module<BE> as GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>>::glwe_tensor_key_prepared_alloc_from_infos(
                    module, key,
                );
            module.glwe_tensor_key_prepare(&mut prepared, key, scratch);
            prepared
        });

        let mut switching = |key: &GLWESwitchingKey<D, i64>| {
            let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(key);
            module.glwe_switching_key_prepare(&mut prepared, key, scratch);
            prepared
        };
        let encapsulation_keys = self.encapsulation_keys.as_ref().map(|keys| keys.map(&mut switching));

        let (first_factor_keys, first_factor_batch) = if self.grouped_first_factor_batch && !self.first_factor_keys.is_empty() {
            let mut ordered: Vec<(i64, &GLWESwitchingKey<D, i64>)> =
                self.first_factor_keys.iter().map(|(&g, k)| (g, k)).collect();
            let slots = ordered[0].1.n().as_usize() / 2;
            ordered.sort_unstable_by_key(|&(g, _)| galois_rotation(g, slots));
            let key_layout = GLWESwitchingKeyLayout::from(ordered[0].1.gglwe_layout());
            let mut batch = module.glwe_keyswitch_batch_prepared_alloc(&key_layout, ordered.len());
            for (row, (_, key)) in ordered.into_iter().enumerate() {
                module.glwe_keyswitch_batch_prepare_row(&mut batch, row, &key.to_backend_ref(), scratch);
            }
            (HashMap::new(), Some(batch))
        } else {
            (
                self.first_factor_keys
                    .iter()
                    .map(|(&rotation, key)| (rotation, switching(key)))
                    .collect(),
                None,
            )
        };

        let mut direct_s2c_stages = Vec::with_capacity(self.direct_s2c_stages.len());
        for stage in &self.direct_s2c_stages {
            let mut prep = module.glwe_direct_linear_stage_prepared_alloc(stage.layout());
            module.glwe_direct_linear_stage_prepare(&mut prep, &stage.to_backend_ref::<BE>(), scratch);
            direct_s2c_stages.push(prep);
        }

        let (conversion_keys, fused_ci_conversion, fused_ci_meta) = if let Some(fused) = &self.fused_ci_conversion {
            let trace_key_layout = GLWESwitchingKeyLayout::from(fused.trace_keys[0].gglwe_layout());
            let embed_key_layout = GLWESwitchingKeyLayout::from(fused.embed_key.gglwe_layout());
            let n_boot = embed_key_layout.n().as_usize() / 2;
            let base2k = embed_key_layout.base2k();
            let order = 2 * n_boot as i64;
            let trace_layout = GLWECIWeightedTraceLayout {
                key_layout: trace_key_layout,
                galois_elements: vec![
                    1,
                    galois_at(galois_of_rotation(1), order),
                    galois_at(galois_of_rotation(-1), order),
                ],
            };
            let embed_layout = GLWECIWeightedEmbedLayout {
                key_layout: embed_key_layout,
            };
            let mut trace_prep = module.glwe_ci_weighted_trace_prepared_alloc(&trace_layout);
            for (term, (key, shift)) in fused.trace_keys.iter().zip([0i64, 1, -1]).enumerate() {
                let weight_pt = encode_ci_fused_trace_diagonal::<BE, f64>(module, base2k, fused.pre_log_delta, shift, scratch)?;
                let key_ref = GGLWEToBackendRef::<BE, Standard>::to_backend_ref(key);
                with_plaintext_int_poly(&weight_pt, scratch, |weight_int, rest| {
                    module.glwe_ci_weighted_trace_prepare_term(
                        &mut trace_prep,
                        term,
                        &key_ref,
                        &weight_pt,
                        weight_int,
                        weight_pt.encoded_k().as_usize(),
                        rest,
                    );
                });
            }
            let post_gain = ci_post_gain(fused.input_log_amplify, fused.log_msg_ratio);
            let post_pt = encode_ci_post_plaintext::<BE, f64>(module, base2k, fused.post_log_delta, post_gain, scratch)?;
            let mut embed_prep = module.glwe_ci_weighted_embed_prepared_alloc(&embed_layout);
            let embed_ref = GGLWEToBackendRef::<BE, Standard>::to_backend_ref(&fused.embed_key);
            with_plaintext_int_poly(&post_pt, scratch, |weight_int, rest| {
                module.glwe_ci_weighted_embed_prepare(
                    &mut embed_prep,
                    &embed_ref,
                    &post_pt,
                    weight_int,
                    post_pt.encoded_k().as_usize(),
                    rest,
                );
            });
            let meta = FusedCIConversionLayout {
                trace_key: trace_key_layout,
                embed_key: embed_key_layout,
                pre_log_delta: fused.pre_log_delta,
                post_log_delta: fused.post_log_delta,
                input_log_amplify: fused.input_log_amplify,
                log_msg_ratio: fused.log_msg_ratio,
            };
            (None, Some((trace_prep, embed_prep)), Some(meta))
        } else {
            let conv = self.conversion_keys.as_ref().map(|(trace, embed)| {
                let mut trace_key = module.glwe_ci_trace_key_prepared_alloc_from_infos(trace);
                module.glwe_ci_key_prepare(&mut trace_key, trace, scratch);
                let mut embed_key = module.glwe_ci_embed_key_prepared_alloc_from_infos(embed);
                module.glwe_ci_key_prepare(&mut embed_key, embed, scratch);
                (trace_key, embed_key)
            });
            (conv, None, None)
        };

        let mut keys = BootstrappingKeysPrepared {
            rotation_keys,
            tensor_key,
            ci_tensor_key,
            encapsulation_keys,
            first_factor_keys,
            conversion_keys,
            direct_s2c_stages,
            first_factor_batch,
            fused_ci_conversion,
            fused_ci_meta,
            keys_layout: None,
        };
        keys.keys_layout = keys.read_keys_layout();
        Ok(keys)
    }
}

impl<D: Data, W: ZnxWord> BootstrappingKeySet<D, W> {
    /// The [secret gap](BootstrappingPlan::log_secret_gap) of the encapsulation keys, or zero without encapsulation.
    pub fn log_secret_gap(&self) -> usize {
        self.encapsulation_keys.as_ref().map_or(0, EncapsulationKeys::log_secret_gap)
    }
}

/// Writes whether an optional key follows, a `u8` tag of 0 or 1.
fn write_presence<Wr: Write>(present: bool, writer: &mut Wr) -> io::Result<()> {
    writer.write_all(&[u8::from(present)])
}

/// Reads the tag of [`write_presence`], refusing another than the receiver's `present`.
fn read_presence<R: Read>(present: bool, reader: &mut R) -> io::Result<()> {
    read_tag(u8::from(present), reader)
}

fn read_tag<R: Read>(expected: u8, reader: &mut R) -> io::Result<()> {
    let mut tag = 0u8;
    reader.read_exact(std::slice::from_mut(&mut tag))?;
    if tag != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the serialized bootstrapping keys are not the receiver's",
        ));
    }
    Ok(())
}

impl<D: Data, W: ZnxWord> BootstrappingKeySet<D, W> {
    // A legacy tag of 1 cannot distinguish a plaintext gap from a full-degree secret.
    fn encapsulation_tag(&self) -> io::Result<u8> {
        match &self.encapsulation_keys {
            None => Ok(0),
            Some(keys) if keys.sparse_to_dense.is_some() && keys.log_secret_gap == 0 => Ok(1),
            Some(keys) if keys.sparse_to_dense.is_none() && keys.log_secret_gap < usize::BITS as usize => {
                Ok(2 + keys.log_secret_gap as u8)
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "inconsistent encapsulation secret gap",
            )),
        }
    }
}

impl<D: HostDataRef, W: ZnxWord> WriterTo for BootstrappingKeySet<D, W> {
    /// Serialises the keys in little-endian binary format, each in its own: the rotation keys, the tensor key, that of
    /// the conjugate-invariant ring, the encapsulation keys, the first-factor keys, then the conversion keys. A map of
    /// keys is its count (`u64`), then its `(Galois element, key)` pairs (`i64`, key) in ascending order of the
    /// element, and an optional key a `u8` tag, 0 or 1, then the key: the encapsulation tag is 0 for none, 1 with a
    /// sparse-to-dense key or `2 + log_secret_gap` with first-factor keys. It precedes the
    /// dense-to-sparse key, then the optional sparse-to-dense key, and the conversion keys a tag, the trace key, then
    /// the embedding key.
    ///
    /// A rotation key whose Galois element differs from its entry's is [`std::io::ErrorKind::InvalidInput`], writing
    /// nothing. A key its own writer refuses is refused as the stream reaches it, after the keys before it.
    fn write_to<Wr: Write>(&self, writer: &mut Wr) -> io::Result<()> {
        let encapsulation_tag = self.encapsulation_tag()?;
        check_automorphism_key_map(&self.rotation_keys)?;
        write_galois_map(&self.rotation_keys, writer)?;
        write_presence(self.tensor_key.is_some(), writer)?;
        if let Some(key) = &self.tensor_key {
            key.write_to(writer)?;
        }
        write_presence(self.ci_tensor_key.is_some(), writer)?;
        if let Some(key) = &self.ci_tensor_key {
            key.write_to(writer)?;
        }
        writer.write_all(&[encapsulation_tag])?;
        if let Some(keys) = &self.encapsulation_keys {
            keys.dense_to_sparse.write_to(writer)?;
            write_presence(keys.sparse_to_dense.is_some(), writer)?;
            if let Some(key) = &keys.sparse_to_dense {
                key.write_to(writer)?;
            }
        }
        write_galois_map(&self.first_factor_keys, writer)?;
        write_presence(self.conversion_keys.is_some(), writer)?;
        if let Some((trace, embed)) = &self.conversion_keys {
            trace.write_to(writer)?;
            embed.write_to(writer)?;
        }
        write_u64_le(writer, self.direct_s2c_stages.len() as u64)?;
        for stage in &self.direct_s2c_stages {
            stage.write_to(writer)?;
        }
        write_presence(self.grouped_first_factor_batch, writer)?;
        write_presence(self.fused_ci_conversion.is_some(), writer)?;
        if let Some(fused) = &self.fused_ci_conversion {
            fused.write_to(writer)?;
        }
        Ok(())
    }
}

impl<D: HostDataMut, W: ZnxWord> ReaderFrom for BootstrappingKeySet<D, W> {
    /// Reads the format of [`WriterTo::write_to`] into a set of the same keys, which [`BootstrappingPlan::alloc_keys`]
    /// allocates. A stream of other keys than the receiver's, by presence, secret gap or the Galois elements of a map, which
    /// are the receiver's in ascending order, is [`std::io::ErrorKind::InvalidData`], as is a rotation key whose Galois
    /// element differs from its entry's, before that key is read. A refusal leaves the keys read before it in place.
    fn read_from<R: Read>(&mut self, reader: &mut R) -> io::Result<()> {
        read_automorphism_key_map(&mut self.rotation_keys, reader)?;
        read_presence(self.tensor_key.is_some(), reader)?;
        if let Some(key) = &mut self.tensor_key {
            key.read_from(reader)?;
        }
        read_presence(self.ci_tensor_key.is_some(), reader)?;
        if let Some(key) = &mut self.ci_tensor_key {
            key.read_from(reader)?;
        }
        read_tag(self.encapsulation_tag()?, reader)?;
        if let Some(keys) = &mut self.encapsulation_keys {
            keys.dense_to_sparse.read_from(reader)?;
            read_presence(keys.sparse_to_dense.is_some(), reader)?;
            if let Some(key) = &mut keys.sparse_to_dense {
                key.read_from(reader)?;
            }
        }
        read_galois_map(&mut self.first_factor_keys, reader)?;
        read_presence(self.conversion_keys.is_some(), reader)?;
        if let Some((trace, embed)) = &mut self.conversion_keys {
            trace.read_from(reader)?;
            embed.read_from(reader)?;
        }
        let stage_count = read_u64_le(reader)? as usize;
        if stage_count != self.direct_s2c_stages.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the serialized bootstrapping keys differ in direct S2C stage count",
            ));
        }
        for stage in &mut self.direct_s2c_stages {
            stage.read_from(reader)?;
        }
        read_presence(self.grouped_first_factor_batch, reader)?;
        read_presence(self.fused_ci_conversion.is_some(), reader)?;
        if let Some(fused) = &mut self.fused_ci_conversion {
            fused.read_from(reader)?;
        }
        Ok(())
    }
}

/// The secrets the bootstrapping keys are encrypted under, as
/// [`BootstrappingKeysLayout`] validates them (see [`BootstrappingPlan::secrets`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootstrappingSecrets {
    /// The application secret, which the secret of EvalMod on the conjugate-invariant
    /// ring shares, drawn at its degree and weight.
    pub dense: SecretDescription,
    /// The ephemeral sparse secret of the encapsulation, on the subring of the plan's gap.
    pub sparse: SecretDescription,
}

/// Every key, under the secret its samples are encrypted with. A switching key's samples are
/// under its output secret: the rotation, first-factor, sparse-to-dense and embedding keys under
/// the dense secret, the dense-to-sparse key under the sparse one, and the trace key under the
/// conjugate-invariant secret, bounded as the dense one. The tensor key is under the secret of
/// the ring EvalMod runs on. The trace and embedding keys of degree `2N` take the bound of
/// their secrets at degree `N`, the ring those live in.
impl ValidateSecurity for BootstrappingKeysLayout {
    type Secrets = BootstrappingSecrets;

    fn moduli(&self, secrets: &BootstrappingSecrets) -> Vec<Modulus> {
        let dense = secrets.dense;
        let mut moduli: Vec<_> = self
            .rotation_key_layouts()
            .map(|key| Modulus::of("rotation key", dense, key))
            .collect();
        moduli.push(Modulus::of("tensor key", dense, &self.tensor_key));
        if let Some(key) = &self.first_factor_key {
            moduli.push(Modulus::of("first-factor key", dense, key));
        }
        if let Some((trace, embed)) = &self.conversion_keys {
            moduli.push(Modulus::of("trace key", dense, trace));
            moduli.push(Modulus::of("embed key", dense, embed));
        }
        if let Some(fused) = &self.fused_ci_conversion {
            moduli.push(Modulus::of("fused trace key", dense, &fused.trace_key));
            moduli.push(Modulus::of("fused embed key", dense, &fused.embed_key));
        }
        for stage in &self.direct_s2c_stages {
            moduli.extend(stage.moduli(&dense));
        }
        if let Some(encapsulation) = &self.encapsulation {
            moduli.push(Modulus::of(
                "dense-to-sparse key",
                secrets.sparse,
                &encapsulation.dense_to_sparse,
            ));
            if let Some(key) = &encapsulation.sparse_to_dense {
                moduli.push(Modulus::of("sparse-to-dense key", dense, key));
            }
        }
        moduli
    }
}

/// Layout parameters for the evaluation keys produced by
/// [`BootstrappingContextPrepared::generate_keys`].
///
/// Key generation uses [`poulpy_core::Noise::ENCRYPTION`] at each
/// destination key's precision.
#[derive(Clone, Debug)]
pub struct BootstrappingKeysLayout {
    /// Layouts of the rotation keys, by Galois element: exactly the elements of
    /// [`BootstrappingPlan::key_widths`], those of [`BootstrappingPlan::galois_elements`]
    /// and, with EvalMod on the standard ring, the conjugation `-1`. Each must cover the
    /// widest ciphertext its key switches, which a key used on narrow ciphertexts only
    /// can do with a wider digit, hence fewer rows, under the same modulus bound.
    pub rotation_keys: BTreeMap<i64, GLWEAutomorphismKeyLayout>,
    /// Layout of the EvalMod relinearization (tensor) key, on the ring EvalMod
    /// runs on. It must cover the widest ciphertext EvalMod relinearizes.
    pub tensor_key: GLWETensorKeyLayout,
    /// Physical layouts for the sparse-secret encapsulation keys required by
    /// the recipe, or `None` when the recipe disables the technique.
    pub encapsulation: Option<EncapsulationKeysLayout>,
    /// Layout of the keys of a first `CoeffsToSlots` factor left to the
    /// modulus raise ([`DFTPlan::with_first_factor_on_raise`](crate::layouts::DFTPlan::with_first_factor_on_raise)),
    /// or `None` when the recipe evaluates it with the others. Each switches a
    /// diagonal's term or a group sum, a few limbs at the bottom of the raised width, from the
    /// rotated raise secret to the dense one: its rows sit under the term, `k_offset`
    /// bits lower, and reach the width the raise sums its terms at.
    pub first_factor_key: Option<GLWESwitchingKeyLayout>,
    /// Layouts of the trace and embedding keys of degree `2N`, with EvalMod on
    /// the conjugate-invariant ring: they cover what CoeffsToSlots and EvalMod leave.
    pub conversion_keys: Option<(GLWESwitchingKeyLayout, GLWESwitchingKeyLayout)>,
    /// Direct weighted-key stages replacing `SlotsToCoeffs` rotation keys when
    /// [`BootstrappingPlan::s2c_direct`] is enabled (empty otherwise).
    pub direct_s2c_stages: Vec<GLWEDirectLinearStageLayout>,
    /// Whether `first_factor_key` keys are prepared into a single-digit batched table
    /// ([`GLWEKeyswitchBatchPrepared`]) for grouped public-FFT raise.
    pub grouped_first_factor_batch: bool,
    /// Layout and diagonal parameters for fused conjugate-invariant conversions
    /// ([`CIConversion::FusedButterfly`]), mutually exclusive with `conversion_keys`.
    pub fused_ci_conversion: Option<FusedCIConversionLayout>,
}

impl BootstrappingKeysLayout {
    /// The distinct rotation key layouts, in the order of their first Galois element.
    pub fn rotation_key_layouts(&self) -> impl Iterator<Item = &GLWEAutomorphismKeyLayout> {
        let layouts = &self.rotation_keys;
        layouts
            .values()
            .enumerate()
            .filter(move |&(index, layout)| !layouts.values().take(index).any(|seen| seen == layout))
            .map(|(_, layout)| layout)
    }

    /// The switching keys of the raise: the encapsulation keys and the first-factor key.
    fn raise_key_layouts(&self) -> Vec<GLWESwitchingKeyLayout> {
        let encapsulation = self
            .encapsulation
            .iter()
            .flat_map(|e| [Some(e.dense_to_sparse), e.sparse_to_dense]);
        encapsulation.chain([self.first_factor_key]).flatten().collect()
    }

    /// One secret of the keys' degree and rank, as key generation carves it.
    fn secret_bytes<BE: Backend>(&self) -> usize {
        let (n, rank) = (self.tensor_key.n().as_usize(), self.tensor_key.rank_out().as_usize());
        BE::scratch_aligned(BE::scalar_znx_bytes_of(n, rank))
    }

    /// The encryption of the rotation and raise keys: the encapsulation keys beside the sparse
    /// secret, a first-factor key beside the rotated secret it is carved with, and beside the
    /// sparse secret too under encapsulation.
    fn linear_keys_tmp_bytes<BE>(&self, module: &Module<BE>) -> usize
    where
        BE: Backend,
        Module<BE>: GLWEAutomorphismKeyEncryptSk<BE> + GLWESwitchingKeyEncryptSk<BE>,
    {
        let secret = self.secret_bytes::<BE>();
        let sparse = usize::from(self.encapsulation.is_some()) * secret;
        let mut bytes = 0;
        for layout in self.rotation_key_layouts() {
            bytes = bytes.max(module.glwe_automorphism_key_encrypt_sk_tmp_bytes(&layout));
        }
        for layout in self.raise_key_layouts() {
            bytes = bytes.max(sparse + module.glwe_switching_key_encrypt_sk_tmp_bytes(&layout));
        }
        if let Some(layout) = &self.first_factor_key {
            bytes = bytes.max(sparse + secret + module.glwe_switching_key_encrypt_sk_tmp_bytes(layout));
        }
        bytes
    }

    /// Scratch of [`BootstrappingPlan::generate_keys`] for these layouts: the encryption of
    /// each key, beside the secrets carved for the raise keys. With EvalMod on the
    /// conjugate-invariant ring, the tensor and conversion keys sit beside the
    /// conjugate-invariant secret.
    pub fn generate_tmp_bytes<BE>(&self, module: &Module<BE>) -> usize
    where
        BE: Backend,
        Module<BE>: GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWECIKeyEncryptSk<BE>
            + GLWEDirectLinear<BE>,
        Module<BE>: GLWETensorKeyEncryptSk<BE, ConjugateInvariant>,
    {
        let mut linear = self.linear_keys_tmp_bytes(module);
        for stage in &self.direct_s2c_stages {
            let diag_upload = BE::scratch_aligned(BE::mat_znx_bytes_of(stage.n.as_usize(), stage.num_rows(), 1, 1, 1));
            linear = linear.max(diag_upload + module.glwe_direct_linear_stage_encrypt_sk_tmp_bytes(stage));
        }
        if let Some(fused) = &self.fused_ci_conversion {
            let ci_keys = <Module<BE> as GLWETensorKeyEncryptSk<BE, ConjugateInvariant>>::glwe_tensor_key_encrypt_sk_tmp_bytes(
                module,
                &self.tensor_key,
            )
            .max(self.secret_bytes::<BE>() + module.glwe_ci_key_encrypt_sk_tmp_bytes(&fused.trace_key))
            .max(module.glwe_ci_key_encrypt_sk_tmp_bytes(&fused.embed_key));
            return linear.max(self.secret_bytes::<BE>() + ci_keys);
        }
        match &self.conversion_keys {
            Some((trace, embed)) => {
                let ci_keys =
                    <Module<BE> as GLWETensorKeyEncryptSk<BE, ConjugateInvariant>>::glwe_tensor_key_encrypt_sk_tmp_bytes(
                        module,
                        &self.tensor_key,
                    )
                    .max(module.glwe_ci_key_encrypt_sk_tmp_bytes(trace))
                    .max(module.glwe_ci_key_encrypt_sk_tmp_bytes(embed));
                linear.max(self.secret_bytes::<BE>() + ci_keys)
            }
            None => linear
                .max(<Module<BE> as GLWETensorKeyEncryptSk<BE>>::glwe_tensor_key_encrypt_sk_tmp_bytes(module, &self.tensor_key)),
        }
    }

    /// Scratch of [`BootstrappingKeySet::prepare`] and [`BootstrappingKeySet::transfer_and_prepare`]
    /// for these layouts: the preparation of each key, beside the copy of it the latter carves,
    /// which the former leaves unused.
    pub fn prepare_tmp_bytes<BE>(&self, module: &Module<BE>) -> usize
    where
        BE: Backend,
        Module<BE>: GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWETensorKeyPreparedFactory<BE>
            + GLWECIKeyPreparedFactory<BE>
            + GLWEDirectLinear<BE>
            + GLWEKeyswitchBatch<BE>
            + GLWECIWeightedConversion<BE>
            + CKKSEncodingHostOps<BE, f64>
            + GLWEBytesOf<BE>
            + GGLWEBytesOf<BE>,
        Module<BE>: GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    {
        // Each key's preparation, beside the copy [`BootstrappingKeySet::transfer_and_prepare`]
        // moves it into.
        let moved = |layout: &dyn GGLWEInfos| BE::scratch_aligned(module.gglwe_bytes_of_from_infos(&layout));
        let mut bytes = 0;
        for layout in self.rotation_key_layouts() {
            bytes = bytes.max(moved(&layout) + module.glwe_automorphism_key_prepare_tmp_bytes(&layout));
        }
        for layout in self.raise_key_layouts() {
            bytes = bytes.max(moved(&layout) + module.glwe_switching_key_prepare_tmp_bytes(&layout));
        }
        if self.grouped_first_factor_batch
            && let Some(ff) = &self.first_factor_key
        {
            bytes = bytes.max(moved(ff) + module.glwe_keyswitch_batch_prepare_row_tmp_bytes(ff));
        }
        for stage in &self.direct_s2c_stages {
            let moved_stage = BE::scratch_aligned(BE::mat_znx_bytes_of(
                stage.n.as_usize(),
                stage.num_rows(),
                1,
                stage.rank.as_usize() + 1,
                stage.key_limbs,
            ));
            bytes = bytes.max(moved_stage + module.glwe_direct_linear_stage_prepare_tmp_bytes(stage));
        }
        if let Some(fused) = &self.fused_ci_conversion {
            let n_wide = fused.embed_key.n().as_usize();
            let int_poly = BE::scratch_aligned(BE::scalar_znx_bytes_of(n_wide, 1));
            let encode_pt = <Module<BE> as CKKSEncodingHostOps<BE, f64>>::ckks_encoding_host_tmp_bytes(module, n_wide / 2);
            return bytes
                .max(encode_pt)
                .max(int_poly + moved(&fused.trace_key) + module.glwe_ci_weighted_trace_prepare_term_tmp_bytes(&fused.trace_key))
                .max(int_poly + moved(&fused.embed_key) + module.glwe_ci_weighted_embed_prepare_tmp_bytes(&fused.embed_key))
                .max(
                    moved(&self.tensor_key)
                        + <Module<BE> as GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>>::glwe_tensor_key_prepare_tmp_bytes(
                            module,
                            &self.tensor_key,
                        ),
                );
        }
        match &self.conversion_keys {
            Some((trace, embed)) => bytes
                .max(moved(trace) + module.glwe_ci_key_prepare_tmp_bytes(trace))
                .max(moved(embed) + module.glwe_ci_key_prepare_tmp_bytes(embed))
                .max(
                    moved(&self.tensor_key)
                        + <Module<BE> as GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>>::glwe_tensor_key_prepare_tmp_bytes(
                            module,
                            &self.tensor_key,
                        ),
                ),
            None => bytes.max(
                moved(&self.tensor_key)
                    + <Module<BE> as GLWETensorKeyPreparedFactory<BE>>::glwe_tensor_key_prepare_tmp_bytes(
                        module,
                        &self.tensor_key,
                    ),
            ),
        }
    }
}

/// Layout of the sparse-secret encapsulation key-switching keys
/// (<https://eprint.iacr.org/2022/024>).
///
/// The compiled recipe is the source of truth for whether encapsulation is
/// enabled and for the ephemeral secret's Hamming weight. This type describes
/// only the physical key-switch layouts. Key generation rejects a layout whose
/// optional presence disagrees with the recipe, here or for `sparseToDense`.
#[derive(Clone, Copy, Debug)]
pub struct EncapsulationKeysLayout {
    /// `denseToSparse` key layout (sized at the input modulus).
    pub dense_to_sparse: GLWESwitchingKeyLayout,
    /// `sparseToDense` key layout, or `None` when the first `CoeffsToSlots`
    /// factor is applied on the raise. Its keys switch each rotation group to
    /// the dense secret, and this key is unused. With a row offset, its switch
    /// is the raise itself: its rows sit under the raised ciphertext and end at
    /// the bootstrap modulus, so it covers only the raised ciphertext's
    /// [`BootstrappingPlan::raised_window`](crate::layouts::BootstrappingPlan::raised_window)
    /// bits. Without one, it switches the raised ciphertext at the whole bootstrap modulus.
    pub sparse_to_dense: Option<GLWESwitchingKeyLayout>,
}

impl<BE: Backend, F> BootstrappingContextPrepared<BE, F> {
    /// Generates the **unprepared** [`BootstrappingKeySet`] for `sk_dense`.
    ///
    /// The keys are encrypted but **not preprocessed** (see the [module
    /// docs](self#unprepared-vs-prepared)): call [`BootstrappingKeySet::prepare`]
    /// (or prepare on the fly) before running the pipeline.
    ///
    /// The rotation keys cover the union of the Galois elements of the compiled
    /// `CoeffsToSlots` (and its high-precision bypass, if any) and `SlotsToCoeffs`
    /// matrices; the conjugation key is the Galois-element-`−1` automorphism; the
    /// tensor key relinearizes EvalMod; and, when the compiled recipe enables
    /// sparse-secret encapsulation, a fresh sparse ephemeral secret is sampled
    /// from `source_xs` at the recipe's Hamming weight and the two encapsulation
    /// key-switching keys are derived from `sk_dense`. On a replicated layout the rotation keys are those of its
    /// traces, maps and packed rotation ([`BootstrappingPlan::galois_elements`]).
    ///
    /// With EvalMod on the conjugate-invariant ring, a conjugate-invariant secret of the
    /// dense secret's Hamming weight and degree `N`, sampled after the raise keys, has the
    /// tensor key; the trace and embedding keys switch between it and the dense secret
    /// lifted to `s(X²)`, of degree `2N`, the degree of `module`, which also serves the
    /// bootstrap's degree `N`.
    ///
    /// [`BootstrappingKeysLayout::generate_tmp_bytes`] sizes `scratch`, which holds the
    /// ephemeral sparse secret with encapsulation, the rotated raise secret with
    /// first-factor keys and the conjugate-invariant secret, and which is wiped before
    /// returning. The sparse and conjugate-invariant secrets stay out of the returned
    /// key set. Their [`Distribution::ENCAPSULATED`] tag precludes use for a public
    /// key or serialization.
    ///
    /// A capture tap can retain sampled columns before the working copies receive
    /// that tag. The tap must protect any copies as secrets and erase them after use.
    ///
    /// # Errors
    ///
    /// [`InvalidOperand`](crate::CKKSCompositionError::InvalidOperand) before any draw: with
    /// EvalMod on the standard ring, for conversion key layouts, and on the conjugate-invariant
    /// ring, for missing conversion key layouts, a dense secret not of fixed-weight ternary
    /// law, or a module of another degree than twice the secret's. Either ring refuses a sparse
    /// secret whose weight exceeds its degree. [`InvalidPlan`](crate::CKKSCompositionError::InvalidPlan)
    /// before any draw for a secret of another degree than the one the plan's transforms fill or its replicated layout
    /// states. An error, before any draw or scratch write, for a layout of other keys than the recipe's or an arena
    /// below [`BootstrappingKeysLayout::generate_tmp_bytes`].
    #[expect(
        clippy::too_many_arguments,
        reason = "key generation takes the module, the secret, the layout, three sources and a scratch arena"
    )]
    pub fn generate_keys(
        &self,
        module: &Module<BE>,
        sk_dense: &BackendGLWESecret<BE>,
        layout: &BootstrappingKeysLayout,
        source_xs: &mut Source,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>>
    where
        BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<f64, Standard>,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
            + CyclotomicOrder
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWESecretSampling<BE>
            + VecZnxAutomorphism<BE>
            + VecZnxSwitchRing<BE>
            + GLWECIKeyEncryptSk<BE>
            + GLWEDirectLinear<BE>,
        Module<BE>: GLWETensorKeyEncryptSk<BE, ConjugateInvariant> + GLWESecretSampling<BE, ConjugateInvariant>,
    {
        self.plan
            .generate_keys(module, sk_dense, layout, source_xs, source_xe, source_xa, scratch)
    }
}

impl BootstrappingPlan {
    /// [`BootstrappingContextPrepared::generate_keys`] from the plan alone, for a key
    /// owner that does not compile the context: the client of an evaluation on
    /// another backend. The keys are those the compiled context generates.
    /// Security validation is separate. Use `layout.validate_security_128(plan.secrets(dense))`
    /// to check the keys at the degrees of both secrets before generation.
    #[expect(
        clippy::too_many_arguments,
        reason = "key generation takes the module, the secret, the layout, three sources and a scratch arena"
    )]
    pub fn generate_keys<BE>(
        &self,
        module: &Module<BE>,
        sk_dense: &BackendGLWESecret<BE>,
        layout: &BootstrappingKeysLayout,
        source_xs: &mut Source,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>>
    where
        BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<f64, Standard>,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
            + CyclotomicOrder
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWESecretSampling<BE>
            + VecZnxAutomorphism<BE>
            + VecZnxSwitchRing<BE>
            + GLWECIKeyEncryptSk<BE>
            + GLWEDirectLinear<BE>,
        Module<BE>: GLWETensorKeyEncryptSk<BE, ConjugateInvariant> + GLWESecretSampling<BE, ConjugateInvariant>,
    {
        // The cyclotomic order of the secret's degree, which the module may exceed.
        let order = crate::operand_cyclotomic_order::<_, Standard>("generate_keys", module, sk_dense.n().as_usize())?;
        let n = sk_dense.n().as_usize();
        let recipe = self.key_recipe(n, order)?;
        recipe.generate_keys(module, sk_dense, layout, source_xs, source_xe, source_xa, scratch)
    }

    /// The keys [`Self::generate_keys`] returns for `layout`, allocated and unfilled: what a holder of keys generated
    /// elsewhere reads them into ([`ReaderFrom`]). `module` serves the degree of the keys, twice the secret's with
    /// EvalMod on the conjugate-invariant ring.
    ///
    /// # Errors
    ///
    /// [`InvalidOperand`](crate::CKKSCompositionError::InvalidOperand) for conversion key layouts with EvalMod on the
    /// standard ring, for none on the conjugate-invariant ring, and for a module below the degree of the keys. As
    /// [`Self::generate_keys`] for a plan that does not fit the degree and for a layout of other keys than the
    /// recipe's.
    pub fn alloc_keys<BE>(
        &self,
        module: &Module<BE>,
        layout: &BootstrappingKeysLayout,
    ) -> Result<BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>>
    where
        BE: Backend,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + CyclotomicOrder,
    {
        let n = layout.tensor_key.n().as_usize();
        let order = crate::operand_cyclotomic_order::<_, Standard>("alloc_keys", module, n)?;
        let recipe = self.key_recipe(n, order)?;
        recipe.check_layout("alloc_keys", module, layout)?;
        Ok(recipe.alloc_keys(module, layout))
    }

    /// The keys' recipe, on a ring of degree `n`, whose slots, or those of the subring of the gap, both transforms must
    /// fill, as compiling the context checks.
    pub(crate) fn key_recipe(&self, n: usize, cyclotomic_order: i64) -> Result<KeyRecipe> {
        let log_n = n.ilog2() as usize;
        // The plan's own degree check first: on a replicated layout it names the degree the plan states.
        self.check_log_gap(log_n)?;
        for dft in [self.coeffs_to_slots(), self.slots_to_coeffs()] {
            crate::layouts::dft::check_dft_fits(dft, log_n)?;
        }
        Ok(KeyRecipe::new(
            self.galois_elements(log_n, cyclotomic_order).into_iter().collect(),
            self.first_factor_galois(log_n),
            self.sparse_secret_hamming_weight(),
            self.eval_mod_ring(),
            cyclotomic_order,
            self.log_secret_gap(),
            self.s2c_direct(),
            self.slots_to_coeffs().clone(),
            self.grouped_public_fft_raise(),
            self.input_log_amplify(),
            self.eval_mod().log_msg_ratio,
            log_n,
        ))
    }
}

/// What the keys of a bootstrap depend on, read from its plan, by the client and the compiled
/// context alike.
pub(crate) struct KeyRecipe {
    /// Galois elements of the homomorphic DFTs and of the bypass, and
    /// conjugation with EvalMod on the standard ring.
    galois_elements: BTreeSet<i64>,
    /// Galois elements of the diagonals of a first CoeffsToSlots factor left to the raise.
    first_factor_galois: Vec<i64>,
    sparse_secret_hamming_weight: Option<usize>,
    eval_mod_ring: EvalModRing,
    cyclotomic_order: i64,
    log_secret_gap: usize,
    s2c_direct: bool,
    slots_to_coeffs: DFTPlan,
    grouped_public_fft_raise: bool,
    input_log_amplify: usize,
    log_msg_ratio: usize,
    log_n: usize,
}

impl KeyRecipe {
    #[expect(clippy::too_many_arguments, reason = "internal key recipe constructor")]
    fn new(
        mut galois_elements: BTreeSet<i64>,
        first_factor_galois: Vec<i64>,
        sparse_secret_hamming_weight: Option<usize>,
        eval_mod_ring: EvalModRing,
        cyclotomic_order: i64,
        log_secret_gap: usize,
        s2c_direct: bool,
        slots_to_coeffs: DFTPlan,
        grouped_public_fft_raise: bool,
        input_log_amplify: usize,
        log_msg_ratio: usize,
        log_n: usize,
    ) -> Self {
        // Conjugation, for the split forward transform.
        if eval_mod_ring == EvalModRing::Standard {
            galois_elements.insert(-1);
        }
        Self {
            galois_elements,
            first_factor_galois,
            sparse_secret_hamming_weight,
            eval_mod_ring,
            cyclotomic_order,
            log_secret_gap,
            s2c_direct,
            slots_to_coeffs,
            grouped_public_fft_raise,
            input_log_amplify,
            log_msg_ratio,
            log_n,
        }
    }

    fn is_fused_ci(&self) -> bool {
        matches!(
            self.eval_mod_ring,
            EvalModRing::ConjugateInvariant {
                pre: CIConversion::FusedButterfly { .. },
                ..
            }
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "key generation takes the module, the secret, the layout, three sources and a scratch arena"
    )]
    fn generate_keys<BE>(
        &self,
        module: &Module<BE>,
        sk_dense: &BackendGLWESecret<BE>,
        layout: &BootstrappingKeysLayout,
        source_xs: &mut Source,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>>
    where
        BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<f64, Standard>,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWESecretSampling<BE>
            + VecZnxAutomorphism<BE>
            + VecZnxSwitchRing<BE>
            + GLWECIKeyEncryptSk<BE>
            + GLWEDirectLinear<BE>,
        Module<BE>: GLWETensorKeyEncryptSk<BE, ConjugateInvariant> + GLWESecretSampling<BE, ConjugateInvariant>,
    {
        let refuse = |reason: &str| -> anyhow::Error {
            CKKSCompositionError::InvalidOperand {
                op: "generate_keys",
                reason: reason.into(),
            }
            .into()
        };
        if let Some(weight) = self.sparse_secret_hamming_weight
            && weight > (sk_dense.n().as_usize() >> self.log_secret_gap)
        {
            return Err(refuse("the sparse secret weight exceeds its subring degree"));
        }
        let ci_hamming_weight = if self.eval_mod_ring == EvalModRing::Standard {
            None
        } else {
            let has_ci_layout = if self.is_fused_ci() {
                layout.fused_ci_conversion.is_some()
            } else {
                layout.conversion_keys.is_some()
            };
            let (true, Distribution::TernaryFixed(hamming_weight)) = (has_ci_layout, *sk_dense.dist()) else {
                return Err(refuse(
                    "EvalMod on the CI ring takes conversion key layouts and a fixed-weight ternary dense secret",
                ));
            };
            if 2 * sk_dense.n().as_usize() != module.n() {
                return Err(refuse(
                    "EvalMod on the CI ring takes a module of twice the degree of the dense secret",
                ));
            }
            Some(hamming_weight)
        };
        self.check_layout("generate_keys", module, layout)?;
        anyhow::ensure!(
            scratch.available() >= layout.generate_tmp_bytes(module),
            "generate_keys: scratch below its query"
        );

        let mut keys = self.alloc_keys(module, layout);
        self.encrypt_linear_keys(&mut keys, module, sk_dense, source_xs, source_xe, source_xa, scratch);
        if self.s2c_direct {
            let diags = build_direct_s2c_diagonals(module, self.log_n, &self.slots_to_coeffs)?;
            let n = 1usize << self.log_n;
            for (stage, (_, host_mat)) in keys.direct_s2c_stages.iter_mut().zip(diags) {
                let num_rows = stage.layout().num_rows();
                scratch.scope(|scratch| {
                    let mat_bytes = BE::mat_znx_bytes_of(n, num_rows, 1, 1, 1);
                    let (mut region, mut rest) = scratch.take_region(mat_bytes);
                    BE::copy_host_to_view(&mut region, host_mat.data().as_ref());
                    let mat_ref =
                        MatZnx::<BE::BufRef<'_>, i64, Standard>::from_data(BE::view_ref_mut(&region), n, num_rows, 1, 1, 1);
                    module.glwe_direct_linear_stage_encrypt_sk(stage, &mat_ref, sk_dense, source_xe, source_xa, &mut rest);
                });
            }
        }
        if let (Some(hamming_weight), Some(ci_tensor_key)) = (ci_hamming_weight, &mut keys.ci_tensor_key) {
            let (mut sk_ci, mut scratch) = scratch
                .borrow()
                .take_glwe_secret_scratch::<ConjugateInvariant>(sk_dense.n(), sk_dense.rank());
            module.glwe_secret_fill_ternary_hw(&mut sk_ci, hamming_weight, source_xs);
            // Created here and wiped before returning: it backs no public key and is not serialized.
            *sk_ci.dist_mut() = Distribution::ENCAPSULATED("ci-eval-mod");
            module.glwe_tensor_key_encrypt_sk(ci_tensor_key, &sk_ci, source_xe, source_xa, &mut scratch);
            if let Some(fused) = &mut keys.fused_ci_conversion {
                module.glwe_ci_trace_key_encrypt_sk(
                    &mut fused.trace_keys[0],
                    &sk_ci,
                    sk_dense,
                    source_xe,
                    source_xa,
                    &mut scratch,
                );
                {
                    let (mut rotated, mut work) = scratch.borrow().take_glwe_secret_scratch(sk_dense.n(), sk_dense.rank());
                    *rotated.dist_mut() = *sk_dense.dist();
                    let sk_ref = GLWESecretToBackendRef::<BE>::to_backend_ref(sk_dense);
                    for (slot, shift) in [(1usize, 1i64), (2, -1)] {
                        {
                            let src = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Standard>(sk_ref.data());
                            let mut dst = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(rotated.data_mut());
                            let p = galois_at(galois_of_rotation(shift), self.cyclotomic_order);
                            for col in 0..sk_dense.rank().as_usize() {
                                module.vec_znx_automorphism(p, &mut dst, col, &src, col);
                            }
                        }
                        module.glwe_ci_trace_key_encrypt_sk(
                            &mut fused.trace_keys[slot],
                            &sk_ci,
                            &rotated,
                            source_xe,
                            source_xa,
                            &mut work,
                        );
                    }
                }
                module.glwe_ci_embed_key_encrypt_sk(&mut fused.embed_key, &sk_ci, sk_dense, source_xe, source_xa, &mut scratch);
            } else if let Some((trace_key, embed_key)) = &mut keys.conversion_keys {
                module.glwe_ci_trace_key_encrypt_sk(trace_key, &sk_ci, sk_dense, source_xe, source_xa, &mut scratch);
                module.glwe_ci_embed_key_encrypt_sk(embed_key, &sk_ci, sk_dense, source_xe, source_xa, &mut scratch);
            }
        }
        scratch.wipe(layout.generate_tmp_bytes(module));
        Ok(keys)
    }

    /// Refuses a `layout` of other keys than the recipe's, or of conversion keys of a degree `module` does not serve,
    /// as `op`.
    fn check_layout<BE: Backend>(&self, op: &'static str, module: &Module<BE>, layout: &BootstrappingKeysLayout) -> Result<()> {
        let standard = self.eval_mod_ring == EvalModRing::Standard;
        let fused = self.is_fused_ci();
        if standard {
            if layout.conversion_keys.is_some() || layout.fused_ci_conversion.is_some() {
                return Err(CKKSCompositionError::InvalidOperand {
                    op,
                    reason: "conversion key layouts serve EvalMod on the conjugate-invariant ring only".into(),
                }
                .into());
            }
        } else if fused {
            if layout.fused_ci_conversion.is_none() || layout.conversion_keys.is_some() {
                return Err(CKKSCompositionError::InvalidOperand {
                    op,
                    reason: "FusedButterfly EvalMod on the CI ring takes fused_ci_conversion and no plain conversion_keys".into(),
                }
                .into());
            }
            let fc = layout.fused_ci_conversion.as_ref().unwrap();
            crate::ensure_operand_degrees(op, module, [fc.trace_key.n(), fc.embed_key.n()])?;
        } else {
            if layout.conversion_keys.is_none() || layout.fused_ci_conversion.is_some() {
                return Err(CKKSCompositionError::InvalidOperand {
                    op,
                    reason: "EvalMod on the conjugate-invariant ring takes conversion key layouts".into(),
                }
                .into());
            }
            if let Some((trace, _)) = &layout.conversion_keys {
                crate::ensure_operand_degrees(op, module, [trace.n()])?;
            }
        }

        let encapsulated = self.sparse_secret_hamming_weight.is_some();
        anyhow::ensure!(
            encapsulated == layout.encapsulation.is_some(),
            "bootstrapping key layout encapsulation does not match the compiled recipe (expected {}, got {})",
            encapsulated,
            layout.encapsulation.is_some()
        );

        let first_factor_galois = &self.first_factor_galois;
        anyhow::ensure!(
            first_factor_galois.is_empty() == layout.first_factor_key.is_none(),
            "bootstrapping key layout has {} first-factor key layout, the compiled recipe has {} first-factor keys",
            if layout.first_factor_key.is_some() { "a" } else { "no" },
            first_factor_galois.len()
        );
        anyhow::ensure!(
            layout.grouped_first_factor_batch == self.grouped_public_fft_raise,
            "bootstrapping key layout grouped_first_factor_batch ({}) disagrees with recipe ({})",
            layout.grouped_first_factor_batch,
            self.grouped_public_fft_raise
        );
        if let Some(encaps) = &layout.encapsulation {
            anyhow::ensure!(
                encaps.sparse_to_dense.is_some() == first_factor_galois.is_empty(),
                "bootstrapping key layout {} a sparse-to-dense key, which the recipe uses only without the first factor on the raise",
                if encaps.sparse_to_dense.is_some() { "has" } else { "lacks" }
            );
        }

        anyhow::ensure!(
            layout.direct_s2c_stages.is_empty() == !self.s2c_direct,
            "bootstrapping key layout direct_s2c_stages presence disagrees with recipe s2c_direct={}",
            self.s2c_direct
        );
        if self.s2c_direct {
            let expected_galois = self.slots_to_coeffs.diagonal_galois(self.log_n);
            anyhow::ensure!(
                layout.direct_s2c_stages.len() == expected_galois.len(),
                "direct S2C stage count ({}) does not match plan ({})",
                layout.direct_s2c_stages.len(),
                expected_galois.len()
            );
            for (stage, expected) in layout.direct_s2c_stages.iter().zip(&expected_galois) {
                let want: Vec<i64> = expected.iter().map(|&g| galois_at(g, self.cyclotomic_order)).collect();
                anyhow::ensure!(
                    stage.galois_elements == want,
                    "direct S2C stage Galois elements do not match plan"
                );
            }
        }

        anyhow::ensure!(
            layout.rotation_keys.keys().eq(&self.galois_elements),
            "bootstrapping key layout has rotation keys of Galois elements {:?}, the compiled recipe uses {:?}",
            layout.rotation_keys.keys().collect::<Vec<_>>(),
            self.galois_elements
        );
        Ok(())
    }

    /// The keys [`Self::generate_keys`] returns for a `layout` [`Self::check_layout`] accepts, allocated and unfilled.
    fn alloc_keys<BE>(
        &self,
        module: &Module<BE>,
        layout: &BootstrappingKeysLayout,
    ) -> BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>
    where
        BE: Backend,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>,
    {
        let standard = self.eval_mod_ring == EvalModRing::Standard;
        let switching_key = |key: &GLWESwitchingKeyLayout| module.glwe_switching_key_alloc_from_infos(key);
        BootstrappingKeySet {
            rotation_keys: layout
                .rotation_keys
                .iter()
                .map(|(&p, key)| (p, module.glwe_automorphism_key_alloc_from_infos(key)))
                .collect(),
            tensor_key: standard.then(|| module.glwe_tensor_key_alloc_from_infos(&layout.tensor_key)),
            ci_tensor_key: (!standard)
                .then(|| module.glwe_tensor_key_alloc_from_infos::<_, ConjugateInvariant>(&layout.tensor_key)),
            encapsulation_keys: layout.encapsulation.as_ref().map(|keys| EncapsulationKeys {
                dense_to_sparse: switching_key(&keys.dense_to_sparse),
                sparse_to_dense: keys.sparse_to_dense.as_ref().map(switching_key),
                log_secret_gap: self.log_secret_gap,
            }),
            first_factor_keys: layout
                .first_factor_key
                .iter()
                .flat_map(|key| self.first_factor_galois.iter().map(|&galois| (galois, switching_key(key))))
                .collect(),
            conversion_keys: layout.conversion_keys.as_ref().map(|(trace, embed)| {
                (
                    module.glwe_ci_trace_key_alloc_from_infos(trace),
                    module.glwe_ci_embed_key_alloc_from_infos(embed),
                )
            }),
            direct_s2c_stages: layout
                .direct_s2c_stages
                .iter()
                .map(|stage| GLWEDirectLinearStage::alloc_backend::<BE>(stage))
                .collect(),
            grouped_first_factor_batch: layout.grouped_first_factor_batch,
            fused_ci_conversion: layout.fused_ci_conversion.as_ref().map(|fc| FusedCIConversionKeys {
                trace_keys: [
                    module.glwe_ci_trace_key_alloc_from_infos(&fc.trace_key),
                    module.glwe_ci_trace_key_alloc_from_infos(&fc.trace_key),
                    module.glwe_ci_trace_key_alloc_from_infos(&fc.trace_key),
                ],
                embed_key: module.glwe_ci_embed_key_alloc_from_infos(&fc.embed_key),
                pre_log_delta: fc.pre_log_delta,
                post_log_delta: fc.post_log_delta,
                input_log_amplify: self.input_log_amplify,
                log_msg_ratio: self.log_msg_ratio,
            }),
        }
    }

    /// Encrypts in `keys` those of [`Self::generate_keys`] common to both rings, and the tensor key of the standard
    /// ring.
    #[expect(
        clippy::too_many_arguments,
        reason = "key generation takes the keys, the secret, three sources and a scratch arena"
    )]
    fn encrypt_linear_keys<BE>(
        &self,
        keys: &mut BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>,
        module: &Module<BE>,
        sk_dense: &BackendGLWESecret<BE>,
        source_xs: &mut Source,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWESecretSampling<BE>
            + VecZnxAutomorphism<BE>
            + VecZnxSwitchRing<BE>,
    {
        let (order, first_factor_galois) = (self.cyclotomic_order, &self.first_factor_galois);
        let BootstrappingKeySet {
            rotation_keys,
            tensor_key,
            encapsulation_keys,
            first_factor_keys,
            ..
        } = keys;

        let mut rotation_keys: Vec<_> = rotation_keys.iter_mut().collect();
        rotation_keys.sort_unstable_by_key(|&(&p, _)| p);
        for (&p, atk) in rotation_keys {
            module.glwe_automorphism_key_encrypt_sk(atk, p, sk_dense, source_xe, source_xa, scratch);
        }

        // Tensor (relinearization) key for EvalMod's ct×ct squaring.
        if let Some(key) = tensor_key {
            module.glwe_tensor_key_encrypt_sk(key, sk_dense, source_xe, source_xa, scratch);
        }

        // First-factor keys: each diagonal's term is rotated with no key, which leaves
        // it under the rotated raise secret, then switched to the dense secret.
        let mut first_factor = |sk_raise: &GLWESecretBackendRef<'_, BE>,
                                source_xe: &mut Source,
                                source_xa: &mut Source,
                                scratch: &mut ScratchArena<'_, BE>| {
            if first_factor_galois.is_empty() {
                return;
            }
            let rank = sk_raise.rank();
            let (mut sk_rotated, mut scratch) = scratch.borrow().take_glwe_secret_scratch(sk_raise.n(), rank);
            *sk_rotated.dist_mut() = *sk_raise.dist();
            for &galois in first_factor_galois {
                {
                    let sk = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Standard>(sk_raise.data());
                    let mut res = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(sk_rotated.data_mut());
                    for col in 0..rank.as_usize() {
                        module.vec_znx_automorphism(galois_at(galois, order), &mut res, col, &sk, col);
                    }
                }
                let key = first_factor_keys
                    .get_mut(&galois)
                    .expect("the set holds a key per first-factor rotation group");
                module.glwe_switching_key_encrypt_sk(key, &sk_rotated, sk_dense, source_xe, source_xa, &mut scratch);
            }
        };

        // Sparse-secret encapsulation key-switching keys.
        match (self.sparse_secret_hamming_weight, encapsulation_keys) {
            (Some(hamming_weight), Some(keys)) => {
                let (mut sk_sparse, mut scratch) = scratch.borrow().take_glwe_secret_scratch(sk_dense.n(), sk_dense.rank());
                if keys.log_secret_gap == 0 {
                    module.glwe_secret_fill_ternary_hw(&mut sk_sparse, hamming_weight, source_xs);
                } else {
                    let rank = sk_dense.rank();
                    // The secret of the subring, `s(X^g)`: its weight is spent on the subring's coefficients.
                    let subring = (sk_dense.n().as_usize() >> keys.log_secret_gap).into();
                    {
                        let scratch = scratch.borrow();
                        let (mut sk_subring, _) = scratch.take_glwe_secret_scratch(subring, rank);
                        module.glwe_secret_fill_ternary_hw(&mut sk_subring, hamming_weight, source_xs);
                        let sk_subring = GLWESecretToBackendRef::<BE>::to_backend_ref(&sk_subring);
                        let sk = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Standard>(sk_subring.data());
                        let mut res = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(sk_sparse.data_mut());
                        for col in 0..rank.as_usize() {
                            module.vec_znx_switch_ring(&mut res, col, &sk, col);
                        }
                    }
                }
                *sk_sparse.dist_mut() = Distribution::ENCAPSULATED("sparse-encapsulation");

                module.glwe_switching_key_encrypt_sk(
                    &mut keys.dense_to_sparse,
                    sk_dense,
                    &sk_sparse,
                    source_xe,
                    source_xa,
                    &mut scratch,
                );
                if let Some(key) = &mut keys.sparse_to_dense {
                    module.glwe_switching_key_encrypt_sk(key, &sk_sparse, sk_dense, source_xe, source_xa, &mut scratch);
                }
                // The raise runs under the sparse secret: so do the first factor's products.
                first_factor(
                    &GLWESecretToBackendRef::<BE>::to_backend_ref(&sk_sparse),
                    source_xe,
                    source_xa,
                    &mut scratch,
                );
            }
            (None, None) => first_factor(
                &GLWESecretToBackendRef::<BE>::to_backend_ref(sk_dense),
                source_xe,
                source_xa,
                scratch,
            ),
            _ => unreachable!("recipe/layout encapsulation mismatch validated above"),
        }
    }
}

impl<D: Data> BootstrappingKeySet<D, i64> {
    /// [`Self::prepare`] for keys held by another backend: each key is moved
    /// into `module`'s storage, prepared there, and its moved copy dropped
    /// before the next one, so that one unprepared key at most is resident.
    /// `scratch` holds [`BootstrappingKeysLayout::prepare_tmp_bytes`].
    ///
    /// # Errors
    ///
    /// Returns an error if encoding deterministic fused CI diagonal plaintexts fails.
    pub fn transfer_and_prepare<BE>(
        &self,
        module: &Module<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingKeysPrepared<BE::OwnedBuf, BE>>
    where
        D: CopyToHost,
        BE: Backend<ZnxWord = i64>,
        Module<BE>: GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWETensorKeyPreparedFactory<BE>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWECIKeyPreparedFactory<BE>
            + GLWEDirectLinear<BE>
            + GLWEKeyswitchBatch<BE>
            + GLWECIWeightedConversion<BE>
            + CKKSEncodingOps<BE, f64>,
        Module<BE>: GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    {
        let mut rotation_keys = HashMap::with_capacity(self.rotation_keys.len());
        for (&p, atk) in &self.rotation_keys {
            let (matrix, mut rest) = scratch.borrow().take_gglwe_scratch(atk);
            let moved = MovedKey::of(atk, matrix, atk.p(), (atk.n(), atk.n()));
            let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(atk);
            module.glwe_automorphism_key_prepare(&mut prepared, &moved, &mut rest);
            rotation_keys.insert(p, prepared);
        }

        let tensor_key = self.tensor_key.as_ref().map(|key| {
            let (mut moved, mut scratch) = scratch.borrow().take_gglwe_scratch(key);
            key.transfer_into(&mut moved);
            let mut prepared = module.glwe_tensor_key_prepared_alloc_from_infos(key);
            module.glwe_tensor_key_prepare(&mut prepared, &moved, &mut scratch);
            prepared
        });
        let ci_tensor_key = self.ci_tensor_key.as_ref().map(|key| {
            let (mut moved, mut scratch) = scratch.borrow().take_gglwe_scratch::<_, ConjugateInvariant>(key);
            key.transfer_into(&mut moved);
            let mut prepared =
                <Module<BE> as GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>>::glwe_tensor_key_prepared_alloc_from_infos(
                    module, key,
                );
            module.glwe_tensor_key_prepare(&mut prepared, &moved, &mut scratch);
            prepared
        });

        let mut switching = |key: &GLWESwitchingKey<D, i64>| {
            let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(key);
            prepare_moved_switching_key(module, &mut prepared, key, scratch);
            prepared
        };
        let encapsulation_keys = self.encapsulation_keys.as_ref().map(|keys| keys.map(&mut switching));
        let (first_factor_keys, first_factor_batch) = if self.grouped_first_factor_batch && !self.first_factor_keys.is_empty() {
            let mut ordered: Vec<(i64, &GLWESwitchingKey<D, i64>)> =
                self.first_factor_keys.iter().map(|(&g, k)| (g, k)).collect();
            let slots = ordered[0].1.n().as_usize() / 2;
            ordered.sort_unstable_by_key(|&(g, _)| galois_rotation(g, slots));
            let key_layout = GLWESwitchingKeyLayout::from(ordered[0].1.gglwe_layout());
            let mut batch = module.glwe_keyswitch_batch_prepared_alloc(&key_layout, ordered.len());
            for (row, (_, key)) in ordered.into_iter().enumerate() {
                scratch.scope(|scratch| {
                    let (mut moved, mut rest) = scratch.take_gglwe_scratch(key);
                    key.transfer_into(&mut moved);
                    module.glwe_keyswitch_batch_prepare_row(&mut batch, row, &moved.to_backend_ref(), &mut rest);
                });
            }
            (HashMap::new(), Some(batch))
        } else {
            (
                self.first_factor_keys
                    .iter()
                    .map(|(&rotation, key)| (rotation, switching(key)))
                    .collect(),
                None,
            )
        };

        let mut direct_s2c_stages = Vec::with_capacity(self.direct_s2c_stages.len());
        for stage in &self.direct_s2c_stages {
            let sl = stage.layout();
            let mut prep = module.glwe_direct_linear_stage_prepared_alloc(sl);
            let mat_bytes = BE::mat_znx_bytes_of(sl.n.as_usize(), sl.num_rows(), 1, sl.rank.as_usize() + 1, sl.key_limbs);
            let mut host_bytes = vec![0u8; mat_bytes];
            stage.data().data().copy_to_host(&mut host_bytes);
            scratch.scope(|scratch| {
                let (mut region, mut rest) = scratch.take_region(mat_bytes);
                BE::copy_host_to_view(&mut region, &host_bytes);
                let mat_ref = MatZnx::<BE::BufRef<'_>, i64, Standard>::from_data(
                    BE::view_ref_mut(&region),
                    sl.n.as_usize(),
                    sl.num_rows(),
                    1,
                    sl.rank.as_usize() + 1,
                    sl.key_limbs,
                );
                let stage_ref = GLWEDirectLinearStageBackendRef::from_parts(sl, mat_ref);
                module.glwe_direct_linear_stage_prepare(&mut prep, &stage_ref, &mut rest);
            });
            direct_s2c_stages.push(prep);
        }

        let (conversion_keys, fused_ci_conversion, fused_ci_meta) = if let Some(fused) = &self.fused_ci_conversion {
            let trace_key_layout = GLWESwitchingKeyLayout::from(fused.trace_keys[0].gglwe_layout());
            let embed_key_layout = GLWESwitchingKeyLayout::from(fused.embed_key.gglwe_layout());
            let n_boot = embed_key_layout.n().as_usize() / 2;
            let base2k = embed_key_layout.base2k();
            let order = 2 * n_boot as i64;
            let trace_layout = GLWECIWeightedTraceLayout {
                key_layout: trace_key_layout,
                galois_elements: vec![
                    1,
                    galois_at(galois_of_rotation(1), order),
                    galois_at(galois_of_rotation(-1), order),
                ],
            };
            let embed_layout = GLWECIWeightedEmbedLayout {
                key_layout: embed_key_layout,
            };
            let mut trace_prep = module.glwe_ci_weighted_trace_prepared_alloc(&trace_layout);
            for (term, (key, shift)) in fused.trace_keys.iter().zip([0i64, 1, -1]).enumerate() {
                let weight_pt = encode_ci_fused_trace_diagonal::<BE, f64>(module, base2k, fused.pre_log_delta, shift, scratch)?;
                with_plaintext_int_poly(&weight_pt, scratch, |weight_int, rest| {
                    let (mut moved, mut rest2) = rest.borrow().take_gglwe_scratch(key);
                    key.transfer_into(&mut moved);
                    module.glwe_ci_weighted_trace_prepare_term(
                        &mut trace_prep,
                        term,
                        &moved.to_backend_ref(),
                        &weight_pt,
                        weight_int,
                        weight_pt.encoded_k().as_usize(),
                        &mut rest2,
                    );
                });
            }
            let post_gain = ci_post_gain(fused.input_log_amplify, fused.log_msg_ratio);
            let post_pt = encode_ci_post_plaintext::<BE, f64>(module, base2k, fused.post_log_delta, post_gain, scratch)?;
            let mut embed_prep = module.glwe_ci_weighted_embed_prepared_alloc(&embed_layout);
            with_plaintext_int_poly(&post_pt, scratch, |weight_int, rest| {
                let (mut moved, mut rest2) = rest.borrow().take_gglwe_scratch(&fused.embed_key);
                fused.embed_key.transfer_into(&mut moved);
                module.glwe_ci_weighted_embed_prepare(
                    &mut embed_prep,
                    &moved.to_backend_ref(),
                    &post_pt,
                    weight_int,
                    post_pt.encoded_k().as_usize(),
                    &mut rest2,
                );
            });
            let meta = FusedCIConversionLayout {
                trace_key: trace_key_layout,
                embed_key: embed_key_layout,
                pre_log_delta: fused.pre_log_delta,
                post_log_delta: fused.post_log_delta,
                input_log_amplify: fused.input_log_amplify,
                log_msg_ratio: fused.log_msg_ratio,
            };
            (None, Some((trace_prep, embed_prep)), Some(meta))
        } else {
            let conv = self.conversion_keys.as_ref().map(|(trace, embed)| {
                let mut trace_key = module.glwe_ci_trace_key_prepared_alloc_from_infos(trace);
                prepare_moved_ci_key(module, &mut trace_key, trace, scratch);
                let mut embed_key = module.glwe_ci_embed_key_prepared_alloc_from_infos(embed);
                prepare_moved_ci_key(module, &mut embed_key, embed, scratch);
                (trace_key, embed_key)
            });
            (conv, None, None)
        };

        let mut keys = BootstrappingKeysPrepared {
            rotation_keys,
            tensor_key,
            ci_tensor_key,
            encapsulation_keys,
            first_factor_keys,
            conversion_keys,
            direct_s2c_stages,
            first_factor_batch,
            fused_ci_conversion,
            fused_ci_meta,
            keys_layout: None,
        };
        keys.keys_layout = keys.read_keys_layout();
        Ok(keys)
    }
}

/// A key's matrix moved into the scratch, with what its preparation reads besides: its Galois
/// element and its degrees.
struct MovedKey<'a, BE: Backend> {
    matrix: GGLWEViewMut<'a, BE>,
    p: i64,
    degrees: (Degree, Degree),
}

impl<'a, BE: Backend> MovedKey<'a, BE> {
    /// `key`'s matrix moved into `matrix`, carved for its layout.
    fn of<K: TransferInto<GGLWEViewMut<'a, BE>>>(
        key: &K,
        mut matrix: GGLWEViewMut<'a, BE>,
        p: i64,
        degrees: (Degree, Degree),
    ) -> Self {
        key.transfer_into(&mut matrix);
        Self { matrix, p, degrees }
    }
}

impl<BE: Backend> GGLWEToBackendRef<BE> for MovedKey<'_, BE> {
    fn to_backend_ref(&self) -> GGLWEBackendRef<'_, BE> {
        self.matrix.to_backend_ref()
    }
}

impl<BE: Backend> GetGaloisElement for MovedKey<'_, BE> {
    fn p(&self) -> i64 {
        self.p
    }
}

impl<BE: Backend> GLWESwitchingKeyDegrees for MovedKey<'_, BE> {
    fn input_degree(&self) -> &Degree {
        &self.degrees.0
    }

    fn output_degree(&self) -> &Degree {
        &self.degrees.1
    }
}

/// Prepares the switching key `key`, held by another backend, into `prepared` through a copy
/// carved from `scratch`.
fn prepare_moved_switching_key<BE, K, R>(module: &Module<BE>, prepared: &mut R, key: &K, scratch: &mut ScratchArena<'_, BE>)
where
    BE: Backend,
    K: GGLWEInfos + GLWESwitchingKeyDegrees + for<'a> TransferInto<GGLWEViewMut<'a, BE>>,
    R: GGLWEPreparedToBackendMut<BE> + GLWESwitchingKeyDegreesMut,
    Module<BE>: GLWESwitchingKeyPreparedFactory<BE>,
{
    let (matrix, mut rest) = scratch.borrow().take_gglwe_scratch(key);
    let moved = MovedKey::of(key, matrix, 0, (*key.input_degree(), *key.output_degree()));
    module.glwe_switching_key_prepare(prepared, &moved, &mut rest);
}

/// [`GLWECIKeyPreparedFactory::glwe_ci_key_prepare`] of `key`, moved into a copy carved from `scratch`.
fn prepare_moved_ci_key<BE, K, M>(
    module: &Module<BE>,
    prepared: &mut GLWECIKeyPrepared<BE::OwnedBuf, BE, M>,
    key: &K,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    K: GGLWEInfos + GLWESwitchingKeyDegrees + for<'a> TransferInto<GGLWEViewMut<'a, BE>>,
    Module<BE>: GLWECIKeyPreparedFactory<BE>,
{
    let (matrix, mut rest) = scratch.borrow().take_gglwe_scratch(key);
    let moved = MovedKey::of(key, matrix, 0, (*key.input_degree(), *key.output_degree()));
    module.glwe_ci_key_prepare(prepared, &moved, &mut rest);
}

/// Switching keys between an input secret of degree `n`, lifted to the bootstrap
/// degree `N` through `X -> X^(N/n)`, and the bootstrap secret. A conjugate-invariant
/// input secret enters embedded, as `a_0 + Σ a_k(X^k - X^(2n-k))` of degree `2n`.
#[derive(Clone, Copy, Debug)]
pub struct RingSwitchKeys<S> {
    /// From the input secret to the bootstrap secret.
    pub inbound: S,
    /// From the bootstrap secret to the input secret.
    pub outbound: S,
}

impl<S: GGLWEInfos> RingSwitchKeys<S> {
    /// Layouts of both keys.
    pub fn gglwe_layout(&self) -> RingSwitchKeys<GGLWELayout> {
        RingSwitchKeys {
            inbound: self.inbound.gglwe_layout(),
            outbound: self.outbound.gglwe_layout(),
        }
    }
}

/// Unprepared ring-switch keys.
pub type RingSwitchKeySet<D, W> = RingSwitchKeys<GLWESwitchingKey<D, W>>;

/// Prepared ring-switch keys.
pub type RingSwitchKeysPrepared<D, BE> = RingSwitchKeys<GLWESwitchingKeyPrepared<D, BE>>;

/// Ring-switch key layouts, at the bootstrap degree.
pub type RingSwitchKeysLayout = RingSwitchKeys<GLWESwitchingKeyLayout>;

impl<D: Data, W: ZnxWord> RingSwitchKeySet<D, W> {
    /// Prepares both keys under the bootstrap module.
    pub fn prepare<BE: Backend>(
        &self,
        module: &Module<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<RingSwitchKeysPrepared<BE::OwnedBuf, BE>>
    where
        GLWESwitchingKey<D, W>: GGLWEToBackendRef<BE> + GLWESwitchingKeyDegrees + GGLWEInfos,
        Module<BE>: GLWESwitchingKeyPreparedFactory<BE>,
    {
        anyhow::ensure!(
            self.inbound.n().as_usize() == module.n() && self.outbound.n().as_usize() == module.n(),
            "invalid ring-switch key degree"
        );
        let mut prepare = |key: &GLWESwitchingKey<D, W>| {
            let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(key);
            module.glwe_switching_key_prepare(&mut prepared, key, scratch);
            prepared
        };
        Ok(RingSwitchKeys {
            inbound: prepare(&self.inbound),
            outbound: prepare(&self.outbound),
        })
    }
}

impl RingSwitchKeysLayout {
    /// Generates both keys between `sk_in`, whose degree divides that of `module`,
    /// and the bootstrap secret `sk`.
    pub fn generate<BE: Backend>(
        &self,
        module: &Module<BE>,
        sk_in: &BackendGLWESecret<BE>,
        sk: &BackendGLWESecret<BE>,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<RingSwitchKeySet<BE::OwnedBuf, BE::ZnxWord>>
    where
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWESwitchingKeyEncryptSk<BE>,
    {
        anyhow::ensure!(sk.n().as_usize() == module.n(), "invalid bootstrap secret degree");
        anyhow::ensure!(
            module.n().is_multiple_of(sk_in.n().as_usize()),
            "the input secret degree must divide the bootstrap degree"
        );
        anyhow::ensure!(
            sk_in.rank().as_usize() == 1 && sk.rank().as_usize() == 1,
            "ring switching requires rank-1 secrets"
        );
        for key in [&self.inbound, &self.outbound] {
            anyhow::ensure!(
                key.n.as_usize() == module.n() && key.rank_in.as_usize() == 1 && key.rank_out.as_usize() == 1,
                "invalid ring-switch key layout"
            );
        }
        let mut encrypt = |layout: GLWESwitchingKeyLayout, sk_in: &BackendGLWESecret<BE>, sk_out: &BackendGLWESecret<BE>| {
            let mut key = module.glwe_switching_key_alloc_from_infos(&layout);
            module.glwe_switching_key_encrypt_sk(&mut key, sk_in, sk_out, source_xe, source_xa, scratch);
            key
        };
        Ok(RingSwitchKeys {
            inbound: encrypt(self.inbound, sk_in, sk),
            outbound: encrypt(self.outbound, sk, sk_in),
        })
    }
}

/// Layouts of the keys a fold takes, which size it before or without them.
#[derive(Clone, Copy, Debug)]
pub struct CKKSFoldKeysLayout {
    /// Ring-switch key layouts, or `None` when the inputs are under the bootstrap
    /// secret at its degree.
    pub ring_switch: Option<RingSwitchKeys<GGLWELayout>>,
    /// Layout of the automorphism keys of the input secret, which split real pairs
    /// and sparse inputs.
    pub automorphism: Option<GGLWELayout>,
}

/// The secrets the keys of a fold are encrypted under, as [`CKKSFoldKeysLayout`] validates
/// them, each at the degree of the ring it lives in: the inputs' degree, or the
/// conjugate-invariant degree for embedded conjugate-invariant inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoldSecrets {
    /// The secret of the inputs.
    pub input: SecretDescription,
    /// The secret of the bootstrapping.
    pub bootstrap: SecretDescription,
}

/// The inbound ring-switch key under the bootstrapping secret, the outbound one and the
/// automorphism keys under the input secret. These keys belong to no preset or plan.
impl ValidateSecurity for CKKSFoldKeysLayout {
    type Secrets = FoldSecrets;

    fn moduli(&self, secrets: &FoldSecrets) -> Vec<Modulus> {
        let mut moduli = Vec::new();
        if let Some(ring_switch) = &self.ring_switch {
            moduli.push(Modulus::of(
                "inbound ring-switch key",
                secrets.bootstrap,
                &ring_switch.inbound,
            ));
            moduli.push(Modulus::of("outbound ring-switch key", secrets.input, &ring_switch.outbound));
        }
        if let Some(automorphism) = &self.automorphism {
            moduli.push(Modulus::of("automorphism key", secrets.input, automorphism));
        }
        moduli
    }
}

#[cfg(test)]
mod tests {
    use std::io::ErrorKind;

    use super::{read_presence, write_presence};

    #[test]
    fn presence_refuses_another_tag_than_the_receivers() {
        for present in [false, true] {
            let mut tag = Vec::new();
            write_presence(present, &mut tag).unwrap();
            assert_eq!(tag, [u8::from(present)]);
            read_presence(present, &mut tag.as_slice()).unwrap();
            for other in [u8::from(!present), 2] {
                let err = read_presence(present, &mut [other].as_slice()).unwrap_err();
                assert_eq!(err.kind(), ErrorKind::InvalidData, "receiver {present}, tag {other}");
            }
        }
    }
}
