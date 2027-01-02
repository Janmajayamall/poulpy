use std::marker::PhantomData;

use poulpy_hal::layouts::{Backend, Data, HostDataRef};

use crate::layouts::{GGLWEInfos, GLWESwitchingKeyLayout, LWEInfos};

/// Accumulation limb count of a weighted CI conversion (`trace` or `embed`) from `a_size`
/// input limbs to `res_k` output bits at radix `base2k` under `key_layout` of degree `2N`.
///
/// Leaves at least `base2k + log2(2N) + 1` bits below `res_k` (and at least `a_size + 1`
/// limbs), clamped to the valid gadget reach `key_limbs - (dsize - 1)` when the key allows it.
pub fn ci_weighted_acc_limbs(a_size: usize, res_k: usize, key_layout: &GLWESwitchingKeyLayout) -> usize {
    let base2k = key_layout.base2k().as_usize();
    let log_2n = key_layout.n().as_usize().ilog2() as usize;
    let dsize = key_layout.dsize().as_usize();
    let key_limbs = key_layout.size();
    let max_out = key_limbs.saturating_sub(dsize.saturating_sub(1));
    let needed = (res_k + base2k + log_2n).div_ceil(base2k).max(a_size + 1);
    needed.min(max_out)
}

/// Descriptor for a prepared weighted conjugate-invariant trace conversion
/// (`Σ_t trace((D_t * embed(phi_{p_t}(b)), 0) + embed(phi_{p_t}(a_1)) × (D_t * K_t))`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GLWECIWeightedTraceLayout {
    /// Layout of each degree-`2N` trace key `K_t`.
    pub key_layout: GLWESwitchingKeyLayout,
    /// Odd Galois elements `p_t` (`≡ 1 mod 4`, at degree `N`) applied to the input before embedding.
    pub galois_elements: Vec<i64>,
}

impl GLWECIWeightedTraceLayout {
    pub fn num_terms(&self) -> usize {
        self.galois_elements.len()
    }
}

/// Prepared, backend-opaque weighted trace keys (`D_t * K_t` and `D_t` for each term `t`).
pub struct GLWECIWeightedTracePrepared<D: Data, BE: Backend> {
    pub(crate) layout: GLWECIWeightedTraceLayout,
    pub(crate) matrix_data: D,
    pub(crate) body_data: D,
    pub(crate) _marker: PhantomData<BE>,
}

impl<D: Data, BE: Backend> GLWECIWeightedTracePrepared<D, BE> {
    pub fn from_data(layout: GLWECIWeightedTraceLayout, matrix_data: D, body_data: D) -> Self {
        Self {
            layout,
            matrix_data,
            body_data,
            _marker: PhantomData,
        }
    }

    pub fn layout(&self) -> &GLWECIWeightedTraceLayout {
        &self.layout
    }

    pub fn matrix_data(&self) -> &D {
        &self.matrix_data
    }

    pub fn matrix_data_mut(&mut self) -> &mut D {
        &mut self.matrix_data
    }

    pub fn body_data(&self) -> &D {
        &self.body_data
    }

    pub fn body_data_mut(&mut self) -> &mut D {
        &mut self.body_data
    }

    pub fn parts_mut(&mut self) -> (&mut D, &mut D) {
        (&mut self.matrix_data, &mut self.body_data)
    }
}

impl<D: HostDataRef, BE: Backend> GLWECIWeightedTracePrepared<D, BE> {
    /// Byte size of the opaque prepared secret-key matrix storage.
    pub fn prepared_bytes(&self) -> usize {
        self.matrix_data.as_ref().len()
    }
}

/// Descriptor for a prepared weighted conjugate-invariant return embedding
/// (`even((v * ci_embed(b), 0) + ci_embed(a_1) × (v * K_embed))`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GLWECIWeightedEmbedLayout {
    /// Layout of the degree-`2N` embed key `K_embed`.
    pub key_layout: GLWESwitchingKeyLayout,
}

/// Prepared, backend-opaque weighted embed key (`v * K_embed` and `v`).
pub struct GLWECIWeightedEmbedPrepared<D: Data, BE: Backend> {
    pub(crate) layout: GLWECIWeightedEmbedLayout,
    pub(crate) matrix_data: D,
    pub(crate) body_data: D,
    pub(crate) _marker: PhantomData<BE>,
}

impl<D: Data, BE: Backend> GLWECIWeightedEmbedPrepared<D, BE> {
    pub fn from_data(layout: GLWECIWeightedEmbedLayout, matrix_data: D, body_data: D) -> Self {
        Self {
            layout,
            matrix_data,
            body_data,
            _marker: PhantomData,
        }
    }

    pub fn layout(&self) -> &GLWECIWeightedEmbedLayout {
        &self.layout
    }

    pub fn matrix_data(&self) -> &D {
        &self.matrix_data
    }

    pub fn matrix_data_mut(&mut self) -> &mut D {
        &mut self.matrix_data
    }

    pub fn body_data(&self) -> &D {
        &self.body_data
    }

    pub fn body_data_mut(&mut self) -> &mut D {
        &mut self.body_data
    }

    pub fn parts_mut(&mut self) -> (&mut D, &mut D) {
        (&mut self.matrix_data, &mut self.body_data)
    }
}

impl<D: HostDataRef, BE: Backend> GLWECIWeightedEmbedPrepared<D, BE> {
    /// Byte size of the opaque prepared secret-key matrix storage.
    pub fn prepared_bytes(&self) -> usize {
        self.matrix_data.as_ref().len()
    }
}
