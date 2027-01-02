use std::marker::PhantomData;

use poulpy_hal::layouts::{Backend, Data, HostDataRef};

use crate::layouts::GLWESwitchingKeyLayout;

/// Prepared, backend-opaque batch of `num_keys` single-digit (`dnum == 1`) rank-1
/// switching keys sharing `key_layout`, evaluated as one summed dot product
/// `Σ_r DFT(a_r) * K_r` followed by a single inverse transform and normalization.
pub struct GLWEKeyswitchBatchPrepared<D: Data, BE: Backend> {
    pub(crate) key_layout: GLWESwitchingKeyLayout,
    pub(crate) num_keys: usize,
    pub(crate) data: D,
    pub(crate) _marker: PhantomData<BE>,
}

impl<D: Data, BE: Backend> GLWEKeyswitchBatchPrepared<D, BE> {
    pub fn from_data(key_layout: GLWESwitchingKeyLayout, num_keys: usize, data: D) -> Self {
        Self {
            key_layout,
            num_keys,
            data,
            _marker: PhantomData,
        }
    }

    pub fn key_layout(&self) -> &GLWESwitchingKeyLayout {
        &self.key_layout
    }

    pub fn num_keys(&self) -> usize {
        self.num_keys
    }

    pub fn data(&self) -> &D {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut D {
        &mut self.data
    }
}

impl<D: HostDataRef, BE: Backend> GLWEKeyswitchBatchPrepared<D, BE> {
    /// Byte size of the opaque prepared storage.
    pub fn prepared_bytes(&self) -> usize {
        self.data.as_ref().len()
    }
}
