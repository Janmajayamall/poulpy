use std::{
    io::{self, Read, Write},
    marker::PhantomData,
};

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{
        Backend, CopyFromHost, CopyToHost, Data, DataView, DataViewMut, HostDataMut, HostDataRef, MatZnx, MatZnxAtBackendMut,
        MatZnxAtBackendRef, MatZnxBackendMut, MatZnxBackendRef, MatZnxToBackendMut, MatZnxToBackendRef, ReaderFrom, Standard,
        TransferInto, WriterTo, ZnxWord, mat_znx_at_backend_mut_from_mut, mat_znx_at_backend_ref_from_ref, transfer_buf_into,
    },
};

use crate::{
    layouts::{Base2K, Degree, GLWE, GLWELayout, Rank, TorusPrecision},
    security::{Modulus, SecretDescription, ValidateSecurity},
};

/// Plain-data descriptor for a direct weighted-key linear stage ([`GLWEDirectLinearStage`]).
///
/// Each row `r` corresponds to a diagonal at Galois element `galois_elements[r]` and encrypts
/// `D_r * phi_{p_r}(s) / 2^(input_limbs * base2k)` under the dense secret at torus precision
/// `key_limbs * base2k`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GLWEDirectLinearStageLayout {
    pub n: Degree,
    pub base2k: Base2K,
    pub rank: Rank,
    /// Input limb count `L` covered by each weighted row.
    pub input_limbs: usize,
    /// Stored limb count `K` of each encrypted row (`row.k() == key_limbs * base2k`).
    pub key_limbs: usize,
    /// Distinct Galois elements (one row per diagonal), in stage order.
    pub galois_elements: Vec<i64>,
}

impl GLWEDirectLinearStageLayout {
    /// Number of diagonals / encrypted rows in this stage.
    pub fn num_rows(&self) -> usize {
        self.galois_elements.len()
    }

    /// Layout of one encrypted row of this stage.
    pub fn row_layout(&self) -> GLWELayout {
        GLWELayout {
            n: self.n,
            base2k: self.base2k,
            k: TorusPrecision((self.key_limbs * self.base2k.as_usize()) as u32),
            rank: self.rank,
        }
    }
}

impl ValidateSecurity for GLWEDirectLinearStageLayout {
    type Secrets = SecretDescription;

    fn moduli(&self, secret: &SecretDescription) -> Vec<Modulus> {
        vec![Modulus::of("direct linear stage key", *secret, &self.row_layout())]
    }
}

/// Unprepared, serializable weighted rows of a direct linear transformation stage.
///
/// Row `r` of `data` holds a rank-`rank` GLWE ciphertext of `key_limbs` limbs encrypting
/// `D_r * phi_{p_r}(s) / 2^(input_limbs * base2k)`.
#[derive(Clone, PartialEq, Eq)]
pub struct GLWEDirectLinearStage<D: Data, W: ZnxWord> {
    pub(crate) layout: GLWEDirectLinearStageLayout,
    pub(crate) data: MatZnx<D, W, Standard>,
}

impl<D: HostDataRef, W: ZnxWord> std::fmt::Debug for GLWEDirectLinearStage<D, W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GLWEDirectLinearStage")
            .field("layout", &self.layout)
            .field("data", &self.data)
            .finish()
    }
}

impl<D: Data, W: ZnxWord> GLWEDirectLinearStage<D, W> {
    /// Descriptor of this stage.
    pub fn layout(&self) -> &GLWEDirectLinearStageLayout {
        &self.layout
    }

    /// Backing `MatZnx` of shape `(rows = num_rows, cols_in = 1, cols_out = rank + 1, size = key_limbs)`.
    pub fn data(&self) -> &MatZnx<D, W, Standard> {
        &self.data
    }

    /// Mutable backing `MatZnx`.
    pub fn data_mut(&mut self) -> &mut MatZnx<D, W, Standard> {
        &mut self.data
    }
}

impl<W: ZnxWord> GLWEDirectLinearStage<AlignedBuf, W> {
    /// Allocates a host-owned, zero-initialized stage matching `layout`.
    pub fn alloc_from_infos(layout: &GLWEDirectLinearStageLayout) -> Self {
        assert!(layout.num_rows() > 0, "direct linear stage must have at least one row");
        assert!(layout.input_limbs > 0, "direct linear stage input_limbs must be nonzero");
        assert!(
            layout.key_limbs >= layout.input_limbs,
            "direct linear stage key_limbs ({}) < input_limbs ({})",
            layout.key_limbs,
            layout.input_limbs
        );
        let bytes = MatZnx::<AlignedBuf, W, Standard>::bytes_of(
            layout.n.as_usize(),
            layout.num_rows(),
            1,
            layout.rank.as_usize() + 1,
            layout.key_limbs,
        );
        let data = MatZnx::<AlignedBuf, W, Standard>::from_data(
            alloc_aligned(bytes),
            layout.n.as_usize(),
            layout.num_rows(),
            1,
            layout.rank.as_usize() + 1,
            layout.key_limbs,
        );
        Self {
            layout: layout.clone(),
            data,
        }
    }
}

impl<D: HostDataRef, W: ZnxWord> GLWEDirectLinearStage<D, W> {
    /// Host view of row `row` as an unprepared GLWE ciphertext.
    pub fn at_view(&self, row: usize) -> GLWE<&[u8], W, Standard> {
        let row_layout = self.layout.row_layout();
        GLWE {
            data: self.data.at(row, 0),
            base2k: row_layout.base2k,
            k: row_layout.k,
            canonical: true,
            noise: None,
            statement: None,
            plaintext_meta: None,
        }
    }
}

impl<D: HostDataMut, W: ZnxWord> GLWEDirectLinearStage<D, W> {
    /// Mutable host view of row `row` as an unprepared GLWE ciphertext.
    pub fn at_view_mut(&mut self, row: usize) -> GLWE<&mut [u8], W, Standard> {
        let row_layout = self.layout.row_layout();
        GLWE {
            data: self.data.at_mut(row, 0),
            base2k: row_layout.base2k,
            k: row_layout.k,
            canonical: true,
            noise: None,
            statement: None,
            plaintext_meta: None,
        }
    }
}

impl<D: Data, W: ZnxWord> GLWEDirectLinearStage<D, W> {
    /// Allocates a backend-owned stage matching `layout`.
    pub fn alloc_backend<BE: Backend<OwnedBuf = D, ZnxWord = W>>(layout: &GLWEDirectLinearStageLayout) -> Self {
        assert!(layout.num_rows() > 0, "direct linear stage must have at least one row");
        assert!(layout.input_limbs > 0, "direct linear stage input_limbs must be nonzero");
        assert!(
            layout.key_limbs >= layout.input_limbs,
            "direct linear stage key_limbs ({}) < input_limbs ({})",
            layout.key_limbs,
            layout.input_limbs
        );
        let bytes = BE::mat_znx_bytes_of(
            layout.n.as_usize(),
            layout.num_rows(),
            1,
            layout.rank.as_usize() + 1,
            layout.key_limbs,
        );
        let buf = BE::alloc_zeroed_bytes(bytes);
        let data = MatZnx::from_data(
            buf,
            layout.n.as_usize(),
            layout.num_rows(),
            1,
            layout.rank.as_usize() + 1,
            layout.key_limbs,
        );
        Self {
            layout: layout.clone(),
            data,
        }
    }

    /// Borrows row `row` as a backend-native `GLWE` view.
    pub fn at_backend<BE: Backend<OwnedBuf = D, ZnxWord = W>>(&self, row: usize) -> GLWE<BE::BufRef<'_>, BE::ZnxWord, Standard> {
        let row_layout = self.layout.row_layout();
        GLWE {
            data: <MatZnx<BE::OwnedBuf, BE::ZnxWord, Standard> as MatZnxAtBackendRef<BE, Standard>>::at_backend(
                &self.data, row, 0,
            ),
            base2k: row_layout.base2k,
            k: row_layout.k,
            canonical: true,
            noise: None,
            statement: None,
            plaintext_meta: None,
        }
    }

    /// Mutably borrows row `row` as a backend-native `GLWE` view.
    pub fn at_backend_mut<BE: Backend<OwnedBuf = D, ZnxWord = W>>(
        &mut self,
        row: usize,
    ) -> GLWE<BE::BufMut<'_>, BE::ZnxWord, Standard> {
        let row_layout = self.layout.row_layout();
        GLWE {
            data: <MatZnx<BE::OwnedBuf, BE::ZnxWord, Standard> as MatZnxAtBackendMut<BE, Standard>>::at_backend_mut(
                &mut self.data,
                row,
                0,
            ),
            base2k: row_layout.base2k,
            k: row_layout.k,
            canonical: true,
            noise: None,
            statement: None,
            plaintext_meta: None,
        }
    }

    pub fn to_backend_ref<BE: Backend<ZnxWord = W>>(&self) -> GLWEDirectLinearStageBackendRef<'_, BE>
    where
        MatZnx<D, W, Standard>: MatZnxToBackendRef<BE, Standard>,
    {
        GLWEDirectLinearStageBackendRef {
            layout: &self.layout,
            data: <MatZnx<D, W, Standard> as MatZnxToBackendRef<BE, Standard>>::to_backend_ref(&self.data),
        }
    }

    pub fn to_backend_mut<BE: Backend<ZnxWord = W>>(&mut self) -> GLWEDirectLinearStageBackendMut<'_, BE>
    where
        MatZnx<D, W, Standard>: MatZnxToBackendMut<BE, Standard>,
    {
        GLWEDirectLinearStageBackendMut {
            layout: &self.layout,
            data: <MatZnx<D, W, Standard> as MatZnxToBackendMut<BE, Standard>>::to_backend_mut(&mut self.data),
        }
    }
}

/// Backend-native shared view of a [`GLWEDirectLinearStage`].
pub struct GLWEDirectLinearStageBackendRef<'a, BE: Backend + 'a> {
    pub(crate) layout: &'a GLWEDirectLinearStageLayout,
    pub(crate) data: MatZnxBackendRef<'a, BE, Standard>,
}

impl<'a, BE: Backend + 'a> GLWEDirectLinearStageBackendRef<'a, BE> {
    pub fn from_parts(layout: &'a GLWEDirectLinearStageLayout, data: MatZnxBackendRef<'a, BE, Standard>) -> Self {
        Self { layout, data }
    }

    pub fn layout(&self) -> &'a GLWEDirectLinearStageLayout {
        self.layout
    }

    pub fn data(&self) -> &MatZnxBackendRef<'a, BE, Standard> {
        &self.data
    }

    pub fn at_backend(&self, row: usize) -> GLWE<BE::BufRef<'_>, BE::ZnxWord, Standard> {
        let row_layout = self.layout.row_layout();
        GLWE {
            data: mat_znx_at_backend_ref_from_ref::<BE, Standard>(&self.data, row, 0),
            base2k: row_layout.base2k,
            k: row_layout.k,
            canonical: true,
            noise: None,
            statement: None,
            plaintext_meta: None,
        }
    }
}

/// Backend-native mutable view of a [`GLWEDirectLinearStage`].
pub struct GLWEDirectLinearStageBackendMut<'a, BE: Backend + 'a> {
    pub(crate) layout: &'a GLWEDirectLinearStageLayout,
    pub(crate) data: MatZnxBackendMut<'a, BE, Standard>,
}

impl<'a, BE: Backend + 'a> GLWEDirectLinearStageBackendMut<'a, BE> {
    pub fn layout(&self) -> &'a GLWEDirectLinearStageLayout {
        self.layout
    }

    pub fn data(&self) -> &MatZnxBackendMut<'a, BE, Standard> {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut MatZnxBackendMut<'a, BE, Standard> {
        &mut self.data
    }

    pub fn at_backend_mut(&mut self, row: usize) -> GLWE<BE::BufMut<'_>, BE::ZnxWord, Standard> {
        let row_layout = self.layout.row_layout();
        GLWE {
            data: mat_znx_at_backend_mut_from_mut::<BE, Standard>(&mut self.data, row, 0),
            base2k: row_layout.base2k,
            k: row_layout.k,
            canonical: true,
            noise: None,
            statement: None,
            plaintext_meta: None,
        }
    }
}

impl<D1, D2, W> TransferInto<GLWEDirectLinearStage<D2, W>> for GLWEDirectLinearStage<D1, W>
where
    D1: Data + CopyToHost,
    D2: Data + CopyFromHost,
    W: ZnxWord,
{
    fn transfer_into(&self, dst: &mut GLWEDirectLinearStage<D2, W>) {
        assert_eq!(self.layout, dst.layout, "transfer_into: GLWEDirectLinearStage layout");
        transfer_buf_into(self.data.data(), dst.data.data_mut());
    }
}

impl<D: HostDataRef, W: ZnxWord> WriterTo for GLWEDirectLinearStage<D, W> {
    fn write_to<Wr: Write>(&self, writer: &mut Wr) -> io::Result<()> {
        writer.write_u32::<LittleEndian>(self.layout.n.as_u32())?;
        writer.write_u32::<LittleEndian>(self.layout.base2k.as_u32())?;
        writer.write_u32::<LittleEndian>(self.layout.rank.as_u32())?;
        writer.write_u64::<LittleEndian>(self.layout.input_limbs as u64)?;
        writer.write_u64::<LittleEndian>(self.layout.key_limbs as u64)?;
        writer.write_u64::<LittleEndian>(self.layout.galois_elements.len() as u64)?;
        for &p in &self.layout.galois_elements {
            writer.write_i64::<LittleEndian>(p)?;
        }
        self.data.write_to(writer)
    }
}

impl<D: HostDataMut, W: ZnxWord> ReaderFrom for GLWEDirectLinearStage<D, W> {
    fn read_from<R: Read>(&mut self, reader: &mut R) -> io::Result<()> {
        let n = reader.read_u32::<LittleEndian>()?;
        let base2k = reader.read_u32::<LittleEndian>()?;
        let rank = reader.read_u32::<LittleEndian>()?;
        let input_limbs = reader.read_u64::<LittleEndian>()? as usize;
        let key_limbs = reader.read_u64::<LittleEndian>()? as usize;
        let len = reader.read_u64::<LittleEndian>()? as usize;
        if n != self.layout.n.as_u32()
            || base2k != self.layout.base2k.as_u32()
            || rank != self.layout.rank.as_u32()
            || input_limbs != self.layout.input_limbs
            || key_limbs != self.layout.key_limbs
            || len != self.layout.galois_elements.len()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "serialized GLWEDirectLinearStage layout does not match receiver",
            ));
        }
        for &expected in &self.layout.galois_elements {
            let p = reader.read_i64::<LittleEndian>()?;
            if p != expected {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "serialized GLWEDirectLinearStage Galois element does not match receiver",
                ));
            }
        }
        self.data.read_from(reader)
    }
}

/// Prepared, backend-opaque representation of a [`GLWEDirectLinearStage`].
pub struct GLWEDirectLinearStagePrepared<D: Data, BE: Backend> {
    pub(crate) layout: GLWEDirectLinearStageLayout,
    pub(crate) data: D,
    pub(crate) _marker: PhantomData<BE>,
}

impl<D: Data, BE: Backend> GLWEDirectLinearStagePrepared<D, BE> {
    pub fn from_data(layout: GLWEDirectLinearStageLayout, data: D) -> Self {
        Self {
            layout,
            data,
            _marker: PhantomData,
        }
    }

    pub fn layout(&self) -> &GLWEDirectLinearStageLayout {
        &self.layout
    }

    pub fn data(&self) -> &D {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut D {
        &mut self.data
    }
}

impl<D: HostDataRef, BE: Backend> GLWEDirectLinearStagePrepared<D, BE> {
    /// Byte size of the opaque prepared storage.
    pub fn prepared_bytes(&self) -> usize {
        self.data.as_ref().len()
    }
}

/// Prepared, backend-opaque representation of the public integer diagonals `D_r`
/// of a direct linear transformation stage.
pub struct GLWEDirectLinearDiagonalsPrepared<D: Data, BE: Backend> {
    pub(crate) n: Degree,
    pub(crate) base2k: Base2K,
    pub(crate) galois_elements: Vec<i64>,
    pub(crate) data: D,
    pub(crate) _marker: PhantomData<BE>,
}

impl<D: Data, BE: Backend> GLWEDirectLinearDiagonalsPrepared<D, BE> {
    pub fn from_data(n: Degree, base2k: Base2K, galois_elements: Vec<i64>, data: D) -> Self {
        Self {
            n,
            base2k,
            galois_elements,
            data,
            _marker: PhantomData,
        }
    }

    pub fn n(&self) -> Degree {
        self.n
    }

    pub fn base2k(&self) -> Base2K {
        self.base2k
    }

    pub fn galois_elements(&self) -> &[i64] {
        &self.galois_elements
    }

    pub fn num_rows(&self) -> usize {
        self.galois_elements.len()
    }

    pub fn data(&self) -> &D {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut D {
        &mut self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Distribution;

    #[test]
    fn direct_linear_stage_roundtrip_and_security() {
        let layout = GLWEDirectLinearStageLayout {
            n: Degree(64),
            base2k: Base2K(52),
            rank: Rank(1),
            input_limbs: 2,
            key_limbs: 4,
            galois_elements: vec![1, 5, 25],
        };
        let mut stage = GLWEDirectLinearStage::<AlignedBuf, i64>::alloc_from_infos(&layout);
        for (i, word) in stage.data_mut().raw_mut().iter_mut().enumerate() {
            *word = ((i as i64).wrapping_mul(1315423911)) ^ 0x55AA_55AA;
        }
        let mut buf = Vec::new();
        stage.write_to(&mut buf).unwrap();

        let mut decoded = GLWEDirectLinearStage::<AlignedBuf, i64>::alloc_from_infos(&layout);
        decoded.read_from(&mut buf.as_slice()).unwrap();
        assert_eq!(stage.data().raw(), decoded.data().raw());

        // Mismatched Galois element must be rejected cleanly.
        let mut bad_layout = layout.clone();
        bad_layout.galois_elements[1] = 9;
        let mut wrong = GLWEDirectLinearStage::<AlignedBuf, i64>::alloc_from_infos(&bad_layout);
        let err = wrong.read_from(&mut buf.as_slice()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // ValidateSecurity checks the full stored width `key_limbs * base2k`.
        let n16_layout = GLWEDirectLinearStageLayout {
            n: Degree(1 << 16),
            base2k: Base2K(52),
            rank: Rank(1),
            input_limbs: 3,
            key_limbs: 6,
            galois_elements: vec![1, 5],
        };
        let secret = SecretDescription::new(1 << 16, Distribution::TernaryFixed(1024));
        assert!(n16_layout.validate_security_128(secret).is_ok());
        let mut over = n16_layout.clone();
        over.key_limbs = 35; // 35 * 52 = 1820 > 1707
        assert!(over.validate_security_128(secret).is_err());
    }
}
