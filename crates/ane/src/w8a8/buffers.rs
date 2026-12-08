use std::sync::Arc;

use metal::{MTLBuffer, MTLDevice, MTLDeviceExt, MTLResourceOptions};
use objc2::{rc::Retained, runtime::ProtocolObject};

use crate::{DataType, Error, TensorData, TensorSpec};

#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub address: u64,
    pub byte_len: usize,
}

type ResidencyCallback = Box<dyn Fn(&ProtocolObject<dyn MTLBuffer>) + Send + Sync>;

pub struct Residency {
    pub add: ResidencyCallback,
    pub remove: ResidencyCallback,
}

pub struct Buffer {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    residency: Arc<Residency>,
}

impl Buffer {
    pub fn copy_from_bytes(
        device: &ProtocolObject<dyn MTLDevice>,
        residency: &Arc<Residency>,
        bytes: &[u8],
    ) -> Result<Self, Error> {
        let buffer = device.new_buffer_with_data(bytes, MTLResourceOptions::STORAGE_MODE_SHARED);
        Self::resident(buffer, residency, "cannot allocate a buffer")
    }

    fn resident(
        buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
        residency: &Arc<Residency>,
        failure: &'static str,
    ) -> Result<Self, Error> {
        let buffer = buffer.ok_or_else(|| Error::Metal(failure.to_string()))?;
        (residency.add)(&buffer);
        Ok(Self {
            buffer,
            residency: residency.clone(),
        })
    }

    pub fn region(&self) -> Region {
        Region {
            address: self.buffer.gpu_address(),
            byte_len: self.buffer.length(),
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        (self.residency.remove)(&self.buffer);
    }
}

pub struct SharedTensor {
    _metal_view: Buffer,
    backing: TensorData,
    pub region: Region,
    pub row_stride: u32,
}

impl SharedTensor {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        residency: &Arc<Residency>,
        rows: usize,
        width: usize,
        data_type: DataType,
    ) -> Result<Self, Error> {
        let row_stride = data_type.aligned_row_stride(width);
        let backing = TensorSpec::new("", &[rows, width], data_type)?
            .with_row_stride(row_stride)?
            .allocate()?;
        let buffer = device.new_buffer_with_bytes_no_copy(
            backing.base_address(),
            backing.allocation_size(),
            MTLResourceOptions::STORAGE_MODE_SHARED,
        );
        let metal_buffer = Buffer::resident(buffer, residency, "cannot alias an IOSurface")?;
        let region = metal_buffer.region();
        Ok(Self {
            _metal_view: metal_buffer,
            backing,
            region,
            row_stride: row_stride as u32,
        })
    }

    pub fn data(&self) -> &TensorData {
        &self.backing
    }
}
