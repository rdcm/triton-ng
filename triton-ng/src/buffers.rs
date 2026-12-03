use crate::Error;
use crate::allocation::Allocation;
use std::ops::{Bound, Deref, DerefMut, RangeBounds};
use std::sync::Arc;

/// CPU memory from [`crate::MemoryManager::ram`], readable and writable as `[u8]`.
pub struct RamBuffer(pub(crate) Allocation);

/// Pinned CPU memory from [`crate::MemoryManager::pinned`], readable and writable
/// as `[u8]`.
pub struct PinnedRamBuffer(pub(crate) Allocation);

/// GPU memory a model has written its output into. It cannot be read on the
/// CPU: pass it as an input of the next BLS call, or turn it back into an
/// [`UninitGpuBuffer`] to receive another output.
pub struct GpuBuffer(pub(crate) Allocation);

/// GPU memory from [`crate::MemoryManager::gpu`] whose content is not defined yet.
/// It can only receive the output of a BLS call.
pub struct UninitGpuBuffer(pub(crate) Allocation);

/// A sealed source of initialized, allocation-retaining BLS input ranges.
///
/// Implemented only for [`RamBuffer`], [`PinnedRamBuffer`] and [`GpuBuffer`].
/// GPU memory remains inaccessible from the CPU.
///
/// # Examples
///
/// ```ignore
/// fn whole_input<B: SliceSource>(buffer: Arc<B>) -> Result<BufferSlice<B>, Error> {
///     BufferSlice::new(buffer, ..)
/// }
/// ```
pub trait SliceSource: source::Sealed + Send + Sync + 'static {}

mod source {
    use crate::RawBuffer;

    // This module is private: external types cannot supply memory descriptors.
    pub trait Sealed {
        fn allocation(&self) -> RawBuffer;
    }
}

/// A checked byte range sharing ownership of an initialized allocation.
///
/// The SDK's [`crate::InferenceRequest`] retains the slice until request release;
/// Triton reads its pointer. Shared ownership prevents mutation and output reuse
/// through the original `Arc`. The slice is input-only and makes no data copy.
///
/// # Examples
///
/// ```ignore
/// let state = Arc::new(result.take_gpu("state_next")?);
/// let row = BufferSlice::new(Arc::clone(&state), 0..row_bytes)?;
/// inference.append_input_buffer("state", row)?;
/// ```
pub struct BufferSlice<B: SliceSource> {
    buffer: Arc<B>,
    offset: usize,
    len: usize,
}

impl<B: SliceSource> BufferSlice<B> {
    /// Returns a checked byte range, consuming a shared reference to the allocation.
    ///
    /// Fails for reversed or out-of-bounds ranges, or overflowing inclusive bounds.
    /// Offsets are bytes; callers must align ranges to their tensor element size.
    /// Empty ranges at the end of the allocation are allowed.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let buffer = Arc::new(ctx.memory().ram(16)?);
    /// let tail = BufferSlice::new(Arc::clone(&buffer), 4..)?;
    /// inference.append_input_buffer("input", tail)?;
    /// ```
    pub fn new(buffer: Arc<B>, range: impl RangeBounds<usize>) -> Result<Self, Error> {
        let start = match range.start_bound() {
            Bound::Included(&start) => start,
            Bound::Excluded(&start) => start.checked_add(1).ok_or("slice start overflows usize")?,
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&end) => end.checked_add(1).ok_or("slice end overflows usize")?,
            Bound::Excluded(&end) => end,
            Bound::Unbounded => buffer.allocation().len,
        };
        if start > end {
            return Err(format!("slice start {start} exceeds end {end}").into());
        }
        let capacity = buffer.allocation().len;
        if end > capacity {
            return Err(format!("slice {start}..{end} exceeds buffer of {capacity} bytes").into());
        }
        Ok(Self {
            buffer,
            offset: start,
            len: end - start,
        })
    }

    /// Returns the checked size in bytes, retaining ownership of the allocation.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let row = state.slice(..row_bytes)?;
    /// let byte_count = row.len();
    /// ```
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether this range contains no bytes.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let row = state.slice(..row_bytes)?;
    /// if !row.is_empty() { inference.append_input_buffer("state", row)?; }
    /// ```
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<B: SliceSource> crate::Sealed for BufferSlice<B> {
    fn buffers(&self) -> Vec<crate::RawBuffer> {
        let mut raw = self.buffer.allocation();
        raw.ptr = raw.ptr.cast::<u8>().wrapping_add(self.offset).cast();
        raw.len = self.len;
        vec![raw]
    }
}

impl<B: SliceSource> crate::InputBuffer for BufferSlice<B> {}

/// A checked byte range sharing ownership of a [`RamBuffer`] allocation.
///
/// # Examples
///
/// ```ignore
/// let buffer = Arc::new(ctx.memory().ram(16)?);
/// let row: RamBufferSlice = buffer.slice(4..12)?;
/// inference.append_input_buffer("input", row)?;
/// ```
pub type RamBufferSlice = BufferSlice<RamBuffer>;

impl source::Sealed for RamBuffer {
    fn allocation(&self) -> crate::RawBuffer {
        self.0.raw()
    }
}

impl SliceSource for RamBuffer {}

impl RamBuffer {
    /// Returns a checked byte range sharing ownership of this allocation.
    ///
    /// Clones the source `Arc`, retaining the allocation until the SDK releases
    /// the BLS input. Fails for reversed, out-of-bounds or overflowing bounds.
    /// Offsets are bytes; callers must align them to their tensor element size.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let buffer = Arc::new(ctx.memory().ram(16)?);
    /// inference.append_input_buffer("input", buffer.slice(4..12)?)?;
    /// ```
    pub fn slice(self: &Arc<Self>, range: impl RangeBounds<usize>) -> Result<RamBufferSlice, Error> {
        BufferSlice::new(Arc::clone(self), range)
    }
}

/// A checked byte range sharing ownership of a [`PinnedRamBuffer`] allocation.
///
/// # Examples
///
/// ```ignore
/// let buffer = Arc::new(ctx.memory().pinned(16)?);
/// let row: PinnedRamBufferSlice = buffer.slice(4..12)?;
/// inference.append_input_buffer("input", row)?;
/// ```
pub type PinnedRamBufferSlice = BufferSlice<PinnedRamBuffer>;

impl source::Sealed for PinnedRamBuffer {
    fn allocation(&self) -> crate::RawBuffer {
        self.0.raw()
    }
}

impl SliceSource for PinnedRamBuffer {}

impl PinnedRamBuffer {
    /// Returns a checked byte range sharing ownership of this allocation.
    ///
    /// Clones the source `Arc`, retaining the allocation until the SDK releases
    /// the BLS input. Fails for reversed, out-of-bounds or overflowing bounds.
    /// Offsets are bytes; callers must align them to their tensor element size.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let buffer = Arc::new(ctx.memory().pinned(16)?);
    /// inference.append_input_buffer("input", buffer.slice(4..12)?)?;
    /// ```
    pub fn slice(
        self: &Arc<Self>,
        range: impl RangeBounds<usize>,
    ) -> Result<PinnedRamBufferSlice, Error> {
        BufferSlice::new(Arc::clone(self), range)
    }
}

/// A checked byte range sharing ownership of a [`GpuBuffer`] allocation.
///
/// # Examples
///
/// ```ignore
/// let buffer = Arc::new(result.take_gpu("state_next")?);
/// let row: GpuBufferSlice = buffer.slice(4..12)?;
/// inference.append_input_buffer("input", row)?;
/// ```
pub type GpuBufferSlice = BufferSlice<GpuBuffer>;

impl source::Sealed for GpuBuffer {
    fn allocation(&self) -> crate::RawBuffer {
        self.0.raw()
    }
}

impl SliceSource for GpuBuffer {}

impl GpuBuffer {
    /// Returns a checked byte range sharing ownership of this allocation.
    ///
    /// Clones the source `Arc`, retaining the allocation until the SDK releases
    /// the BLS input. Fails for reversed, out-of-bounds or overflowing bounds.
    /// Offsets are bytes; callers must align them to their tensor element size.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let buffer = Arc::new(result.take_gpu("state_next")?);
    /// inference.append_input_buffer("input", buffer.slice(4..12)?)?;
    /// ```
    pub fn slice(self: &Arc<Self>, range: impl RangeBounds<usize>) -> Result<GpuBufferSlice, Error> {
        BufferSlice::new(Arc::clone(self), range)
    }
}

impl<B: SliceSource + Deref<Target = [u8]>> Deref for BufferSlice<B> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: construction checked this range against the initialized host
        // allocation. The retained Arc keeps it alive and prevents mutable access.
        unsafe {
            std::slice::from_raw_parts(
                self.buffer.deref().as_ptr().wrapping_add(self.offset),
                self.len,
            )
        }
    }
}

impl BufferSlice<GpuBuffer> {
    /// Returns the source allocation's GPU ID without accessing its contents.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let row = state.slice(..row_bytes)?;
    /// let device = row.device_id();
    /// ```
    pub fn device_id(&self) -> i32 {
        self.buffer.device_id()
    }
}

impl Deref for RamBuffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.0.bytes()
    }
}

impl DerefMut for RamBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.0.bytes_mut()
    }
}

impl Deref for PinnedRamBuffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.0.bytes()
    }
}

impl DerefMut for PinnedRamBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.0.bytes_mut()
    }
}

impl GpuBuffer {
    /// Size in bytes.
    pub fn len(&self) -> usize {
        self.0.len
    }

    /// Whether the buffer has no bytes.
    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    /// The GPU the memory is on.
    pub fn device_id(&self) -> i32 {
        self.0.memory_type_id as i32
    }

    /// Gives up the content, so the memory can receive another output.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let reused: UninitGpuBuffer = cached.into_uninit();
    /// ```
    pub fn into_uninit(self) -> UninitGpuBuffer {
        UninitGpuBuffer(self.0)
    }
}

impl UninitGpuBuffer {
    /// Size in bytes.
    pub fn len(&self) -> usize {
        self.0.len
    }

    /// Whether the buffer has no bytes.
    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    /// The GPU the memory is on.
    pub fn device_id(&self) -> i32 {
        self.0.memory_type_id as i32
    }
}

#[cfg(test)]
mod tests {
    use super::{BufferSlice, GpuBuffer, PinnedRamBuffer, RamBuffer, SliceSource};
    use crate::{CPU, CPU_PINNED, GPU, Error, MemoryManager, Sealed};
    use std::ops::{Bound, Deref, RangeBounds};
    use std::sync::Arc;

    #[test]
    fn ram_slice_reports_its_byte_offset_and_memory_placement() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.describe_method_slice()?;
        let expected = Placement {
            offset: 4,
            len: 8,
            memory_type: CPU,
            device_id: 0,
        };
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_rejects_a_reversed_range() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_range((Bound::Included(9), Bound::Excluded(8)));
        let expected = Err("slice start 9 exceeds end 8".to_owned());
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_rejects_an_end_past_the_allocation() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_range(0..17);
        let expected = Err("slice 0..17 exceeds buffer of 16 bytes".to_owned());
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_rejects_an_empty_range_past_the_end() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_range(17..17);
        let expected = Err("slice 17..17 exceeds buffer of 16 bytes".to_owned());
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_rejects_an_overflowing_inclusive_end() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_range(..=usize::MAX);
        let expected = Err("slice end overflows usize".to_owned());
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_rejects_an_overflowing_exclusive_start() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_range((Bound::Excluded(usize::MAX), Bound::Unbounded));
        let expected = Err("slice start overflows usize".to_owned());
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_does_not_leak_a_reference_on_error() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_invalid_range();
        let expected = 1;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_accepts_an_empty_range_at_the_end() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.describe_slice(16..16)?;
        let expected = Placement {
            offset: 16,
            len: 0,
            memory_type: CPU,
            device_id: 0,
        };
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_accepts_an_unbounded_range() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.describe_slice(..)?;
        let expected = Placement {
            offset: 0,
            len: 16,
            memory_type: CPU,
            device_id: 0,
        };
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_accepts_an_unbounded_start() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.describe_slice(..8)?;
        let expected = Placement {
            offset: 0,
            len: 8,
            memory_type: CPU,
            device_id: 0,
        };
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_accepts_an_unbounded_end() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.describe_slice(4..)?;
        let expected = Placement {
            offset: 4,
            len: 12,
            memory_type: CPU,
            device_id: 0,
        };
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_accepts_an_inclusive_end() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.describe_slice(4..=11)?;
        let expected = Placement {
            offset: 4,
            len: 8,
            memory_type: CPU,
            device_id: 0,
        };
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_accepts_an_excluded_start() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.describe_slice((Bound::Excluded(3), Bound::Excluded(12)))?;
        let expected = Placement {
            offset: 4,
            len: 8,
            memory_type: CPU,
            device_id: 0,
        };
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_retains_the_allocation_after_the_source_is_dropped() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.drop_source()?;
        let expected = 1;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_releases_the_allocation_after_the_slice_is_dropped() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.drop_source_and_slice()?;
        let expected = 0;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_prevents_output_reuse_while_alive() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.reuse_with_slice()?;
        let expected = Err(2);
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_allows_output_reuse_after_it_is_dropped() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.reuse_after_slice_drop()?;
        let expected = Ok(16);
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_prevents_mutable_access_while_alive() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.mutate_with_slice()?;
        let expected = None;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_allows_mutable_access_after_it_is_dropped() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.mutate_after_slice_drop()?;
        let expected = Some(16);
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_reports_its_checked_length() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_len(4..12)?;
        let expected = 8;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_reports_an_empty_range() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_is_empty(16..)?;
        let expected = true;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_reports_a_nonempty_range() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_is_empty(..)?;
        let expected = false;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn ram_slice_exposes_its_initialized_bytes_read_only() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.read_slice(4..12)?;
        let expected = vec![4, 5, 6, 7, 8, 9, 10, 11];
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn pinned_slice_reports_its_byte_offset_and_memory_placement() -> Result<(), Error> {
        let sut = Sut::pinned()?;
        let actual = sut.describe_method_slice()?;
        let expected = Placement {
            offset: 4,
            len: 8,
            memory_type: CPU_PINNED,
            device_id: 0,
        };
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn pinned_slice_exposes_its_initialized_bytes_read_only() -> Result<(), Error> {
        let sut = Sut::pinned()?;
        let actual = sut.read_slice(4..12)?;
        let expected = vec![4, 5, 6, 7, 8, 9, 10, 11];
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn gpu_slice_reports_its_byte_offset_and_memory_placement() -> Result<(), Error> {
        let sut = Sut::gpu()?;
        let actual = sut.describe_method_slice()?;
        let expected = Placement {
            offset: 4,
            len: 8,
            memory_type: GPU,
            device_id: 3,
        };
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn gpu_slice_exposes_the_source_device_id() -> Result<(), Error> {
        let sut = Sut::gpu()?;
        let actual = sut.slice_device_id()?;
        let expected = 3;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn cpu_slice_accepts_an_empty_allocation() -> Result<(), Error> {
        let sut = Sut::empty_ram()?;
        let actual = sut.read_slice(..)?;
        let expected = Vec::<u8>::new();
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn pinned_slice_accepts_an_empty_allocation() -> Result<(), Error> {
        let sut = Sut::empty_pinned()?;
        let actual = sut.read_slice(..)?;
        let expected = Vec::<u8>::new();
        assert_eq!(actual, expected);
        Ok(())
    }

    #[derive(Debug, PartialEq, Eq)]
    struct Placement {
        offset: usize,
        len: usize,
        memory_type: u32,
        device_id: i64,
    }

    struct Sut<B: SliceSource> {
        buffer: Arc<B>,
    }

    impl Sut<RamBuffer> {
        fn describe_method_slice(&self) -> Result<Placement, Error> {
            self.describe(self.buffer.slice(4..12)?)
        }

        fn ram() -> Result<Self, Error> {
            let mut buffer = MemoryManager::heap().ram(16)?;
            for (index, byte) in buffer.iter_mut().enumerate() {
                *byte = u8::try_from(index)?;
            }
            Ok(Self {
                buffer: Arc::new(buffer),
            })
        }

        fn empty_ram() -> Result<Self, Error> {
            Ok(Self {
                buffer: Arc::new(MemoryManager::heap().ram(0)?),
            })
        }
    }

    impl Sut<PinnedRamBuffer> {
        fn describe_method_slice(&self) -> Result<Placement, Error> {
            self.describe(self.buffer.slice(4..12)?)
        }

        fn pinned() -> Result<Self, Error> {
            let mut buffer = MemoryManager::heap().pinned(16)?;
            for (index, byte) in buffer.iter_mut().enumerate() {
                *byte = u8::try_from(index)?;
            }
            Ok(Self {
                buffer: Arc::new(buffer),
            })
        }

        fn empty_pinned() -> Result<Self, Error> {
            Ok(Self {
                buffer: Arc::new(MemoryManager::heap().pinned(0)?),
            })
        }
    }

    impl Sut<GpuBuffer> {
        fn describe_method_slice(&self) -> Result<Placement, Error> {
            self.describe(self.buffer.slice(4..12)?)
        }

        fn slice_device_id(&self) -> Result<i32, Error> {
            Ok(self.buffer.slice(4..12)?.device_id())
        }

        fn gpu() -> Result<Self, Error> {
            Ok(Self {
                buffer: Arc::new(GpuBuffer(MemoryManager::heap().gpu(3, 16)?.0)),
            })
        }
    }

    impl<B: SliceSource> Sut<B> {
        fn describe_slice(&self, range: impl RangeBounds<usize>) -> Result<Placement, Error> {
            self.describe(BufferSlice::new(Arc::clone(&self.buffer), range)?)
        }

        fn describe(&self, slice: BufferSlice<B>) -> Result<Placement, Error> {
            let raw = slice
                .buffers()
                .into_iter()
                .next()
                .ok_or("missing slice descriptor")?;
            let base = self.buffer.allocation().ptr as usize;
            Ok(Placement {
                offset: (raw.ptr as usize)
                    .checked_sub(base)
                    .ok_or("slice pointer precedes allocation")?,
                len: raw.len,
                memory_type: raw.memory_type,
                device_id: raw.memory_type_id,
            })
        }

        fn slice_range(&self, range: impl RangeBounds<usize>) -> Result<usize, String> {
            BufferSlice::new(Arc::clone(&self.buffer), range)
                .map(|slice| slice.len())
                .map_err(|error| error.to_string())
        }

        fn slice_invalid_range(&self) -> usize {
            let result = BufferSlice::new(Arc::clone(&self.buffer), 0..17);
            drop(result);
            Arc::strong_count(&self.buffer)
        }

        fn drop_source(self) -> Result<usize, Error> {
            let weak = Arc::downgrade(&self.buffer);
            let slice = BufferSlice::new(Arc::clone(&self.buffer), 4..12)?;
            drop(self.buffer);
            let count = weak.strong_count();
            drop(slice);
            Ok(count)
        }

        fn drop_source_and_slice(self) -> Result<usize, Error> {
            let weak = Arc::downgrade(&self.buffer);
            let slice = BufferSlice::new(Arc::clone(&self.buffer), 4..12)?;
            drop(self.buffer);
            drop(slice);
            Ok(weak.strong_count())
        }

        fn reuse_with_slice(self) -> Result<Result<usize, usize>, Error> {
            let slice = BufferSlice::new(Arc::clone(&self.buffer), 4..12)?;
            let result = Arc::try_unwrap(self.buffer)
                .map(|buffer| buffer.allocation().len)
                .map_err(|buffer| Arc::strong_count(&buffer));
            drop(slice);
            Ok(result)
        }

        fn reuse_after_slice_drop(self) -> Result<Result<usize, usize>, Error> {
            let slice = BufferSlice::new(Arc::clone(&self.buffer), 4..12)?;
            drop(slice);
            Ok(Arc::try_unwrap(self.buffer)
                .map(|buffer| buffer.allocation().len)
                .map_err(|buffer| Arc::strong_count(&buffer)))
        }

        fn mutate_with_slice(mut self) -> Result<Option<usize>, Error> {
            let slice = BufferSlice::new(Arc::clone(&self.buffer), 4..12)?;
            let result = Arc::get_mut(&mut self.buffer).map(|buffer| buffer.allocation().len);
            drop(slice);
            Ok(result)
        }

        fn mutate_after_slice_drop(mut self) -> Result<Option<usize>, Error> {
            let slice = BufferSlice::new(Arc::clone(&self.buffer), 4..12)?;
            drop(slice);
            Ok(Arc::get_mut(&mut self.buffer).map(|buffer| buffer.allocation().len))
        }

        fn slice_len(&self, range: impl RangeBounds<usize>) -> Result<usize, Error> {
            Ok(BufferSlice::new(Arc::clone(&self.buffer), range)?.len())
        }

        fn slice_is_empty(&self, range: impl RangeBounds<usize>) -> Result<bool, Error> {
            Ok(BufferSlice::new(Arc::clone(&self.buffer), range)?.is_empty())
        }

        fn read_slice(&self, range: impl RangeBounds<usize>) -> Result<Vec<u8>, Error>
        where
            BufferSlice<B>: Deref<Target = [u8]>,
        {
            Ok(BufferSlice::new(Arc::clone(&self.buffer), range)?.to_vec())
        }
    }
}
