use crate::allocation::Allocation;
use std::fmt;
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

/// A buffer whose byte ranges can be BLS inputs: [`RamBuffer`],
/// [`PinnedRamBuffer`] and [`GpuBuffer`], the buffers with initialized content.
///
/// Sealed: no other type can implement it, so a [`BufferSlice`] always points
/// into memory the SDK allocated and owns.
///
/// # Examples
///
/// ```ignore
/// fn whole_input<B: SliceSource>(buffer: Arc<B>) -> Result<BufferSlice<B>, SliceError> {
///     BufferSlice::new(buffer, ..)
/// }
/// ```
pub trait SliceSource: source::Sealed + fmt::Debug + Send + Sync + 'static {}

mod source {
    use crate::RawBuffer;

    // This module is private: external types cannot supply memory descriptors
    // or implement `IntoBufferSlice`.
    pub trait Sealed {
        fn allocation(&self) -> RawBuffer;
    }

    pub trait SealedIntoBufferSlice {}
}

/// Why [`BufferSlice::new`] refused a range. Bounds are in bytes.
///
/// # Examples
///
/// ```ignore
/// match Arc::clone(&state).into_slice(start..end) {
///     Ok(row) => inference.append_input_buffer("state", row)?,
///     Err(SliceError::OutOfBounds { len, .. }) => return Err(format!("the state has only {len} bytes").into()),
///     Err(e) => return Err(e.into()),
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SliceError {
    /// An excluded start bound of `usize::MAX`: the first byte after it is not a `usize`.
    StartOverflow,
    /// An included end bound of `usize::MAX`: the end after it is not a `usize`.
    EndOverflow,
    /// The range starts after it ends.
    Reversed {
        /// The first byte of the range.
        start: usize,
        /// The byte after the range.
        end: usize,
    },
    /// The range ends past the buffer. An empty range at the very end is in bounds.
    OutOfBounds {
        /// The first byte of the range.
        start: usize,
        /// The byte after the range.
        end: usize,
        /// The size of the buffer in bytes.
        len: usize,
    },
}

impl fmt::Display for SliceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StartOverflow => f.write_str("slice start overflows usize"),
            Self::EndOverflow => f.write_str("slice end overflows usize"),
            Self::Reversed { start, end } => write!(f, "slice start {start} exceeds end {end}"),
            Self::OutOfBounds { start, end, len } => {
                write!(f, "slice {start}..{end} exceeds buffer of {len} bytes")
            }
        }
    }
}

impl std::error::Error for SliceError {}

/// A checked byte range of a [`SliceSource`] buffer that shares ownership of it.
///
/// A BLS input without a copy: the [`crate::InferenceRequest`] it is appended to
/// keeps it until Triton releases the request, and Triton reads the memory in
/// place. While a slice exists, the `Arc` it was made from is not unique, so
/// the buffer can neither be written through `Arc::get_mut` nor reused as an
/// output through `Arc::try_unwrap`. Slices of host buffers read as `[u8]`;
/// slices of a [`GpuBuffer`] cannot be read on the CPU.
///
/// Cloning a slice clones the `Arc`, not the memory.
///
/// # Examples
///
/// ```ignore
/// let state = Arc::new(result.take_gpu("state_next")?);
/// let row = BufferSlice::new(Arc::clone(&state), 0..row_bytes)?;
/// inference.append_input_buffer("state", row)?;
/// ```
#[derive(Debug)]
pub struct BufferSlice<B: SliceSource> {
    buffer: Arc<B>,
    offset: usize,
    len: usize,
}

impl<B: SliceSource> BufferSlice<B> {
    /// Takes `buffer`, one owner of the allocation, and keeps the bytes of
    /// `range` of it.
    ///
    /// Fails with a [`SliceError`] for a reversed range, a range that ends past
    /// the buffer, or a bound that overflows `usize`; `buffer` is dropped then.
    /// An empty range at the end of the buffer is valid. Bounds are bytes:
    /// align them to the element size of the tensor.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let buffer = Arc::new(ctx.memory().ram(16)?);
    /// let tail = BufferSlice::new(Arc::clone(&buffer), 4..)?;
    /// inference.append_input_buffer("input", tail)?;
    /// ```
    pub fn new(buffer: Arc<B>, range: impl RangeBounds<usize>) -> Result<Self, SliceError> {
        let len = buffer.allocation().len;
        let start = match range.start_bound() {
            Bound::Included(&start) => start,
            Bound::Excluded(&start) => start.checked_add(1).ok_or(SliceError::StartOverflow)?,
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&end) => end.checked_add(1).ok_or(SliceError::EndOverflow)?,
            Bound::Excluded(&end) => end,
            Bound::Unbounded => len,
        };
        if start > end {
            return Err(SliceError::Reversed { start, end });
        }
        if end > len {
            return Err(SliceError::OutOfBounds { start, end, len });
        }
        Ok(Self {
            buffer,
            offset: start,
            len: end - start,
        })
    }

    /// Size of the range in bytes.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let row = Arc::clone(&state).into_slice(..row_bytes)?;
    /// let byte_count = row.len();
    /// ```
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the range has no bytes.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let row = Arc::clone(&state).into_slice(..row_bytes)?;
    /// if !row.is_empty() { inference.append_input_buffer("state", row)?; }
    /// ```
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<B: SliceSource> Clone for BufferSlice<B> {
    fn clone(&self) -> Self {
        Self {
            buffer: Arc::clone(&self.buffer),
            offset: self.offset,
            len: self.len,
        }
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

impl<B: SliceSource + Deref<Target = [u8]>> Deref for BufferSlice<B> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        let bytes: &[u8] = &self.buffer;
        // `new` checked the range against the allocation, so the fallback is unreachable.
        self.offset
            .checked_add(self.len)
            .and_then(|end| bytes.get(self.offset..end))
            .unwrap_or(&[])
    }
}

impl<B: SliceSource + Deref<Target = [u8]>> AsRef<[u8]> for BufferSlice<B> {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl BufferSlice<GpuBuffer> {
    /// The GPU the memory is on, that of the buffer the slice was made from.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let row = Arc::clone(&state).into_slice(..row_bytes)?;
    /// let device = row.device_id();
    /// ```
    pub fn device_id(&self) -> i32 {
        self.buffer.device_id()
    }
}

/// Turns an `Arc` of a [`SliceSource`] buffer into a [`BufferSlice`] of it:
/// `Arc::clone(&buffer).into_slice(range)` is [`BufferSlice::new`] written
/// after the buffer.
///
/// Consumes the `Arc`, so the second owner the slice takes is visible where it
/// is made. Sealed: implemented only for `Arc<B>`.
///
/// # Examples
///
/// ```ignore
/// use triton_ng::IntoBufferSlice;
///
/// let state = Arc::new(result.take_gpu("state_next")?);
/// inference.append_input_buffer("state", Arc::clone(&state).into_slice(..row_bytes)?)?;
/// ```
pub trait IntoBufferSlice: source::SealedIntoBufferSlice + Sized {
    /// The buffer the slice is of.
    type Source: SliceSource;

    /// The bytes of `range` of the buffer, which keeps the allocation alive.
    ///
    /// Fails as [`BufferSlice::new`] does, dropping `self`.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let tail = Arc::clone(&buffer).into_slice(4..)?;
    /// ```
    fn into_slice(
        self,
        range: impl RangeBounds<usize>,
    ) -> Result<BufferSlice<Self::Source>, SliceError>;
}

impl<B: SliceSource> source::SealedIntoBufferSlice for Arc<B> {}

impl<B: SliceSource> IntoBufferSlice for Arc<B> {
    type Source = B;

    fn into_slice(self, range: impl RangeBounds<usize>) -> Result<BufferSlice<B>, SliceError> {
        BufferSlice::new(self, range)
    }
}

/// A [`BufferSlice`] of a [`RamBuffer`].
///
/// # Examples
///
/// ```ignore
/// let buffer = Arc::new(ctx.memory().ram(16)?);
/// let row: RamBufferSlice = Arc::clone(&buffer).into_slice(4..12)?;
/// inference.append_input_buffer("input", row)?;
/// ```
pub type RamBufferSlice = BufferSlice<RamBuffer>;

/// A [`BufferSlice`] of a [`PinnedRamBuffer`].
///
/// # Examples
///
/// ```ignore
/// let buffer = Arc::new(ctx.memory().pinned(16)?);
/// let row: PinnedRamBufferSlice = Arc::clone(&buffer).into_slice(4..12)?;
/// inference.append_input_buffer("input", row)?;
/// ```
pub type PinnedRamBufferSlice = BufferSlice<PinnedRamBuffer>;

/// A [`BufferSlice`] of a [`GpuBuffer`].
///
/// # Examples
///
/// ```ignore
/// let buffer = Arc::new(result.take_gpu("state_next")?);
/// let row: GpuBufferSlice = Arc::clone(&buffer).into_slice(4..12)?;
/// inference.append_input_buffer("input", row)?;
/// ```
pub type GpuBufferSlice = BufferSlice<GpuBuffer>;

impl source::Sealed for RamBuffer {
    fn allocation(&self) -> crate::RawBuffer {
        self.0.raw()
    }
}

impl SliceSource for RamBuffer {}

impl source::Sealed for PinnedRamBuffer {
    fn allocation(&self) -> crate::RawBuffer {
        self.0.raw()
    }
}

impl SliceSource for PinnedRamBuffer {}

impl source::Sealed for GpuBuffer {
    fn allocation(&self) -> crate::RawBuffer {
        self.0.raw()
    }
}

impl SliceSource for GpuBuffer {}

impl fmt::Debug for RamBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.debug("RamBuffer", f)
    }
}

impl fmt::Debug for PinnedRamBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.debug("PinnedRamBuffer", f)
    }
}

impl fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.debug("GpuBuffer", f)
    }
}

impl fmt::Debug for UninitGpuBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.debug("UninitGpuBuffer", f)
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
    use super::{
        BufferSlice, GpuBuffer, IntoBufferSlice, PinnedRamBuffer, RamBuffer, SliceError,
        SliceSource,
    };
    use crate::{CPU, CPU_PINNED, Error, GPU, MemoryManager, Sealed};
    use std::ops::{Bound, Deref, RangeBounds};
    use std::sync::Arc;

    #[test]
    fn ram_slice_reports_its_byte_offset_and_memory_placement() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.describe_into_slice()?;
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
        let expected = Err(SliceError::Reversed { start: 9, end: 8 });
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_rejects_an_end_past_the_allocation() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_range(0..17);
        let expected = Err(SliceError::OutOfBounds {
            start: 0,
            end: 17,
            len: 16,
        });
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_rejects_an_empty_range_past_the_end() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_range(17..17);
        let expected = Err(SliceError::OutOfBounds {
            start: 17,
            end: 17,
            len: 16,
        });
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_rejects_an_overflowing_inclusive_end() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_range(..=usize::MAX);
        let expected = Err(SliceError::EndOverflow);
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn buffer_slice_rejects_an_overflowing_exclusive_start() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.slice_range((Bound::Excluded(usize::MAX), Bound::Unbounded));
        let expected = Err(SliceError::StartOverflow);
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
        let actual = sut.describe_into_slice()?;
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
        let actual = sut.describe_into_slice()?;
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

    #[test]
    fn slice_error_describes_an_out_of_bounds_range() {
        let error = SliceError::OutOfBounds {
            start: 0,
            end: 17,
            len: 16,
        };
        let actual = error.to_string();
        let expected = "slice 0..17 exceeds buffer of 16 bytes".to_owned();
        assert_eq!(actual, expected);
    }

    #[test]
    fn buffer_slice_clone_shares_the_allocation_and_the_range() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.clone_slice()?;
        let placement = Placement {
            offset: 4,
            len: 8,
            memory_type: CPU,
            device_id: 0,
        };
        let expected = (3, placement.clone(), placement);
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn ram_slice_reads_its_bytes_through_as_ref() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.read_slice_as_ref(4..12)?;
        let expected = vec![4, 5, 6, 7, 8, 9, 10, 11];
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn ram_buffer_debug_shows_its_size_and_memory_without_its_bytes() -> Result<(), Error> {
        let sut = Sut::ram()?;
        let actual = sut.debug_buffer();
        let expected = "RamBuffer { len: 16, memory: Cpu }".to_owned();
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn gpu_slice_debug_shows_its_range_and_buffer() -> Result<(), Error> {
        let sut = Sut::gpu()?;
        let actual = sut.debug_slice()?;
        let expected =
            "BufferSlice { buffer: GpuBuffer { len: 16, memory: Gpu { device_id: 3 } }, \
                        offset: 4, len: 8 }"
                .to_owned();
        assert_eq!(actual, expected);
        Ok(())
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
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
        fn slice_device_id(&self) -> Result<i32, Error> {
            Ok(Arc::clone(&self.buffer).into_slice(4..12)?.device_id())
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

        fn describe_into_slice(&self) -> Result<Placement, Error> {
            self.describe(Arc::clone(&self.buffer).into_slice(4..12)?)
        }

        fn slice_range(&self, range: impl RangeBounds<usize>) -> Result<usize, SliceError> {
            BufferSlice::new(Arc::clone(&self.buffer), range).map(|slice| slice.len())
        }

        fn clone_slice(&self) -> Result<(usize, Placement, Placement), Error> {
            let slice = Arc::clone(&self.buffer).into_slice(4..12)?;
            let clone = slice.clone();
            let owners = Arc::strong_count(&self.buffer);
            Ok((owners, self.describe(slice)?, self.describe(clone)?))
        }

        fn debug_slice(&self) -> Result<String, Error> {
            Ok(format!("{:?}", Arc::clone(&self.buffer).into_slice(4..12)?))
        }

        fn debug_buffer(&self) -> String {
            format!("{:?}", self.buffer)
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

        fn read_slice_as_ref(&self, range: impl RangeBounds<usize>) -> Result<Vec<u8>, Error>
        where
            BufferSlice<B>: AsRef<[u8]>,
        {
            Ok(BufferSlice::new(Arc::clone(&self.buffer), range)?
                .as_ref()
                .to_vec())
        }
    }
}
