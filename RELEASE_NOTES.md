# triton-ng 0.4.1

This release adds zero-copy buffer slices for BLS inputs, access to the trace context of a
request, and logging with the call site. All four crates are versioned **0.4.1**, targeting
**Triton 25.09 / backend API 1.19** and **Rust 1.99**. Existing code compiles unchanged.

## New since 0.4.0

- **Buffer slices:** `BufferSlice` passes a byte range of a `RamBuffer`, `PinnedRamBuffer` or
  `GpuBuffer` to a BLS request without a copy, keeping the buffer alive through an `Arc`.
  Slices and host buffers can be appended to the same input, for example to keep one row of
  a GPU state and reset another. Ranges are checked and refused with a typed `SliceError`.
- **Trace context:** `Trace::context` returns the context Triton keeps for a request, so a
  backend can continue the OpenTelemetry trace of the client in its own spans.
- **Logging:** log lines carry the file and line of the call site, messages at a level that
  is off are skipped early, and `log::verbose_enabled` tells whether an expensive verbose
  message is worth building.
- **Debugging:** `RamBuffer`, `PinnedRamBuffer`, `GpuBuffer`, `UninitGpuBuffer` and
  `BufferSlice` implement `Debug`, showing size and memory but never the bytes.

## Upgrading

Update the triton-ng crates you use to `0.4.1` together. Rust and Triton requirements remain
unchanged. Log lines of a backend no longer carry the fixed `triton-ng` label but the file and
line they come from: update log filters that match that label. Backends that import
`triton_ng::*` now also import `BufferSlice`, `IntoBufferSlice` and `SliceError`.

## Thanks

Thanks to [@NuageImprudent](https://github.com/NuageImprudent) for buffer slices (#53), and to
[@heliar-k](https://github.com/heliar-k) for the trace context (#48) and call-site logging (#50).

[Full changelog](https://github.com/rdcm/triton-ng/compare/0.4.0...0.4.1)
