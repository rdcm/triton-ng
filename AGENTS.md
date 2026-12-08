# Working on triton-ng

## Language

Write commit messages, branch names, and comments only in English. This includes code comments,
review comments, and issue/PR discussion comments. Keep required ticket identifiers unchanged;
branches named only after a ticket identifier or issue number are allowed.

## Use the Makefile only

Build, lint, format, test, and run the project only through `make` targets. Do not run `cargo`,
`docker`, `git submodule`, or other tools directly, even for a one-off check. Every step must
be reproducible by hand with `make`; a step that exists only as an ad-hoc command breaks that.

If no target does what you need, stop and ask instead of working around it. A new target is
added to the `Makefile` only after it is agreed.

| Target | What it does |
|---|---|
| `make format` | `cargo sort` and `cargo fmt` for the whole workspace |
| `make lint` | `cargo clippy` |
| `make doc` | `cargo doc` for the workspace, warnings (broken links, undocumented items) are errors; the result is what docs.rs builds |
| `make tests` | `cargo nextest` for the whole workspace |
| `make build` | release build |
| `make download-model` | downloads the mnist models used by the tests |
| `make benchmarks` | the benchmarks against python_backend: builds, starts the benchmark Triton (`benches/docker-compose.yml`, ports 9000–9002), runs `benches/benchmarks.py` with `uv`, stops it |
| `make benchmarks-env-up` / `benchmarks-env-down` | the benchmark Triton alone, for partial runs of `benches/benchmarks.py` |
| `make docker-env-up` / `docker-env-down` / `docker-env-clean` | local Triton with the example backend |
| `make docker-logs` | logs of the local Triton |
| `make update-submodules` | updates `deps/` to the branches in `.gitmodules` and copies the Triton headers into `triton-ng-sys/include` |
| `make update-deps` | `cargo update`: updates `Cargo.lock` to the latest versions the manifests allow, replacing yanked ones |
| `make gen-grpc-client` | regenerates the gRPC client in `triton-ng-client/src/generated` from `proto/` |
| `make publish-check` | packages and verifies workspace crates without publishing |
| `make publish` | publishes workspace crates to crates.io in dependency order |
| `make setup-protoc` | installs `protoc` |

## Defensive programming

Write all code as defensively as possible. A crash in a backend takes down the whole Triton
server with every model in it, so triton-ng never trusts its inputs, Triton or the backend
author:

- Encode ownership and lifetimes in types: consuming methods, RAII guards, lifetimes that tie a
  borrowed handle to its owner. Backend code must not be able to free, release or answer
  anything twice, or use it after that.
- Check everything Triton returns: null pointers, counts, sizes against shapes, datatypes, enum
  values it may add later. Validate every value the backend passes before handing it to Triton
  (sizes, names, NaN and infinities, duplicates), and fail with an error instead of relying on
  Triton to reject it.
- Verify the ownership of every C API object against the core source of the branch in
  `.gitmodules`, not the headers, and say in a comment who owns what and why it is safe.
- No `unwrap`, `expect`, `panic!` or indexing that can fail; every fallible step returns an error.
  Panics are caught at the FFI boundary, never relied on.
- When a failure cannot be reported (in `Drop`, in a Triton callback), log it and leave Triton
  in a consistent state; prefer leaking an object to freeing it when ownership is ambiguous.

## Naming

A Rust type that wraps a Triton object is named after it without the prefix:
`TRITONSERVER_<Name>` or `TRITONBACKEND_<Name>` is `<Name>` (`TRITONSERVER_Metric` is
`Metric`, `TRITONBACKEND_Backend` is `Backend`). No `Handle`, `Raw` or similar suffixes, and
one type per Triton object.

Exceptions, where the name is taken by a more important public type:

- `TRITONSERVER_Error` is `TritonError`: `Error` is the boxed error alias every backend uses.
- `TRITONSERVER_Parameter` is `TritonParameter` (metric labels, model load parameters):
  `Parameter` is the public enum of parameter values.
- `RequestRelease` holds the `TRITONBACKEND_Request` of a `Request` a second time: it is not a
  wrapper but the shared right to release the request, kept by traced BLS children after the
  `Request` is dropped.
- `RequestCancel` holds the `TRITONSERVER_InferenceRequest` of a submitted BLS request a second
  time: it is the shared right to cancel the request, kept by the future of `infer_async` or
  `InferenceStream` and cleared by the release callback before the request is deleted.
- `FinalResponse` holds the `TRITONBACKEND_Request` of a `Request` a third time: it is the shared
  right to send the final response, kept by every `SharedInput` of the request, which holds the
  response back until the last one is dropped.
- `SharedInput` is not a `TRITONBACKEND_Input` (that is `Input`, borrowed from its request) but
  its data passed on as a BLS input, with the right to answer and release the request.
- `ResponseBody` holds the `TRITONBACKEND_Response` of both `Response` (the final one) and
  `StreamResponse` (one of a stream of a decoupled model): they build the response the same way
  and differ only in who owns them, a `Request` or a borrowed `ResponseSender`.
- `RequestView` holds a `TRITONBACKEND_Request` a second time, read-only: `Request` owns the
  request and answers it, the view is what a `BatchStrategy` reads while Triton still owns the
  request and has not formed the batch.

## Tests

Unit tests live next to the code they test, in a `#[cfg(test)] mod tests` at the end of the
source file. Tests that need a running Triton go to the crate's `tests/` directory and run
against `make docker-env-up`.

- Every test ends with exactly one explicit assertion comparing two objects: `expected`
  and `actual`. Construct these objects before the assertion; combine multiple observed
  values into a struct or tuple instead of writing multiple assertions.
- Do not put assertions in the middle of a test. An intermediate assertion indicates that
  the test must be split into independent tests, each with its own final assertion.
- Put helper functions at the bottom of the test file, after all tests.
- Test setup and stateful operations belong to `Sut` methods. Do not write free helper
  functions accepting `&Sut` or pass its configuration around separately.
- `Sut` loads configuration internally and owns the fixture lifecycle. Tests construct
  `Sut` with the backend and dependencies; they do not construct `Config` themselves.
- Keep `Config` private to `Sut`: no configuration getters or field accessors that make
  tests reconstruct requests. Inference methods assemble model and tensor metadata
  internally; callers pass only parameters, input values, and an explicit other model
  when the scenario requires one.
- Name each test as a declarative sentence that clearly states the behavior it verifies.
- All tests must support parallel execution. Isolate their state and resources; do not rely
  on execution order, serial test groups, or a global lock to serialize tests.

Library unit tests are linked without `libtritonserver`, so they must not reach Triton
symbols, including `TritonError`'s `Drop`. Test the logic on plain Rust types and convert to
`TritonError` outside the tested part.

## Comments

Implementation comments explain non-obvious technical decisions, workarounds, and library
behavior or limitations that a reader cannot infer from the code. Do not narrate routine
operations, repeat identifiers, label files with their own names, or explain an unchanged
default. Remove stale, duplicated, and contradictory comments when editing nearby code.
Avoid filler, generic assurances, and commentary about the editing process.

Keep comments short and specific. `SAFETY` comments must explain the actual pointer
validity, ownership, lifetime, or synchronization argument, rather than merely label a call
as safe. Preserve the public API documentation required below and license notices.

## Public API documentation

Every public item (types, traits, functions, methods, macros, modules) has a doc comment that
says what it does, who owns what, and when it fails. Everything a backend author calls also
has an `# Examples` section with a usage example. Keep examples in sync with the code when
the API changes.

## Submodules

The commits recorded for `deps/` must be the code of the branches named in `.gitmodules`.
The branch must match the Triton image the project targets (`r25.09` for
`nvcr.io/nvidia/tritonserver:25.09`, see `docker-compose.yml`).

Update submodules only with `make update-submodules` and commit the new `deps/` commits
together with any `.gitmodules` change. `.gitmodules` alone proves nothing: it can name one
branch while the recorded commits come from another.

If a local submodule checkout does not match the branch configured in `.gitmodules`
(for example, it was switched to `main`), restore it with `make update-submodules`
without asking the user. Such a mismatched checkout is not a change to preserve or a
reason to request confirmation or create a separate worktree. This is a standing
instruction from the user. Preserve unrelated uncommitted file edits inside submodules;
do not use a forced checkout or discard those edits.

## Makefile commands

Use separate explicit targets for checks and actions that change external state. Do not add
Makefile variables or environment switches to select between verification and publishing.
