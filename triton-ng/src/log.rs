//! Logging through the Triton server logger (`TRITONSERVER_LogMessage`),
//! so backend messages end up in the server log with the usual formatting.
//!
//! A line carries the file and line of its caller, so a line of a backend and a line of this
//! crate read the same in the log.

use std::ffi::CString;
use std::panic::Location;

/// Builds the NUL-terminated string the C API takes, with the NUL bytes of
/// `text` replaced so they cannot end the string early.
fn c_string(text: &str) -> CString {
    let mut bytes = text.as_bytes().to_vec();
    for byte in &mut bytes {
        if *byte == b'\0' {
            *byte = b'?';
        }
    }

    // SAFETY: the loop replaced every NUL byte, so there is no interior NUL.
    unsafe { CString::from_vec_unchecked(bytes) }
}

#[track_caller]
fn log(level: triton_ng_sys::TRITONSERVER_LogLevel, message: &str) {
    // SAFETY: reads the configuration of the global logger and takes no pointer.
    if !unsafe { triton_ng_sys::TRITONSERVER_LogIsEnabled(level) } {
        return;
    }

    let message = c_string(message);
    let caller = Location::caller();
    let file = c_string(caller.file());
    let line = i32::try_from(caller.line()).unwrap_or(i32::MAX);

    // SAFETY: `file` and `message` outlive the call, and the logger copies both into a
    // `std::string` and a `stringstream` without keeping the pointers.
    let error = unsafe {
        triton_ng_sys::TRITONSERVER_LogMessage(level, file.as_ptr(), line, message.as_ptr())
    };

    if !error.is_null() {
        unsafe { triton_ng_sys::TRITONSERVER_ErrorDelete(error) };
    }
}

/// Logs `message` at the INFO level of the Triton server log.
#[track_caller]
pub fn info(message: &str) {
    log(
        triton_ng_sys::TRITONSERVER_loglevel_enum_TRITONSERVER_LOG_INFO,
        message,
    );
}

/// Logs `message` at the WARN level of the Triton server log.
#[track_caller]
pub fn warn(message: &str) {
    log(
        triton_ng_sys::TRITONSERVER_loglevel_enum_TRITONSERVER_LOG_WARN,
        message,
    );
}

/// Logs `message` at the ERROR level of the Triton server log.
#[track_caller]
pub fn error(message: &str) {
    log(
        triton_ng_sys::TRITONSERVER_loglevel_enum_TRITONSERVER_LOG_ERROR,
        message,
    );
}

/// Logs `message` at the VERBOSE level of the Triton server log, shown with `--log-verbose=1` or higher.
///
/// The message is formatted before Triton drops it, so guard the construction with
/// [`verbose_enabled`] on a path that runs per request.
#[track_caller]
pub fn verbose(message: &str) {
    log(
        triton_ng_sys::TRITONSERVER_loglevel_enum_TRITONSERVER_LOG_VERBOSE,
        message,
    );
}

/// Whether Triton logs [`verbose`] messages right now, that is, whether the server runs with
/// `--log-verbose=1` or higher. False when Triton was built without logging.
///
/// The answer is a snapshot: the logging extension (`POST /v2/logging` with `log_verbose_level`)
/// changes the level of a running server, so ask per request instead of caching the answer in the
/// state of the model.
///
/// The other levels are on by default and can be switched off the same way (`--log-info`,
/// `--log-warning`, `--log-error`, or `log_info`, `log_warning` and `log_error` of
/// `POST /v2/logging`). The logging functions skip a message at a level that is off, so only a
/// message that is expensive to build needs this predicate.
///
/// # Examples
///
/// ```ignore
/// if log::verbose_enabled() {
///     log::verbose(&format!("request {:?}: {elements} elements", request.id()?));
/// }
/// ```
pub fn verbose_enabled() -> bool {
    // SAFETY: the function reads the verbose level of the global logger and takes no pointer.
    unsafe {
        triton_ng_sys::TRITONSERVER_LogIsEnabled(
            triton_ng_sys::TRITONSERVER_loglevel_enum_TRITONSERVER_LOG_VERBOSE,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nul_bytes_in_a_message_are_replaced() {
        let expected = c"plain message?and more";
        let actual = c_string("plain message\u{0}and more");

        assert_eq!(expected, actual.as_c_str());
    }
}
