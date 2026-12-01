//! Thin re-export of [`memra_toolcall`].

pub use memra_toolcall::*;

/// Wire a request log entry as the tool-call observer on `parser`.
pub(crate) fn link_request_log(parser: &mut ToolStreamParser, entry: crate::request_log::Entry) {
    parser.set_call_observer(move |name, arguments| entry.tool_call(name, arguments));
}
