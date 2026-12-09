//! Decode Inkling assistant frames as their tokens arrive, including byte-fallback text.
use super::{CALL, END, EOS, MODEL, TEXT, THOUGHT};
use crate::{Tokenizer, detokenize::utf8_delta};

#[derive(Clone, Copy)]
pub struct Markers {
    model: u32,
    text: u32,
    thought: u32,
    call: u32,
    end: u32,
    eos: u32,
}

impl Markers {
    pub fn load(tokenizer: &Tokenizer) -> Result<Self, String> {
        let id = |marker: &str| {
            tokenizer
                .id_of(marker)
                .ok_or_else(|| format!("missing Inkling marker {marker}"))
        };
        Ok(Self {
            model: id(MODEL)?,
            text: id(TEXT)?,
            thought: id(THOUGHT)?,
            call: id(CALL)?,
            end: id(END)?,
            eos: id(EOS)?,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Delta {
    Content(String),
    Reasoning(String),
    ToolStart { index: usize, name: String },
    ToolContent { index: usize, text: String },
    ToolEnd { index: usize, complete: bool },
}

#[derive(Clone, Copy)]
enum Channel {
    Outside,
    Name,
    Content,
    Reasoning,
    Tool(usize),
}

pub struct Decoder<'a> {
    tokenizer: &'a Tokenizer,
    markers: Markers,
    channel: Channel,
    // In a body only an incomplete UTF-8 suffix survives a push. A tool name is buffered until its channel marker.
    bytes: Vec<u8>,
    tools: usize,
}

impl<'a> Decoder<'a> {
    pub fn new(tokenizer: &'a Tokenizer, markers: Markers) -> Self {
        Self {
            tokenizer,
            markers,
            channel: Channel::Outside,
            bytes: Vec::new(),
            tools: 0,
        }
    }

    pub fn push(&mut self, token: u32, mut emit: impl FnMut(Delta)) {
        let markers = self.markers;
        if token == markers.model || token == markers.end || token == markers.eos {
            self.close(token == markers.end, &mut emit);
            if token == markers.model {
                self.channel = Channel::Name;
            }
            return;
        }
        match self.channel {
            Channel::Outside => {}
            Channel::Name if token == markers.text || token == markers.thought => {
                self.bytes.clear();
                self.channel = if token == markers.text {
                    Channel::Content
                } else {
                    Channel::Reasoning
                };
            }
            Channel::Name if token == markers.call => {
                let index = self.tools;
                self.tools += 1;
                emit(Delta::ToolStart {
                    index,
                    name: String::from_utf8_lossy(&self.bytes).into_owned(),
                });
                self.bytes.clear();
                self.channel = Channel::Tool(index);
            }
            Channel::Name => self
                .bytes
                .extend(self.tokenizer.decode_bytes_special(&[token], false)),
            _ => {
                self.bytes
                    .extend(self.tokenizer.decode_bytes_special(&[token], false));
                let mut consumed = 0;
                let text = utf8_delta(&self.bytes, &mut consumed);
                self.bytes.drain(..consumed);
                self.emit_text(text, &mut emit);
            }
        }
    }

    fn emit_text(&self, text: String, emit: &mut impl FnMut(Delta)) {
        if text.is_empty() {
            return;
        }
        match self.channel {
            Channel::Content => emit(Delta::Content(text)),
            Channel::Reasoning => emit(Delta::Reasoning(text)),
            Channel::Tool(index) => emit(Delta::ToolContent { index, text }),
            Channel::Outside | Channel::Name => {}
        }
    }

    fn close(&mut self, complete: bool, emit: &mut impl FnMut(Delta)) {
        if !self.bytes.is_empty() && !matches!(self.channel, Channel::Name | Channel::Outside) {
            self.emit_text(String::from_utf8_lossy(&self.bytes).into_owned(), emit);
        }
        if let Channel::Tool(index) = self.channel {
            emit(Delta::ToolEnd { index, complete });
        }
        self.channel = Channel::Outside;
        self.bytes.clear();
    }

    /// Emit the pending UTF-8 suffix or incomplete tool call when generation reaches its token limit.
    pub fn finish(&mut self, mut emit: impl FnMut(Delta)) {
        self.close(false, &mut emit);
    }
}
