use memra_tokenizer::{
    Tokenizer,
    chat::{ContentPart, ThinkMode, ToolCall, Turn, Val, inkling},
};
use serde_json::{Value, json};
use std::path::Path;

fn val(v: &Value) -> Val {
    match v {
        Value::Null => Val::Null,
        Value::Bool(b) => Val::Bool(*b),
        Value::Number(n) => Val::Num(n.to_string()),
        Value::String(s) => Val::Str(s.clone()),
        Value::Array(a) => Val::Arr(a.iter().map(val).collect()),
        Value::Object(o) => Val::Obj(o.iter().map(|(k, v)| (k.clone(), val(v))).collect()),
    }
}

fn turn(v: &Value) -> Result<Turn, String> {
    let role = v["role"].as_str().ok_or("expected message role")?;
    let mut turn = Turn {
        role: role.into(),
        reasoning: v["reasoning_content"].as_str().map(str::to_owned),
        tool_name: v["name"].as_str().map(str::to_owned),
        tool_call_id: v["tool_call_id"].as_str().map(str::to_owned),
        ..Turn::default()
    };
    match &v["content"] {
        Value::String(text) => turn.content = text.clone(),
        Value::Null => turn.parts = Some(Vec::new()),
        Value::Array(parts) => {
            let mut content = Vec::with_capacity(parts.len());
            for part in parts {
                let text = if let Some(s) = part.as_str() {
                    s
                } else {
                    match part["type"].as_str().unwrap_or("text") {
                        "text" | "input_text" => part["text"].as_str().unwrap_or(""),
                        other => {
                            return Err(format!(
                                "content part {other:?} has no text-only Inkling execution path"
                            ));
                        }
                    }
                };
                content.push(ContentPart::Text(text.into()));
            }
            turn.parts = Some(content);
        }
        _ => return Err("expected string, array or null message content".into()),
    }
    if !v["tool_calls"].is_null() {
        for call in v["tool_calls"]
            .as_array()
            .ok_or("expected a tool_calls array")?
        {
            let f = &call["function"];
            let name = f["name"]
                .as_str()
                .ok_or("expected a tool call function name")?;
            let parsed;
            let args = match &f["arguments"] {
                Value::Null => None,
                Value::String(s) if s.trim().is_empty() => None,
                Value::String(s) => {
                    parsed = serde_json::from_str::<Value>(s)
                        .map_err(|e| format!("invalid tool arguments: {e}"))?;
                    Some(
                        parsed
                            .as_object()
                            .ok_or("tool arguments must be an object")?,
                    )
                }
                args => Some(args.as_object().ok_or("tool arguments must be an object")?),
            };
            turn.tool_calls.push(ToolCall {
                name: name.into(),
                id: call["id"].as_str().map(str::to_owned),
                args: args
                    .into_iter()
                    .flatten()
                    .map(|(k, v)| (k.clone(), val(v)))
                    .collect(),
                ..ToolCall::default()
            });
        }
    }
    Ok(turn)
}

pub struct Chat {
    tokenizer: Tokenizer,
    markers: inkling::stream::Markers,
}

impl Chat {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let tokenizer = Tokenizer::from_hf_dir(dir)?;
        if !tokenizer.chat_template().is_some_and(inkling::is_template) {
            return Err("the checkpoint does not declare the Inkling message template".into());
        }
        let markers = inkling::stream::Markers::load(&tokenizer)?;
        Ok(Self { tokenizer, markers })
    }

    pub fn prompt(&self, req: &Value) -> Result<(String, Vec<u32>), String> {
        if req.get("tokens").is_some() {
            return Err("supply either messages or tokens".into());
        }
        if req["append"] == true {
            return Err("messages encode a complete chat history; append takes token IDs".into());
        }
        let turns = req["messages"]
            .as_array()
            .ok_or("expected a messages array")?
            .iter()
            .map(turn)
            .collect::<Result<Vec<_>, _>>()?;
        let tools = match &req["tools"] {
            Value::Null => Vec::new(),
            Value::Array(a) => a.iter().map(val).collect(),
            _ => return Err("expected a tools array".into()),
        };
        let effort = match &req["reasoning_effort"] {
            Value::Null => None,
            Value::String(s) => Some(inkling::Effort::Named(s)),
            Value::Number(n) => Some(inkling::Effort::Number(
                n.as_f64().ok_or("invalid numeric reasoning effort")?,
            )),
            _ => return Err("expected a numeric or named reasoning effort".into()),
        };
        let text = inkling::render(&turns, &tools, ThinkMode::Default, effort)?;
        let tokens = self.tokenizer.encode(&text, false);
        Ok((text, tokens))
    }

    pub fn response(&self) -> Response<'_> {
        Response {
            decoder: inkling::stream::Decoder::new(&self.tokenizer, self.markers),
            message: Message::default(),
        }
    }
}

#[derive(Default)]
struct Message {
    content: String,
    reasoning: String,
    tools: Vec<Tool>,
}

struct Tool {
    name: String,
    content: String,
    complete: bool,
}

impl Message {
    fn apply(&mut self, delta: inkling::stream::Delta, stream: bool, deltas: &mut Vec<Value>) {
        use inkling::stream::Delta::*;
        match delta {
            Content(text) => {
                self.content.push_str(&text);
                if stream {
                    deltas.push(json!({"content":text}));
                }
            }
            Reasoning(text) => {
                self.reasoning.push_str(&text);
                if stream {
                    deltas.push(json!({"reasoning_content":text}));
                }
            }
            ToolStart { index, name } => {
                if stream {
                    deltas.push(json!({"tool_calls":[{"index":index,"name":name}]}));
                }
                self.tools.push(Tool {
                    name,
                    content: String::new(),
                    complete: false,
                });
            }
            ToolContent { index, text } => {
                self.tools[index].content.push_str(&text);
                if stream {
                    deltas.push(json!({"tool_calls":[{"index":index,"content":text}]}));
                }
            }
            ToolEnd { index, complete } => {
                self.tools[index].complete = complete;
                if stream {
                    deltas.push(json!({"tool_calls":[{"index":index,"complete":complete}]}));
                }
            }
        }
    }

    fn json(self) -> Value {
        let tools = self
            .tools
            .into_iter()
            .map(|t| json!({"name":t.name,"content":t.content,"complete":t.complete}))
            .collect::<Vec<_>>();
        json!({"role":"assistant","content":self.content,"reasoning_content":self.reasoning,"tool_calls":tools})
    }
}

pub struct Response<'a> {
    decoder: inkling::stream::Decoder<'a>,
    message: Message,
}

impl Response<'_> {
    /// The native token event retains its ID and timing; chat tokens may also carry content deltas.
    pub fn push(&mut self, token: u32, stream: bool) -> Vec<Value> {
        let mut deltas = Vec::new();
        self.decoder
            .push(token, |d| self.message.apply(d, stream, &mut deltas));
        deltas
    }

    pub fn finish(mut self, stream: bool) -> (Value, Vec<Value>) {
        let mut deltas = Vec::new();
        self.decoder
            .finish(|d| self.message.apply(d, stream, &mut deltas));
        (self.message.json(), deltas)
    }
}
