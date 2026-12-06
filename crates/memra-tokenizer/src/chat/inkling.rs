//! Inkling 2's role, content-channel and tool protocol.

pub mod stream;

use super::{ContentPart, ThinkMode, Turn, Val, py_json, val_get};

const SYSTEM: &str = "<|message_system|>";
const USER: &str = "<|message_user|>";
const MODEL: &str = "<|message_model|>";
const TOOL: &str = "<|message_tool|>";
const TEXT: &str = "<|content_text|>";
const THOUGHT: &str = "<|content_thinking|>";
const CALL: &str = "<|content_invoke_tool_json|>";
const END: &str = "<|end_message|>";
const EOS: &str = "<|content_model_end_sampling|>";

pub fn is_template(template: &str) -> bool {
    template.contains(THOUGHT) && template.contains(CALL) && template.contains(EOS)
}

#[derive(Clone, Copy)]
pub enum Effort<'a> {
    Named(&'a str),
    Number(f64),
}

fn effort_message(think: ThinkMode, effort: Option<Effort<'_>>) -> Result<String, String> {
    let mut value = match effort {
        None => 0.9,
        Some(Effort::Number(n)) if (0.0..=0.99).contains(&n) => n,
        Some(Effort::Number(_)) => {
            return Err("Inkling reasoning_effort must be in [0, 0.99]".into());
        }
        Some(Effort::Named(s)) => match s.trim() {
            "none" => 0.0,
            "minimal" => 0.1,
            "low" => 0.2,
            "medium" => 0.7,
            "high" => 0.9,
            "max" | "xhigh" => 0.99,
            _ => return Err(format!("unknown Inkling reasoning_effort: {s}")),
        },
    };
    if think == ThinkMode::NoThink {
        value = 0.0;
    }
    let number = if value == 0.0 {
        "0".into()
    } else {
        python_float(value)
    };
    Ok(format!(
        "{SYSTEM}{TEXT}Thinking effort level: {number}{END}"
    ))
}

fn python_float(value: f64) -> String {
    let number = format!("{value:?}");
    if let Some((base, exponent)) = number.split_once('e') {
        let exponent = exponent.parse::<i32>().unwrap();
        format!("{base}e{exponent:+03}")
    } else {
        number
    }
}

fn compact_json(value: &Val, sort: bool, out: &mut String) {
    match value {
        Val::Obj(fields) => {
            let mut fields: Vec<_> = fields.iter().collect();
            if sort {
                fields.sort_by(|a, b| a.0.cmp(&b.0));
            }
            out.push('{');
            for (i, (key, val)) in fields.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('"');
                super::py_json_escape(key, out);
                out.push_str("\":");
                compact_json(val, sort, out);
            }
            out.push('}');
        }
        Val::Arr(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                compact_json(item, sort, out);
            }
            out.push(']');
        }
        Val::Num(s) if s.contains(['.', 'e', 'E']) => {
            if let Ok(n) = s.parse::<f64>() {
                out.push_str(&python_float(n));
            } else {
                out.push_str(s);
            }
        }
        scalar => py_json(scalar, out),
    }
}

fn declarations(tools: &[Val], out: &mut String) -> Result<(), String> {
    if tools.is_empty() {
        return Ok(());
    }
    out.push_str("<|message_system|>tool_declare<|content_xml|>[");
    for (i, tool) in tools.iter().enumerate() {
        let Val::Obj(wrapper) = tool else {
            return Err("Inkling tool must be an object".into());
        };
        let Val::Obj(fields) = val_get(wrapper, "function").unwrap_or(tool) else {
            return Err("Inkling tool function must be an object".into());
        };
        let Some(name @ Val::Str(_)) = val_get(fields, "name") else {
            return Err("Inkling tool name must be a string".into());
        };
        let empty = Val::Str(String::new());
        let parameters = Val::Obj(Vec::new());
        let function = Val::Str("function".into());
        let description = val_get(fields, "description")
            .filter(|v| !matches!(v, Val::Null))
            .unwrap_or(&empty);
        let schema = val_get(fields, "parameters")
            .filter(|v| !matches!(v, Val::Null))
            .unwrap_or(&parameters);
        let kind = val_get(wrapper, "type")
            .filter(|v| matches!(v, Val::Str(s) if !s.is_empty()))
            .unwrap_or(&function);
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"description\":");
        compact_json(description, true, out);
        out.push_str(",\"name\":");
        compact_json(name, true, out);
        out.push_str(",\"parameters\":");
        compact_json(schema, true, out);
        out.push_str(",\"type\":");
        compact_json(kind, true, out);
        out.push('}');
    }
    out.push(']');
    out.push_str(END);
    Ok(())
}

fn message(out: &mut String, header: &str, channel: &str, value: &str) {
    out.push_str(header);
    out.push_str(channel);
    out.push_str(value);
    out.push_str(END);
}

pub(super) fn render_plain(messages: &[(&str, &str)]) -> Result<String, String> {
    let turns: Vec<_> = messages
        .iter()
        .map(|(role, content)| Turn {
            role: (*role).into(),
            content: (*content).into(),
            ..Turn::default()
        })
        .collect();
    render(&turns, &[], ThinkMode::Default, None)
}

/// The checkpoint asks the model to generate its own role and channel markers.
pub fn render(
    turns: &[Turn],
    tools: &[Val],
    think: ThinkMode,
    effort: Option<Effort<'_>>,
) -> Result<String, String> {
    let mut out = String::new();
    let mut effort = Some(effort_message(think, effort)?);
    declarations(tools, &mut out)?;
    for turn in turns {
        let assistant = turn.role == "assistant";
        let mut header = match turn.role.as_str() {
            "system" => SYSTEM,
            "user" => USER,
            "assistant" => MODEL,
            "tool" => TOOL,
            other => return Err(format!("unknown Inkling message role: {other}")),
        }
        .to_owned();
        if turn.role != "system"
            && let Some(effort) = effort.take()
        {
            out.push_str(&effort);
        }
        let name = turn.tool_name.as_deref().filter(|s| !s.is_empty());
        if turn.role == "tool" || assistant {
            if let Some(name) = name {
                header.push_str(name);
            } else if turn.role == "tool"
                && let Some(id) = turn.tool_call_id.as_deref().filter(|s| !s.is_empty())
            {
                for call in turns
                    .iter()
                    .filter(|t| t.role == "assistant")
                    .flat_map(|t| &t.tool_calls)
                {
                    if call.id.as_deref() == Some(id) {
                        header.push_str(&call.name);
                    }
                }
            }
        }
        let reasoning = turn.reasoning.as_deref().filter(|s| !s.is_empty());
        if assistant && let Some(reasoning) = reasoning {
            message(&mut out, &header, THOUGHT, reasoning);
        }
        if let Some(parts) = &turn.parts {
            for part in parts {
                match part {
                    ContentPart::Text(s) => message(&mut out, &header, TEXT, s),
                    ContentPart::Image(_) if turn.role == "user" || turn.role == "tool" => {
                        message(&mut out, &header, "<|content_image|>", "<|unused_200054|>");
                    }
                    ContentPart::Image(_) => {
                        return Err("Inkling images require a user or tool message".into());
                    }
                }
            }
        } else if !turn.content.is_empty()
            || !assistant
            || (turn.tool_calls.is_empty() && reasoning.is_none())
        {
            message(&mut out, &header, TEXT, &turn.content);
        }
        if assistant {
            for call in &turn.tool_calls {
                if name.is_some_and(|n| n != call.name) {
                    return Err("Inkling assistant name differs from tool call name".into());
                }
                out.push_str(MODEL);
                out.push_str(&call.name);
                out.push_str(CALL);
                out.push_str("{\"name\":\"");
                super::py_json_escape(&call.name, &mut out);
                out.push_str("\",\"args\":{");
                let mut args: Vec<_> = call.args.iter().collect();
                args.sort_by(|a, b| a.0.cmp(&b.0));
                for (i, (k, v)) in args.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    super::py_json_escape(k, &mut out);
                    out.push_str("\":");
                    compact_json(v, false, &mut out);
                }
                out.push_str("}}");
                out.push_str(END);
            }
            out.push_str(EOS);
        }
    }
    if let Some(effort) = effort {
        out.push_str(&effort);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_and_structured_dispatch_use_the_checkpoint_effort() {
        let marker_template = format!("{THOUGHT}{CALL}{EOS}");
        let plain = super::super::apply_chat_template_str(
            Some(&marker_template),
            &[("system", "s"), ("user", "u")],
            true,
        );
        assert_eq!(
            plain,
            "<|message_system|><|content_text|>s<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>u<|end_message|>"
        );
        let turns = [Turn {
            role: "user".into(),
            content: "u".into(),
            ..Turn::default()
        }];
        let s = super::super::apply_chat_template_tools_ex(
            Some(&marker_template),
            &turns,
            true,
            &[],
            &[],
            ThinkMode::Default,
            Some("minimal"),
            None,
        )
        .unwrap();
        assert!(s.contains("Thinking effort level: 0.1<|end_message|>"));
        assert!(s.ends_with("<|content_text|>u<|end_message|>"));
        assert!(
            super::super::apply_chat_template_enc(
                Some(&marker_template),
                &[("other", "")],
                false,
                None
            )
            .is_err()
        );
        assert!(super::super::template_has_tools_branch(&marker_template));
    }
}
