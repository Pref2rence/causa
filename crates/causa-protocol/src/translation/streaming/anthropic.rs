use std::collections::BTreeMap;

use causa_kernel::{ModelInvokeError, ModelStopReason, ServerToolStatus, StreamDelta};
use serde_json::{Value, json};

use super::{
    StreamLimits,
    common::{Budget, done, index, merge_usage, provider_error, string, undecodable},
};
use crate::translation::{
    anthropic::parse_anthropic_response, sse_parser::SseEvent, stop_reason,
    usage::model_usage_from_anthropic,
};

struct Block {
    wire: Value,
    arguments: String,
    saw_arguments: bool,
    /// The block closed with arguments that are not complete JSON.
    incomplete: bool,
    closed: bool,
    call_index: Option<usize>,
    server_tool_index: Option<usize>,
}

pub(super) struct Anthropic {
    budget: Budget,
    started: bool,
    stopped: bool,
    blocks: BTreeMap<usize, Block>,
    tools: usize,
    server_tools: usize,
    server_tool_by_id: BTreeMap<String, (usize, String)>,
    stop_reason: Option<String>,
    usage: Value,
    has_usage: bool,
}

impl Anthropic {
    pub fn new(limits: StreamLimits) -> Self {
        Self {
            budget: Budget::new(limits),
            started: false,
            stopped: false,
            blocks: BTreeMap::new(),
            tools: 0,
            server_tools: 0,
            server_tool_by_id: BTreeMap::new(),
            stop_reason: None,
            usage: json!({}),
            has_usage: false,
        }
    }
    pub fn event(&mut self, event: &SseEvent) -> Result<Vec<StreamDelta>, ModelInvokeError> {
        let value: Value = serde_json::from_str(&event.data)
            .map_err(|_| undecodable("Anthropic event contains invalid JSON"))?;
        let kind = string(&value, "type")?;
        if let Some(name) = &event.event
            && name != kind
            && name != "message"
        {
            return Err(undecodable("Anthropic SSE event/type mismatch"));
        }
        if kind == "error" {
            return Err(provider_error(
                value
                    .get("error")
                    .ok_or_else(|| undecodable("Anthropic missing error"))?,
            ));
        }
        if kind == "ping" {
            return Ok(Vec::new());
        }
        let mut deltas = Vec::new();
        match kind {
            "message_start" => {
                if self.started {
                    return Err(undecodable("Anthropic duplicate message_start"));
                }
                let message = value
                    .get("message")
                    .and_then(Value::as_object)
                    .ok_or_else(|| undecodable("Anthropic missing message"))?;
                if message
                    .get("content")
                    .and_then(Value::as_array)
                    .is_none_or(|c| !c.is_empty())
                {
                    return Err(undecodable(
                        "Anthropic message_start must have empty content",
                    ));
                }
                if message.get("stop_reason").is_some_and(|r| !r.is_null()) {
                    return Err(undecodable("Anthropic message_start contains stop_reason"));
                }
                self.started = true;
                if let Some(usage) = message.get("usage").filter(|u| !u.is_null()) {
                    merge_usage(&mut self.usage, usage, &mut self.budget)?;
                    self.has_usage = true;
                    deltas.push(StreamDelta::Usage(model_usage_from_anthropic(&self.usage)));
                }
            }
            "content_block_start" => {
                self.require_active()?;
                if self.stopped {
                    return Err(undecodable("Anthropic block after message_delta"));
                }
                self.budget.item(self.blocks.len())?;
                let i = index(&value, "index")?;
                if i != self.blocks.len() {
                    return Err(undecodable(
                        "Anthropic block index must follow declaration order",
                    ));
                }
                let wire = value
                    .get("content_block")
                    .cloned()
                    .ok_or_else(|| undecodable("Anthropic missing content_block"))?;
                let block_type = string(&wire, "type")?.to_owned();
                self.budget.add(block_type.len())?;
                let mut call_index = None;
                let mut server_tool_index = None;
                let mut server_tool_delta = None;
                match block_type.as_str() {
                    "text" => {
                        let text = string(&wire, "text")?;
                        self.budget.add(text.len())?;
                        if !text.is_empty() {
                            deltas.push(StreamDelta::TextDelta { delta: text.into() });
                        }
                    }
                    "thinking" => {
                        let text = string(&wire, "thinking")?;
                        self.budget.add(text.len())?;
                        if let Some(sig) = wire.get("signature") {
                            self.budget.add(
                                sig.as_str()
                                    .ok_or_else(|| undecodable("Anthropic invalid signature"))?
                                    .len(),
                            )?;
                        }
                        if !text.is_empty() {
                            deltas.push(StreamDelta::ReasoningDelta { delta: text.into() });
                        }
                    }
                    "tool_use" => {
                        let id = string(&wire, "id")?;
                        let name = string(&wire, "name")?;
                        if id.is_empty() || name.is_empty() {
                            return Err(undecodable("Anthropic empty tool identity"));
                        }
                        if self
                            .blocks
                            .values()
                            .any(|b| b.wire.get("id").and_then(Value::as_str) == Some(id))
                        {
                            return Err(undecodable("Anthropic duplicate tool id"));
                        }
                        if !wire.get("input").is_some_and(Value::is_object) {
                            return Err(undecodable("Anthropic tool input must be an object"));
                        }
                        self.budget.add(id.len() + name.len())?;
                        call_index = Some(self.tools);
                        self.tools += 1;
                        deltas.push(StreamDelta::ToolCallDelta {
                            call_index: call_index.expect("tool index"),
                            provider_call_id: Some(id.into()),
                            name_delta: Some(name.into()),
                            arguments_delta: None,
                        });
                    }
                    "server_tool_use" => {
                        let id = string(&wire, "id")?;
                        let name = string(&wire, "name")?;
                        if id.is_empty() || name.is_empty() {
                            return Err(undecodable("Anthropic empty server tool identity"));
                        }
                        if self
                            .blocks
                            .values()
                            .any(|b| b.wire.get("id").and_then(Value::as_str) == Some(id))
                        {
                            return Err(undecodable("Anthropic duplicate tool id"));
                        }
                        if !wire.get("input").is_some_and(Value::is_object) {
                            return Err(undecodable(
                                "Anthropic server tool input must be an object",
                            ));
                        }
                        self.budget.add(id.len() + name.len())?;
                        let index = self.server_tools;
                        self.server_tools += 1;
                        self.server_tool_by_id
                            .insert(id.to_string(), (index, name.to_string()));
                        server_tool_index = Some(index);
                        server_tool_delta = Some(StreamDelta::ServerToolDelta {
                            call_index: index,
                            provider_call_id: Some(id.into()),
                            tool_name: name.into(),
                            status: ServerToolStatus::Started,
                            detail: None,
                        });
                    }
                    other if other.ends_with("_tool_result") => {
                        let tool_use_id = wire
                            .get("tool_use_id")
                            .map(|value| {
                                value.as_str().ok_or_else(|| {
                                    undecodable("Anthropic invalid server tool result id")
                                })
                            })
                            .transpose()?;
                        if tool_use_id.is_some_and(str::is_empty) {
                            return Err(undecodable("Anthropic empty server tool result id"));
                        }
                        let (index, name) = tool_use_id
                            .and_then(|id| self.server_tool_by_id.get(id).cloned())
                            .unwrap_or_else(|| {
                                let index = self.server_tools;
                                self.server_tools += 1;
                                (index, block_type.clone())
                            });
                        server_tool_delta = Some(StreamDelta::ServerToolDelta {
                            call_index: index,
                            provider_call_id: tool_use_id.map(str::to_string),
                            tool_name: name,
                            status: ServerToolStatus::Completed,
                            detail: None,
                        });
                    }
                    _ => {}
                }
                // Every block is kept as the complete parser stores it:
                // `text` and `tool_use` residue, `thinking` with its
                // signature, `redacted_thinking` and unknown block types as
                // sealed material. Nothing is stripped; every field the
                // stream delivers is budgeted like any output.
                let object = wire
                    .as_object()
                    .ok_or_else(|| undecodable("Anthropic block must be an object"))?;
                let known: &[&str] = match block_type.as_str() {
                    "text" => &["type", "text"],
                    "tool_use" | "server_tool_use" => &["type", "id", "name", "input"],
                    _ => &[],
                };
                for (key, value) in object.iter() {
                    if !known.contains(&key.as_str()) {
                        self.budget.add(
                            key.len()
                                + serde_json::to_vec(value)
                                    .map_err(|_| undecodable("Anthropic invalid field"))?
                                    .len(),
                        )?;
                    }
                }
                if matches!(block_type.as_str(), "tool_use" | "server_tool_use") {
                    self.budget.add(
                        serde_json::to_vec(&wire["input"])
                            .map_err(|_| undecodable("Anthropic invalid input"))?
                            .len(),
                    )?;
                }
                if let Some(delta) = server_tool_delta {
                    deltas.push(delta);
                }
                self.blocks.insert(
                    i,
                    Block {
                        wire,
                        arguments: String::new(),
                        saw_arguments: false,
                        incomplete: false,
                        closed: false,
                        call_index,
                        server_tool_index,
                    },
                );
            }
            "content_block_delta" => {
                self.require_active()?;
                if self.stopped {
                    return Err(undecodable("Anthropic delta after message_delta"));
                }
                let i = index(&value, "index")?;
                let block = self
                    .blocks
                    .get_mut(&i)
                    .ok_or_else(|| undecodable("Anthropic delta for undeclared block"))?;
                if block.closed {
                    return Err(undecodable("Anthropic delta for closed block"));
                }
                let delta = value
                    .get("delta")
                    .ok_or_else(|| undecodable("Anthropic missing delta"))?;
                let delta_type = string(delta, "type")?;
                let block_type = string(&block.wire, "type")?;
                let (field, delta_field) = match delta_type {
                    "text_delta" if block_type == "text" => ("text", "text"),
                    "thinking_delta" if block_type == "thinking" => ("thinking", "thinking"),
                    "signature_delta" if block_type == "thinking" => ("signature", "signature"),
                    "input_json_delta" if block_type == "tool_use" => {
                        let text = string(delta, "partial_json")?;
                        self.budget.add(text.len())?;
                        block.arguments.push_str(text);
                        block.saw_arguments = true;
                        deltas.push(StreamDelta::ToolCallDelta {
                            call_index: block.call_index.expect("tool index"),
                            provider_call_id: None,
                            name_delta: None,
                            arguments_delta: Some(text.into()),
                        });
                        return Ok(deltas);
                    }
                    "citations_delta" if block_type == "text" => {
                        // Citations arrive as deltas and belong to the block's
                        // wire residue, appended in delivery order.
                        let citation = delta
                            .get("citation")
                            .ok_or_else(|| undecodable("Anthropic missing citation"))?;
                        self.budget.add(
                            serde_json::to_vec(citation)
                                .map_err(|_| undecodable("Anthropic invalid citation"))?
                                .len(),
                        )?;
                        let object = block.wire.as_object_mut().expect("validated block");
                        let citations = object.entry("citations").or_insert_with(|| json!([]));
                        if !citations.is_array() {
                            *citations = json!([]);
                        }
                        citations
                            .as_array_mut()
                            .expect("citations array")
                            .push(citation.clone());
                        return Ok(deltas);
                    }
                    // Any other block that declared an object `input` (a
                    // server-side tool call, kept as sealed material) receives
                    // it the same way. The fragments rebuild the block so it
                    // matches the batch form; they are not client tool-call
                    // observations.
                    "input_json_delta"
                        if !matches!(block_type, "text" | "thinking")
                            && block.wire.get("input").is_some_and(Value::is_object) =>
                    {
                        let text = string(delta, "partial_json")?;
                        self.budget.add(text.len())?;
                        block.arguments.push_str(text);
                        block.saw_arguments = true;
                        if let Some(index) = block.server_tool_index {
                            let id = block
                                .wire
                                .get("id")
                                .and_then(Value::as_str)
                                .map(str::to_string);
                            let name = block
                                .wire
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            deltas.push(StreamDelta::ServerToolDelta {
                                call_index: index,
                                provider_call_id: id,
                                tool_name: name,
                                status: ServerToolStatus::InProgress,
                                detail: Some(text.into()),
                            });
                        }
                        return Ok(deltas);
                    }
                    "text_delta" | "thinking_delta" | "signature_delta" | "input_json_delta"
                    | "citations_delta" => {
                        return Err(undecodable("Anthropic delta/block type conflict"));
                    }
                    // A delta this decoder has no rule for cannot be applied,
                    // and a block missing part of its content must not become
                    // material that is replayed verbatim. The diagnostic is
                    // static: the wire value is provider-controlled.
                    _ => {
                        return Err(undecodable(
                            "Anthropic unsupported content block delta type",
                        ));
                    }
                };
                let text = string(delta, delta_field)?;
                self.budget.add(text.len())?;
                let target = block
                    .wire
                    .as_object_mut()
                    .expect("validated block")
                    .entry(field)
                    .or_insert_with(|| Value::String(String::new()));
                if !target.is_string() {
                    return Err(undecodable("Anthropic invalid block field"));
                }
                // serde_json strings have no mutable string accessor; take the
                // existing value to append without copying its accumulated prefix.
                let mut accumulated = match std::mem::replace(&mut block.wire[field], Value::Null) {
                    Value::String(s) => s,
                    _ => unreachable!("validated string"),
                };
                accumulated.push_str(text);
                block.wire[field] = Value::String(accumulated);
                if field == "text" {
                    deltas.push(StreamDelta::TextDelta { delta: text.into() });
                }
                if field == "thinking" {
                    deltas.push(StreamDelta::ReasoningDelta { delta: text.into() });
                }
            }
            "content_block_stop" => {
                self.require_active()?;
                if self.stopped {
                    return Err(undecodable("Anthropic block stop after message_delta"));
                }
                let block = self
                    .blocks
                    .get_mut(&index(&value, "index")?)
                    .ok_or_else(|| undecodable("Anthropic stop for undeclared block"))?;
                if block.closed {
                    return Err(undecodable("Anthropic duplicate block stop"));
                }
                if block.saw_arguments {
                    // Arguments that do not parse are judged at the message
                    // end, which knows why the response stopped.
                    match serde_json::from_str::<Value>(&block.arguments) {
                        Ok(input) if input.is_object() => block.wire["input"] = input,
                        Ok(_) => {
                            return Err(undecodable("Anthropic tool arguments must be an object"));
                        }
                        Err(_) => block.incomplete = true,
                    }
                    block.arguments.clear();
                }
                block.closed = true;
            }
            "message_delta" => {
                self.require_active()?;
                if self.blocks.values().any(|b| !b.closed) {
                    return Err(undecodable("Anthropic message_delta before block closure"));
                }
                let delta = value
                    .get("delta")
                    .ok_or_else(|| undecodable("Anthropic missing message delta"))?;
                if let Some(reason) = delta.get("stop_reason").filter(|r| !r.is_null()) {
                    let reason = reason
                        .as_str()
                        .ok_or_else(|| undecodable("Anthropic invalid stop_reason"))?;
                    // The value is recorded verbatim and classified by the same
                    // mapping table the batch parser uses. An unknown value is
                    // not an error here: it becomes Unrecognized downstream.
                    if self.stop_reason.as_deref().is_some_and(|old| old != reason) {
                        return Err(undecodable("Anthropic stop_reason changed"));
                    }
                    self.stop_reason = Some(reason.into());
                    self.stopped = true;
                }
                if let Some(usage) = value.get("usage").filter(|u| !u.is_null()) {
                    merge_usage(&mut self.usage, usage, &mut self.budget)?;
                    self.has_usage = true;
                    deltas.push(StreamDelta::Usage(model_usage_from_anthropic(&self.usage)));
                }
            }
            "message_stop" => {
                self.require_active()?;
                if self.blocks.values().any(|b| !b.closed) {
                    return Err(undecodable("Anthropic message_stop with open blocks"));
                }
                let reason = self
                    .stop_reason
                    .as_ref()
                    .ok_or_else(|| undecodable("Anthropic message_stop without stop_reason"))?;
                // The token limit can stop the response inside its last
                // block. That block is left out: nothing could execute the
                // call, and the stop reason says what happened. Incomplete
                // arguments anywhere else are a broken stream.
                let cut_off = stop_reason::anthropic(reason) == ModelStopReason::MaxTokens;
                let mut blocks = std::mem::take(&mut self.blocks);
                if cut_off && blocks.last_key_value().is_some_and(|(_, b)| b.incomplete) {
                    blocks.pop_last();
                }
                if blocks.values().any(|b| b.incomplete) {
                    return Err(undecodable("Anthropic malformed tool arguments"));
                }
                let content: Vec<Value> = blocks.into_values().map(|b| b.wire).collect();
                let mut wire = json!({"content":content,"stop_reason":reason});
                if self.has_usage {
                    wire["usage"] = std::mem::take(&mut self.usage);
                }
                deltas.push(done(parse_anthropic_response(&wire)?));
            }
            _ => {}
        }
        Ok(deltas)
    }
    fn require_active(&self) -> Result<(), ModelInvokeError> {
        if !self.started {
            return Err(undecodable("Anthropic event before message_start"));
        }
        Ok(())
    }
}
