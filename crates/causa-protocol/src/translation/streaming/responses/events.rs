use super::state::{Item, Responses, ServerToolState};
use crate::translation::streaming::common::{done, index, provider_error, string, undecodable};
use crate::translation::{
    openai_responses::parse_openai_responses_output, sse_parser::SseEvent, stop_reason,
    usage::model_usage_from_openai_responses,
};
use causa_kernel::{ModelInvokeError, ModelStopReason, ServerToolStatus, StreamDelta};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

impl Responses {
    pub fn event(&mut self, event: &SseEvent) -> Result<Vec<StreamDelta>, ModelInvokeError> {
        let value: Value = serde_json::from_str(&event.data)
            .map_err(|_| undecodable("Responses event contains invalid JSON"))?;
        let kind = string(&value, "type")?;
        if let Some(name) = &event.event
            && name != kind
            && name != "message"
        {
            return Err(undecodable("Responses SSE event/type mismatch"));
        }
        let mut deltas = Vec::new();
        if let Some((expected_kind, status)) = server_tool_progress(kind) {
            let item = Self::item(&mut self.items, &value)?;
            if item.kind != expected_kind {
                return Err(undecodable(
                    "Responses server tool progress event for another item kind",
                ));
            }
            let Some(server) = item.server_tool.as_mut() else {
                return Err(undecodable(
                    "Responses server tool progress event for a non-tool item",
                ));
            };
            if server.status == ServerToolStatus::Completed {
                return Err(undecodable(
                    "Responses server tool progress event after completion",
                ));
            }
            server.status = status;
            let delta = StreamDelta::ServerToolDelta {
                call_index: server.index,
                provider_call_id: Some(item.id.clone()),
                tool_name: item.kind.clone(),
                status,
                detail: None,
            };
            self.budget.add(expected_kind.len())?;
            deltas.push(delta);
            return Ok(deltas);
        }
        match kind {
            "error" => {
                // The documented event is flat: `code` and `message` sit beside
                // the event's own `type`, which is not an error code.
                let flat = serde_json::json!({
                    "code": value.get("code"),
                    "message": value.get("message"),
                });
                let nested = value.get("error").filter(|error| !error.is_null());
                return Err(provider_error(nested.unwrap_or(&flat)));
            }
            "response.created" | "response.in_progress" => {
                let response = value
                    .get("response")
                    .ok_or_else(|| undecodable("Responses missing response"))?;
                self.response_id(response)?;
                let status = string(response, "status")?;
                if status != "in_progress" && status != "queued" {
                    return Err(undecodable("Responses invalid initial status"));
                }
            }
            "response.output_item.added" => {
                let i = index(&value, "output_index")?;
                self.budget.item(self.items.len())?;
                if i != self.items.len() {
                    return Err(undecodable(
                        "Responses output index must follow declaration order",
                    ));
                }
                let wire = value
                    .get("item")
                    .ok_or_else(|| undecodable("Responses missing item"))?;
                let id = string(wire, "id")?;
                let item_type = string(wire, "type")?;
                if self.items.values().any(|item| item.id == id) {
                    return Err(undecodable("Responses duplicate item id"));
                }
                if id.is_empty() {
                    return Err(undecodable("Responses empty item id"));
                }
                if item_type == "message" && !wire.get("content").is_some_and(Value::is_array) {
                    return Err(undecodable("Responses message content must be an array"));
                }
                if item_type == "reasoning" && !wire.get("summary").is_some_and(Value::is_array) {
                    return Err(undecodable("Responses reasoning summary must be an array"));
                }
                self.budget.add(id.len() + item_type.len())?;
                let mut item = Item {
                    id: id.into(),
                    kind: item_type.into(),
                    call_id: None,
                    name: None,
                    call_index: None,
                    arguments: String::new(),
                    arguments_done: false,
                    closed: false,
                    parts: BTreeMap::new(),
                    closed_parts: BTreeSet::new(),
                    completed_parts: BTreeSet::new(),
                    summaries: BTreeSet::new(),
                    closed_summaries: BTreeSet::new(),
                    completed_summaries: BTreeSet::new(),
                    server_tool: None,
                };
                let mut server_tool_started = None;
                if item_type == "function_call" {
                    let call_id = string(wire, "call_id")?;
                    let name = string(wire, "name")?;
                    if call_id.is_empty() || name.is_empty() {
                        return Err(undecodable("Responses empty tool identity"));
                    }
                    if self
                        .items
                        .values()
                        .any(|item| item.call_id.as_deref() == Some(call_id))
                    {
                        return Err(undecodable("Responses duplicate call id"));
                    }
                    // A call opens with no arguments yet; some servers omit
                    // the empty string instead of sending it.
                    let arguments = match wire.get("arguments") {
                        None | Some(Value::Null) => "",
                        Some(_) => string(wire, "arguments")?,
                    };
                    self.budget
                        .add(call_id.len() + name.len() + arguments.len())?;
                    item.call_id = Some(call_id.into());
                    item.name = Some(name.into());
                    item.arguments = arguments.into();
                    item.call_index = Some(self.tools);
                    self.tools += 1;
                    deltas.push(StreamDelta::ToolCallDelta {
                        call_index: item.call_index.expect("tool index"),
                        provider_call_id: item.call_id.clone(),
                        name_delta: item.name.clone(),
                        arguments_delta: if arguments.is_empty() {
                            None
                        } else {
                            Some(arguments.into())
                        },
                    });
                } else if !matches!(item_type, "message" | "reasoning" | "refusal") {
                    let index = self.server_tools;
                    self.server_tools += 1;
                    item.server_tool = Some(ServerToolState {
                        index,
                        status: ServerToolStatus::Started,
                    });
                    server_tool_started = Some(StreamDelta::ServerToolDelta {
                        call_index: index,
                        provider_call_id: Some(id.to_string()),
                        tool_name: item_type.to_string(),
                        status: ServerToolStatus::Started,
                        detail: None,
                    });
                }
                self.items.insert(i, item);
                if let Some(delta) = server_tool_started {
                    deltas.push(delta);
                }
            }
            "response.content_part.added"
            | "response.reasoning_summary_part.added"
            | "response.output_text.delta"
            | "response.refusal.delta"
            | "response.reasoning_text.delta"
            | "response.reasoning_summary_text.delta"
            | "response.function_call_arguments.delta"
            | "response.function_call_arguments.done"
            | "response.output_text.done"
            | "response.refusal.done"
            | "response.reasoning_text.done"
            | "response.reasoning_summary_text.done"
            | "response.content_part.done"
            | "response.reasoning_summary_part.done" => {
                deltas.extend(self.content_event(kind, &value)?);
            }
            "response.output_item.done" => {
                let i = index(&value, "output_index")?;
                let item = self
                    .items
                    .get_mut(&i)
                    .ok_or_else(|| undecodable("Responses done for undeclared item"))?;
                if item.closed {
                    return Err(undecodable("Responses duplicate item done"));
                }
                let wire = value
                    .get("item")
                    .ok_or_else(|| undecodable("Responses missing completed item"))?;
                Self::identity(item, wire)?;
                let mut server_tool_done = None;
                if item.kind == "function_call" {
                    // Whether the arguments are complete is decided at the
                    // terminal, which knows why the response stopped.
                    string(wire, "arguments")?;
                    item.arguments.clear();
                    item.arguments_done = true;
                } else if let Some(server) = item.server_tool.as_mut()
                    && server.status != ServerToolStatus::Completed
                {
                    server.status = ServerToolStatus::Completed;
                    server_tool_done = Some(StreamDelta::ServerToolDelta {
                        call_index: server.index,
                        provider_call_id: Some(item.id.clone()),
                        tool_name: item.kind.clone(),
                        status: ServerToolStatus::Completed,
                        detail: None,
                    });
                }
                self.budget.snapshot(wire)?;
                item.closed = true;
                if let Some(delta) = server_tool_done {
                    deltas.push(delta);
                }
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                let response = value
                    .get("response")
                    .ok_or_else(|| undecodable("Responses missing terminal response"))?;
                self.response_id(response)?;
                let expected = kind.strip_prefix("response.").expect("response prefix");
                if string(response, "status")? != expected {
                    return Err(undecodable("Responses terminal event/status mismatch"));
                }
                self.budget.snapshot(response)?;
                if expected == "failed" {
                    return Err(provider_error(
                        response.get("error").unwrap_or(&Value::Null),
                    ));
                }
                let output = response
                    .get("output")
                    .and_then(Value::as_array)
                    .ok_or_else(|| undecodable("Responses terminal output must be an array"))?;
                if output.len() > self.budget.limits.max_items {
                    return Err(undecodable("Responses terminal exceeds max_items"));
                }
                // Terminal snapshot may replace advisory text and arguments,
                // while every declared output identity and tool ordinal stays fixed.
                if output.len() != self.items.len() {
                    return Err(undecodable("Responses terminal output declarations differ"));
                }
                // The token limit can stop the response inside its last
                // item; the batch parser leaves that call out.
                let reason = response
                    .get("incomplete_details")
                    .and_then(|details| details.get("reason"))
                    .and_then(Value::as_str);
                let cut_off =
                    stop_reason::responses(expected, reason) == ModelStopReason::MaxTokens;
                let mut tool_index = 0;
                for (i, wire) in output.iter().enumerate() {
                    let item = self.items.get(&i).ok_or_else(|| {
                        undecodable("Responses terminal missing item declaration")
                    })?;
                    Self::identity(item, wire)?;
                    if item.kind == "function_call" {
                        if item.call_index != Some(tool_index) {
                            return Err(undecodable("Responses terminal tool order changed"));
                        }
                        let arguments = string(wire, "arguments")?;
                        if !(cut_off && i + 1 == output.len()) {
                            Self::arguments(arguments)?;
                        }
                        tool_index += 1;
                    }
                    if let Some(parts) = wire
                        .get("content")
                        .or_else(|| wire.get("summary"))
                        .and_then(Value::as_array)
                        && parts.len() > self.budget.limits.max_items
                    {
                        return Err(undecodable("Responses terminal parts exceed max_items"));
                    }
                }
                let output = parse_openai_responses_output(response)?;
                if let Some(usage) = response.get("usage").filter(|v| v.is_object()) {
                    deltas.push(StreamDelta::Usage(model_usage_from_openai_responses(usage)));
                }
                deltas.push(done(output));
            }
            _ => {}
        }
        Ok(deltas)
    }
}

/// Recognizes a provider-defined server-tool progress event
/// `response.<tool_call_kind>.<status>` and maps its status.
fn server_tool_progress(kind: &str) -> Option<(&str, ServerToolStatus)> {
    let rest = kind.strip_prefix("response.")?;
    let (name, status) = rest.rsplit_once('.')?;
    if !name.ends_with("_call") {
        return None;
    }
    let status = match status {
        "in_progress" => ServerToolStatus::InProgress,
        "searching" => ServerToolStatus::Searching,
        "completed" => ServerToolStatus::Completed,
        _ => return None,
    };
    Some((name, status))
}
