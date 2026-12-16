use super::state::{Item, Responses};
use crate::translation::streaming::common::{Budget, index, string, undecodable};
use causa_kernel::{ModelInvokeError, StreamDelta};
use serde_json::Value;

impl Responses {
    pub(super) fn content_event(
        &mut self,
        kind: &str,
        value: &Value,
    ) -> Result<Vec<StreamDelta>, ModelInvokeError> {
        let mut deltas = Vec::new();
        match kind {
            "response.content_part.added" | "response.reasoning_summary_part.added" => {
                self.budget.item(self.parts)?;
                let item = Self::item(&mut self.items, value)?;
                let part = value
                    .get("part")
                    .ok_or_else(|| undecodable("Responses missing part"))?;
                let part_type = string(part, "type")?;
                if matches!(
                    part_type,
                    "output_text" | "summary_text" | "reasoning_text" | "refusal"
                ) {
                    // A part opens empty; some servers omit the empty string.
                    let field = text_field(part_type);
                    let initial = match part.get(field) {
                        None | Some(Value::Null) => "",
                        Some(_) => string(part, field)?,
                    };
                    self.budget.add(initial.len())?;
                    if !initial.is_empty() && part_type == "output_text" {
                        deltas.push(StreamDelta::TextDelta {
                            delta: initial.into(),
                        });
                    }
                    if !initial.is_empty() && matches!(part_type, "summary_text" | "reasoning_text")
                    {
                        deltas.push(StreamDelta::ReasoningDelta {
                            delta: initial.into(),
                        });
                    }
                }
                if kind == "response.content_part.added" {
                    // A reasoning item streams its raw reasoning as
                    // `reasoning_text` parts; a message never does. Each part
                    // type thus belongs to one item kind, which the delta and
                    // done checks below rely on.
                    let fits = match item.kind.as_str() {
                        "message" => part_type != "reasoning_text",
                        "reasoning" => part_type == "reasoning_text",
                        _ => false,
                    };
                    if !fits {
                        return Err(undecodable("Responses content part for this item kind"));
                    }
                    let i = index(value, "content_index")?;
                    if i != item.parts.len() {
                        return Err(undecodable("Responses invalid content part order"));
                    }
                    self.budget.add(part_type.len())?;
                    item.parts.insert(i, part_type.into());
                } else {
                    if item.kind != "reasoning" || part_type != "summary_text" {
                        return Err(undecodable("Responses invalid reasoning summary part"));
                    }
                    let i = index(value, "summary_index")?;
                    if i != item.summaries.len() {
                        return Err(undecodable("Responses invalid summary part order"));
                    }
                    item.summaries.insert(i);
                }
                self.parts += 1;
            }
            "response.output_text.delta"
            | "response.refusal.delta"
            | "response.reasoning_text.delta"
            | "response.reasoning_summary_text.delta"
            | "response.function_call_arguments.delta" => {
                let item = Self::item(&mut self.items, value)?;
                let delta = string(value, "delta")?;
                self.budget.add(delta.len())?;
                match kind {
                    "response.function_call_arguments.delta" => {
                        if item.kind != "function_call" || item.arguments_done {
                            return Err(undecodable("Responses arguments delta outside open tool"));
                        }
                        item.arguments.push_str(delta);
                        deltas.push(StreamDelta::ToolCallDelta {
                            call_index: item.call_index.expect("tool index"),
                            provider_call_id: None,
                            name_delta: None,
                            arguments_delta: Some(delta.into()),
                        });
                    }
                    "response.reasoning_summary_text.delta" => {
                        let i = index(value, "summary_index")?;
                        Self::open_summary(
                            item,
                            i,
                            &mut self.parts,
                            &self.budget,
                            true,
                            "Responses reasoning delta outside open summary",
                        )?;
                        deltas.push(StreamDelta::ReasoningDelta {
                            delta: delta.into(),
                        });
                    }
                    _ => {
                        let i = index(value, "content_index")?;
                        let expected = text_part(kind);
                        if item.parts.get(&i).map(String::as_str) != Some(expected)
                            || item.closed_parts.contains(&i)
                        {
                            return Err(undecodable(
                                "Responses text delta outside matching open part",
                            ));
                        }
                        match expected {
                            "output_text" => deltas.push(StreamDelta::TextDelta {
                                delta: delta.into(),
                            }),
                            "reasoning_text" => deltas.push(StreamDelta::ReasoningDelta {
                                delta: delta.into(),
                            }),
                            _ => {}
                        }
                    }
                }
            }
            "response.function_call_arguments.done" => {
                let item = Self::item(&mut self.items, value)?;
                if item.kind != "function_call" || item.arguments_done {
                    return Err(undecodable("Responses invalid arguments done order"));
                }
                if let Some(name) = value.get("name")
                    && name.as_str() != item.name.as_deref()
                {
                    return Err(undecodable("Responses tool name changed"));
                }
                // Checked at the terminal, which knows why the response stopped.
                let args = string(value, "arguments")?;
                self.budget.add(args.len())?;
                item.arguments.clear();
                item.arguments_done = true;
            }
            "response.output_text.done"
            | "response.refusal.done"
            | "response.reasoning_text.done"
            | "response.reasoning_summary_text.done" => {
                let item = Self::item(&mut self.items, value)?;
                if kind == "response.reasoning_summary_text.done" {
                    let i = index(value, "summary_index")?;
                    Self::open_summary(
                        item,
                        i,
                        &mut self.parts,
                        &self.budget,
                        true,
                        "Responses invalid summary done order",
                    )?;
                    item.closed_summaries.insert(i);
                    self.budget.add(string(value, "text")?.len())?;
                } else {
                    let i = index(value, "content_index")?;
                    let expected = text_part(kind);
                    if item.parts.get(&i).map(String::as_str) != Some(expected)
                        || !item.closed_parts.insert(i)
                    {
                        return Err(undecodable("Responses invalid text done order"));
                    }
                    self.budget
                        .add(string(value, text_field(expected))?.len())?;
                }
            }
            "response.content_part.done" | "response.reasoning_summary_part.done" => {
                let item = Self::item(&mut self.items, value)?;
                let part = value
                    .get("part")
                    .ok_or_else(|| undecodable("Responses missing completed part"))?;
                if kind == "response.content_part.done" {
                    let i = index(value, "content_index")?;
                    if item.parts.get(&i).map(String::as_str) != Some(string(part, "type")?) {
                        return Err(undecodable("Responses completed part identity changed"));
                    }
                    if !item.completed_parts.insert(i) {
                        return Err(undecodable("Responses duplicate completed content part"));
                    }
                    let part_type = string(part, "type")?;
                    if matches!(part_type, "output_text" | "reasoning_text" | "refusal") {
                        string(part, text_field(part_type))?;
                    }
                    item.closed_parts.insert(i);
                } else {
                    let i = index(value, "summary_index")?;
                    if string(part, "type")? != "summary_text" {
                        return Err(undecodable("Responses invalid completed summary"));
                    }
                    Self::open_summary(
                        item,
                        i,
                        &mut self.parts,
                        &self.budget,
                        false,
                        "Responses invalid completed summary",
                    )?;
                    string(part, "text")?;
                    if !item.completed_summaries.insert(i) {
                        return Err(undecodable("Responses duplicate completed summary part"));
                    }
                    item.closed_summaries.insert(i);
                }
                self.budget.snapshot(part)?;
            }
            _ => unreachable!("content event dispatch"),
        }
        Ok(deltas)
    }

    /// Ensures `summary_index` is registered on a `reasoning` item, opening the
    /// next sequential index implicitly when a compatible server omits
    /// `response.reasoning_summary_part.added`.
    fn open_summary(
        item: &mut Item,
        summary_index: usize,
        parts: &mut usize,
        budget: &Budget,
        reject_closed: bool,
        err: &'static str,
    ) -> Result<(), ModelInvokeError> {
        if item.kind != "reasoning"
            || (reject_closed && item.closed_summaries.contains(&summary_index))
        {
            return Err(undecodable(err));
        }
        if !item.summaries.contains(&summary_index) {
            if summary_index != item.summaries.len() {
                return Err(undecodable(err));
            }
            budget.item(*parts)?;
            item.summaries.insert(summary_index);
            *parts += 1;
        }
        Ok(())
    }
}

/// The part type a text delta or done event writes to.
fn text_part(kind: &str) -> &'static str {
    match kind {
        "response.output_text.delta" | "response.output_text.done" => "output_text",
        "response.reasoning_text.delta" | "response.reasoning_text.done" => "reasoning_text",
        _ => "refusal",
    }
}

/// The field holding a text part's string.
fn text_field(part_type: &str) -> &'static str {
    if part_type == "refusal" {
        "refusal"
    } else {
        "text"
    }
}
