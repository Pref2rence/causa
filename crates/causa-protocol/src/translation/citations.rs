//! Read-only citation extraction from protocol text annotations and citations.
//!
//! These helpers never alter response text or wire residue: they only project
//! display fields the provider included in an annotation or citation object.

use causa_kernel::Citation;
use serde_json::Value;

/// Collect Responses `output_text.annotations` entries in wire order.
pub(crate) fn push_responses_annotations(part: &Value, out: &mut Vec<Citation>) {
    for annotation in part
        .get("annotations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(citation) = responses_annotation(annotation) {
            out.push(citation);
        }
    }
}

/// Collect Anthropic `text.citations` entries in wire order.
pub(crate) fn push_anthropic_citations(block: &Value, out: &mut Vec<Citation>) {
    for citation in block
        .get("citations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(citation) = anthropic_citation(citation) {
            out.push(citation);
        }
    }
}

fn responses_annotation(value: &Value) -> Option<Citation> {
    let object = value.as_object()?;
    let mut citation = Citation::default();
    citation.kind = string_field(object, "type");
    citation.url = string_field(object, "url");
    citation.title = string_field(object, "title");
    citation.cited_text = string_field(object, "cited_text");
    citation.start_index = index_field(object, &["start_index"]);
    citation.end_index = index_field(object, &["end_index"]);
    has_content(&citation).then_some(citation)
}

fn anthropic_citation(value: &Value) -> Option<Citation> {
    let object = value.as_object()?;
    let mut citation = Citation::default();
    citation.kind = string_field(object, "type");
    citation.url = string_field(object, "url");
    citation.title =
        string_field(object, "title").or_else(|| string_field(object, "document_title"));
    citation.cited_text = string_field(object, "cited_text");
    citation.start_index = index_field(
        object,
        &[
            "start_index",
            "start_char_index",
            "start_page_number",
            "start_block_index",
        ],
    );
    citation.end_index = index_field(
        object,
        &[
            "end_index",
            "end_char_index",
            "end_page_number",
            "end_block_index",
        ],
    );
    has_content(&citation).then_some(citation)
}

fn has_content(citation: &Citation) -> bool {
    citation.kind.is_some()
        || citation.url.is_some()
        || citation.title.is_some()
        || citation.cited_text.is_some()
        || citation.start_index.is_some()
        || citation.end_index.is_some()
}

fn string_field(object: &serde_json::Map<String, Value>, key: &str) -> Option<String> {
    object.get(key).and_then(Value::as_str).map(str::to_string)
}

fn index_field(object: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<usize> {
    keys.iter().find_map(|key| {
        let value = object.get(*key)?.as_u64()?;
        usize::try_from(value).ok()
    })
}
