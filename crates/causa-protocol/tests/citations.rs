//! Read-only citation observations keep facts and replay byte-equivalent.
use causa_kernel::{
    BlockId, CacheDirective, ContextBlock, ContextFrame, GenerationOptions, ModelOutput, ModelRef,
    Role, StreamDelta,
};
use causa_protocol::Protocol;
use causa_protocol::translation::anthropic::{parse_anthropic_response, render_anthropic_messages};
use causa_protocol::translation::media::MediaSet;
use causa_protocol::translation::openai_responses::{
    parse_openai_responses_output, render_openai_responses_input,
};
use causa_protocol::translation::render_options::{AnthropicRenderOptions, ResponsesRenderOptions};
use causa_protocol::translation::streaming::{StreamDecoder, StreamLimits};
use serde_json::{Value, json};

fn user_block() -> ContextBlock {
    ContextBlock::text(BlockId::new(uuid::Uuid::from_u128(1)), Role::User, "hi")
}

fn frame_of(output: &ModelOutput) -> ContextFrame {
    let ids: Vec<BlockId> = (0..output.response.block_count())
        .map(|n| BlockId::new(uuid::Uuid::from_u128(100 + n as u128)))
        .collect();
    let mut blocks = vec![user_block()];
    blocks.extend(
        output
            .response
            .to_blocks(output.stop_reason, &ids)
            .expect("conversion"),
    );
    ContextFrame { blocks }
}

fn responses_body() -> Value {
    json!({
        "status": "completed",
        "output": [{
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": "It is sunny.",
                "annotations": [
                    {
                        "type": "url_citation",
                        "url": "https://example.test/weather",
                        "title": "Weather",
                        "start_index": 0,
                        "end_index": 4,
                    },
                    {
                        "type": "url_citation",
                        "url": "https://example.test/oslo",
                        "title": "Oslo",
                        "cited_text": "sunny",
                    },
                ],
            }],
        }],
    })
}

#[test]
fn responses_annotations_project_without_changing_text_or_replay() {
    let body = responses_body();
    let output = parse_openai_responses_output(&body).unwrap();
    assert_eq!(output.response.text(), "It is sunny.");
    assert_eq!(output.citations.len(), 2);
    assert_eq!(output.citations[0].kind.as_deref(), Some("url_citation"));
    assert_eq!(
        output.citations[0].url.as_deref(),
        Some("https://example.test/weather")
    );
    assert_eq!(output.citations[0].title.as_deref(), Some("Weather"));
    assert_eq!(output.citations[0].start_index, Some(0));
    assert_eq!(output.citations[0].end_index, Some(4));
    assert_eq!(output.citations[1].cited_text.as_deref(), Some("sunny"));

    let rendered = render_openai_responses_input(
        &frame_of(&output),
        &MediaSet::new(),
        &GenerationOptions::default(),
        &ModelRef::new("m"),
        CacheDirective::None,
        &ResponsesRenderOptions::default(),
    )
    .unwrap();
    let input = rendered["input"].as_array().unwrap();
    assert_eq!(input[1], body["output"][0]);
}

#[test]
fn responses_without_annotations_have_no_citations() {
    let body = json!({
        "status": "completed",
        "output": [{
            "id": "msg_1",
            "type": "message",
            "content": [{"type": "output_text", "text": "plain"}],
        }],
    });
    let output = parse_openai_responses_output(&body).unwrap();
    assert_eq!(output.response.text(), "plain");
    assert!(output.citations.is_empty());
}

#[test]
fn responses_streamed_annotations_match_batch_citations() {
    let body = responses_body();
    let batch = parse_openai_responses_output(&body).unwrap();
    let wire = format!(
        "data: {}\n\ndata: {}\n\n",
        json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "message", "id": "msg_1", "content": []},
        }),
        json!({"type": "response.completed", "response": body})
    );
    let mut decoder =
        StreamDecoder::new(Protocol::OpenAiResponses, StreamLimits::default()).unwrap();
    let mut input = wire.as_bytes();
    let mut streamed = None;
    while let Some(delta) = decoder.decode(&mut input).unwrap() {
        if let StreamDelta::Done { final_output } = delta {
            streamed = Some(final_output);
        }
    }
    decoder.finish().unwrap();
    let streamed = streamed.expect("terminal output");
    assert_eq!(
        serde_json::to_value(&streamed).unwrap(),
        serde_json::to_value(&batch).unwrap()
    );
    assert_eq!(streamed.response.text(), "It is sunny.");
    assert_eq!(streamed.citations.len(), 2);
}

fn anthropic_body() -> Value {
    json!({
        "stop_reason": "end_turn",
        "content": [{
            "type": "text",
            "text": "It is sunny.",
            "citations": [{
                "type": "web_search_result_location",
                "url": "https://example.test/weather",
                "title": "Weather",
                "cited_text": "sunny",
                "start_index": 6,
                "end_index": 11,
                "encrypted_index": "idx",
            }],
        }],
    })
}

#[test]
fn anthropic_citations_project_without_changing_text_or_replay() {
    let body = anthropic_body();
    let output = parse_anthropic_response(&body).unwrap();
    assert_eq!(output.response.text(), "It is sunny.");
    assert_eq!(output.citations.len(), 1);
    assert_eq!(
        output.citations[0].kind.as_deref(),
        Some("web_search_result_location")
    );
    assert_eq!(
        output.citations[0].url.as_deref(),
        Some("https://example.test/weather")
    );
    assert_eq!(output.citations[0].title.as_deref(), Some("Weather"));
    assert_eq!(output.citations[0].cited_text.as_deref(), Some("sunny"));
    assert_eq!(output.citations[0].start_index, Some(6));
    assert_eq!(output.citations[0].end_index, Some(11));

    let rendered = render_anthropic_messages(
        &frame_of(&output),
        &MediaSet::new(),
        &GenerationOptions::default().with_max_tokens(1024),
        &ModelRef::new("m"),
        CacheDirective::None,
        &AnthropicRenderOptions::default(),
    )
    .unwrap();
    let messages = rendered["messages"].as_array().unwrap();
    let assistant = messages
        .iter()
        .find(|message| message["role"] == "assistant")
        .expect("assistant message");
    assert_eq!(assistant["content"], body["content"]);
}

#[test]
fn anthropic_without_citations_has_no_citations() {
    let body = json!({
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "plain"}],
    });
    let output = parse_anthropic_response(&body).unwrap();
    assert_eq!(output.response.text(), "plain");
    assert!(output.citations.is_empty());
}
