//! Server-side tool declaration, observation and pause-turn protocol tests.
use causa_kernel::{
    ContentPart, ModelInvokeError, ModelInvokeErrorKind, ModelOutput, ModelStopReason,
    ServerToolStatus, StreamDelta,
};
use causa_protocol::Protocol;
use causa_protocol::translation::anthropic::parse_anthropic_response;
use causa_protocol::translation::openai_chat::parse_openai_chat_response;
use causa_protocol::translation::openai_responses::parse_openai_responses_output;
use causa_protocol::translation::streaming::{StreamDecoder, StreamLimits};
use serde_json::{Value, json};

fn wire(events: &[Value], done: bool) -> Vec<u8> {
    let mut text = events
        .iter()
        .map(|value| format!("data: {value}\n\n"))
        .collect::<String>();
    if done {
        text.push_str("data: [DONE]\n\n");
    }
    text.into_bytes()
}

fn collect_result(
    protocol: Protocol,
    bytes: &[u8],
    limits: StreamLimits,
) -> Result<Vec<StreamDelta>, ModelInvokeError> {
    let mut decoder = StreamDecoder::new(protocol, limits)?;
    let mut deltas = Vec::new();
    for chunk in bytes.chunks(7) {
        let mut input = chunk;
        while let Some(delta) = decoder.decode(&mut input)? {
            deltas.push(delta);
        }
    }
    decoder.finish()?;
    assert!(decoder.is_terminal());
    Ok(deltas)
}

fn collect(protocol: Protocol, bytes: &[u8]) -> Vec<StreamDelta> {
    collect_result(protocol, bytes, StreamLimits::default()).unwrap()
}

fn output(deltas: &[StreamDelta]) -> &ModelOutput {
    let terminals: Vec<_> = deltas
        .iter()
        .filter_map(|delta| match delta {
            StreamDelta::Done { final_output, .. } => Some(final_output),
            _ => None,
        })
        .collect();
    assert_eq!(terminals.len(), 1);
    terminals[0]
}

fn paired(protocol: Protocol, bytes: &[u8], expected: &ModelOutput) -> Vec<StreamDelta> {
    let expected = serde_json::to_value(expected).unwrap();
    let mut deltas = Vec::new();
    for size in [1, 2, 3, 7, 31, bytes.len()] {
        let mut decoder = StreamDecoder::new(protocol, StreamLimits::default()).unwrap();
        let mut collected = Vec::new();
        for chunk in bytes.chunks(size.max(1)) {
            let mut input = chunk;
            while let Some(delta) = decoder.decode(&mut input).unwrap() {
                collected.push(delta);
            }
        }
        decoder.finish().unwrap();
        assert_eq!(
            serde_json::to_value(output(&collected)).unwrap(),
            expected,
            "chunk size {size}"
        );
        deltas = collected;
    }
    deltas
}

type ServerToolObservation = (
    usize,
    Option<String>,
    String,
    ServerToolStatus,
    Option<String>,
);

fn server_tool_deltas(deltas: &[StreamDelta]) -> Vec<ServerToolObservation> {
    deltas
        .iter()
        .filter_map(|delta| match delta {
            StreamDelta::ServerToolDelta {
                call_index,
                provider_call_id,
                tool_name,
                status,
                detail,
            } => Some((
                *call_index,
                provider_call_id.clone(),
                tool_name.clone(),
                *status,
                detail.clone(),
            )),
            _ => None,
        })
        .collect()
}

fn sealed_items(output: &ModelOutput) -> Vec<Value> {
    output
        .response
        .items
        .iter()
        .flat_map(|item| match &item.content {
            causa_kernel::ModelItemContent::Parts(parts) => parts
                .iter()
                .filter_map(|part| match part {
                    ContentPart::Sealed(sealed) => Some(sealed.item.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect()
}

fn responses_fixture() -> (Vec<Value>, Value) {
    let search = json!({
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "causa"},
    });
    let message = json!({
        "type": "message",
        "id": "m0",
        "status": "completed",
        "content": [{"type": "output_text", "text": "answer"}],
    });
    let response = json!({
        "id": "r1",
        "status": "completed",
        "output": [search.clone(), message.clone()],
    });
    let events = vec![
        json!({"type": "response.created", "response": {"id": "r1", "status": "in_progress"}}),
        json!({"type": "response.output_item.added", "output_index": 0, "item": {
            "type": "web_search_call", "id": "ws_1", "status": "in_progress",
        }}),
        json!({"type": "response.web_search_call.in_progress", "output_index": 0, "item_id": "ws_1"}),
        json!({"type": "response.web_search_call.searching", "output_index": 0, "item_id": "ws_1"}),
        json!({"type": "response.web_search_call.completed", "output_index": 0, "item_id": "ws_1"}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": search.clone()}),
        json!({"type": "response.output_item.added", "output_index": 1, "item": {
            "type": "message", "id": "m0", "content": [],
        }}),
        json!({"type": "response.content_part.added", "output_index": 1, "item_id": "m0",
            "content_index": 0, "part": {"type": "output_text", "text": ""}}),
        json!({"type": "response.output_text.delta", "output_index": 1, "item_id": "m0",
            "content_index": 0, "delta": "answer"}),
        json!({"type": "response.completed", "response": response}),
    ];
    (events, response)
}

#[test]
fn responses_server_tool_progress_emits_observations_and_matches_batch() {
    let (events, response) = responses_fixture();
    let expected = parse_openai_responses_output(&response).unwrap();
    let deltas = paired(Protocol::OpenAiResponses, &wire(&events, false), &expected);
    let observed = server_tool_deltas(&deltas);
    assert_eq!(
        observed,
        vec![
            (
                0,
                Some("ws_1".into()),
                "web_search_call".into(),
                ServerToolStatus::Started,
                None
            ),
            (
                0,
                Some("ws_1".into()),
                "web_search_call".into(),
                ServerToolStatus::InProgress,
                None
            ),
            (
                0,
                Some("ws_1".into()),
                "web_search_call".into(),
                ServerToolStatus::Searching,
                None
            ),
            (
                0,
                Some("ws_1".into()),
                "web_search_call".into(),
                ServerToolStatus::Completed,
                None
            ),
        ]
    );
    assert!(
        !deltas
            .iter()
            .any(|delta| matches!(delta, StreamDelta::ToolCallDelta { .. }))
    );
    assert_eq!(
        sealed_items(output(&deltas)),
        vec![response["output"][0].clone()]
    );
}

#[test]
fn responses_server_item_without_progress_events_starts_then_completes() {
    let search = json!({
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
    });
    let response = json!({"id": "r1", "status": "completed", "output": [search.clone()]});
    let events = vec![
        json!({"type": "response.created", "response": {"id": "r1", "status": "in_progress"}}),
        json!({"type": "response.output_item.added", "output_index": 0, "item": {
            "type": "web_search_call", "id": "ws_1", "status": "in_progress",
        }}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": search}),
        json!({"type": "response.completed", "response": response}),
    ];
    let expected = parse_openai_responses_output(&response).unwrap();
    let deltas = paired(Protocol::OpenAiResponses, &wire(&events, false), &expected);
    let statuses: Vec<_> = server_tool_deltas(&deltas)
        .into_iter()
        .map(|(_, _, _, status, _)| status)
        .collect();
    assert_eq!(
        statuses,
        [ServerToolStatus::Started, ServerToolStatus::Completed]
    );
}

#[test]
fn responses_bad_server_tool_progress_and_limits_are_undecodable() {
    let fail = |events: &[Value], limits: StreamLimits| {
        collect_result(Protocol::OpenAiResponses, &wire(events, false), limits)
            .unwrap_err()
            .kind
    };
    let created =
        json!({"type": "response.created", "response": {"id": "r", "status": "in_progress"}});

    // Progress before the item is declared.
    assert_eq!(
        fail(
            &[
                created.clone(),
                json!({"type": "response.web_search_call.in_progress", "output_index": 0, "item_id": "ws_1"}),
            ],
            StreamLimits::default()
        ),
        ModelInvokeErrorKind::Undecodable
    );

    // Progress for a message item is not a server tool call.
    assert_eq!(
        fail(
            &[
                created.clone(),
                json!({"type": "response.output_item.added", "output_index": 0, "item": {
                    "type": "message", "id": "m0", "content": [],
                }}),
                json!({"type": "response.web_search_call.completed", "output_index": 0, "item_id": "m0"}),
            ],
            StreamLimits::default()
        ),
        ModelInvokeErrorKind::Undecodable
    );

    // Out-of-order server item index.
    assert_eq!(
        fail(
            &[
                created.clone(),
                json!({"type": "response.output_item.added", "output_index": 1, "item": {
                    "type": "web_search_call", "id": "ws_1",
                }}),
            ],
            StreamLimits::default()
        ),
        ModelInvokeErrorKind::Undecodable
    );

    // Duplicate progress after completion.
    assert_eq!(
        fail(
            &[
                created.clone(),
                json!({"type": "response.output_item.added", "output_index": 0, "item": {
                    "type": "web_search_call", "id": "ws_1",
                }}),
                json!({"type": "response.web_search_call.completed", "output_index": 0, "item_id": "ws_1"}),
                json!({"type": "response.web_search_call.completed", "output_index": 0, "item_id": "ws_1"}),
            ],
            StreamLimits::default()
        ),
        ModelInvokeErrorKind::Undecodable
    );

    // Server tool items count toward `StreamLimits::max_items`.
    assert_eq!(
        fail(
            &[
                created,
                json!({"type": "response.output_item.added", "output_index": 0, "item": {
                    "type": "web_search_call", "id": "ws_1",
                }}),
                json!({"type": "response.output_item.added", "output_index": 1, "item": {
                    "type": "message", "id": "m0", "content": [],
                }}),
            ],
            {
                let mut limits = StreamLimits::default();
                limits.max_items = 1;
                limits
            }
        ),
        ModelInvokeErrorKind::Undecodable
    );
}

#[test]
fn chat_extension_fields_stream_like_batch_and_empty_tool_calls_do_not_fail() {
    let events = vec![
        json!({"id": "c1", "choices": [{"index": 0, "delta": {
            "content": "hi",
            "search_results": [{"id": "r1"}],
            "tool_calls": [],
        }, "finish_reason": null}]}),
        json!({"id": "c1", "choices": [{"index": 0, "delta": {
            "content": "!",
            "search_results": [{"id": "r2"}],
            "extra": {"k": 1},
        }, "finish_reason": "stop"}]}),
    ];
    let expected = parse_openai_chat_response(&json!({
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "hi!",
                "search_results": [{"id": "r1"}, {"id": "r2"}],
                "extra": {"k": 1},
                "tool_calls": [],
            },
            "finish_reason": "stop",
        }],
    }))
    .unwrap();
    let deltas = paired(
        Protocol::OpenAiChatCompletions,
        &wire(&events, true),
        &expected,
    );
    let done = output(&deltas);
    assert_eq!(done.response.text(), "hi!");
    assert_eq!(
        sealed_items(done),
        vec![json!({
            "search_results": [{"id": "r1"}, {"id": "r2"}],
            "extra": {"k": 1},
        })]
    );

    let big = vec![json!({"id": "c1", "choices": [{"index": 0, "delta": {
        "search_results": [{"id": "x".repeat(64)}],
    }, "finish_reason": "stop"}]})];
    assert_eq!(
        collect_result(Protocol::OpenAiChatCompletions, &wire(&big, true), {
            let mut limits = StreamLimits::default();
            limits.max_output_bytes = 16;
            limits
        })
        .unwrap_err()
        .kind,
        ModelInvokeErrorKind::Undecodable
    );
}

fn anthropic_fixture() -> (Vec<Value>, Value) {
    let server_tool_use = json!({
        "type": "server_tool_use",
        "id": "srvtoolu_1",
        "name": "web_search",
        "input": {"query": "causa"},
    });
    let search_result = json!({
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": [{
            "type": "web_search_result",
            "url": "https://example.test",
            "title": "Example",
            "encrypted_content": "enc",
        }],
    });
    let citations = json!([{
        "type": "web_search_result_location",
        "url": "https://example.test",
        "title": "Example",
        "cited_text": "Answer",
        "encrypted_index": "idx",
    }]);
    let text = json!({
        "type": "text",
        "text": "Answer",
        "citations": citations.clone(),
    });
    let body = json!({
        "content": [server_tool_use.clone(), search_result.clone(), text.clone()],
        "stop_reason": "end_turn",
    });
    let events = vec![
        json!({"type": "message_start", "message": {"content": []}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {
            "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {},
        }}),
        json!({"type": "content_block_delta", "index": 0, "delta": {
            "type": "input_json_delta", "partial_json": "{\"query\":",
        }}),
        json!({"type": "content_block_delta", "index": 0, "delta": {
            "type": "input_json_delta", "partial_json": "\"causa\"}",
        }}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": search_result}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "content_block_start", "index": 2, "content_block": {
            "type": "text", "text": "",
        }}),
        json!({"type": "content_block_delta", "index": 2, "delta": {
            "type": "text_delta", "text": "Answer",
        }}),
        json!({"type": "content_block_delta", "index": 2, "delta": {
            "type": "citations_delta", "citation": citations[0],
        }}),
        json!({"type": "content_block_stop", "index": 2}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
        json!({"type": "message_stop"}),
    ];
    (events, body)
}

#[test]
fn anthropic_server_search_blocks_stream_like_batch_with_observations() {
    let (events, body) = anthropic_fixture();
    let expected = parse_anthropic_response(&body).unwrap();
    let deltas = paired(
        Protocol::AnthropicMessages,
        &wire(&events, false),
        &expected,
    );
    let observed = server_tool_deltas(&deltas);
    assert_eq!(observed.len(), 4);
    assert_eq!(observed[0].2, "web_search");
    assert_eq!(observed[0].3, ServerToolStatus::Started);
    assert_eq!(observed[0].4, None);
    assert_eq!(observed[1].3, ServerToolStatus::InProgress);
    assert_eq!(observed[1].4.as_deref(), Some("{\"query\":"));
    assert_eq!(observed[2].3, ServerToolStatus::InProgress);
    assert_eq!(observed[3].3, ServerToolStatus::Completed);
    assert_eq!(observed[3].2, "web_search");
    assert_eq!(observed[3].1.as_deref(), Some("srvtoolu_1"));
    assert!(
        !deltas
            .iter()
            .any(|delta| matches!(delta, StreamDelta::ToolCallDelta { .. }))
    );
    let done = output(&deltas);
    assert_eq!(done.response.text(), "Answer");
    assert_eq!(
        sealed_items(done),
        vec![body["content"][0].clone(), body["content"][1].clone()]
    );
    assert_eq!(done.citations.len(), 1);
    assert_eq!(
        done.citations[0].url.as_deref(),
        Some("https://example.test")
    );
}

#[test]
fn anthropic_server_tool_error_result_streams_like_batch() {
    let server_tool_use = json!({
        "type": "server_tool_use",
        "id": "srvtoolu_1",
        "name": "web_search",
        "input": {"query": "causa"},
    });
    let error_result = json!({
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": {"type": "web_search_tool_result_error", "error_code": "unavailable"},
    });
    let body = json!({
        "content": [server_tool_use.clone(), error_result.clone()],
        "stop_reason": "end_turn",
    });
    let events = vec![
        json!({"type": "message_start", "message": {"content": []}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {
            "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {},
        }}),
        json!({"type": "content_block_delta", "index": 0, "delta": {
            "type": "input_json_delta", "partial_json": "{\"query\":\"causa\"}",
        }}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": error_result.clone()}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
        json!({"type": "message_stop"}),
    ];
    let expected = parse_anthropic_response(&body).unwrap();
    let deltas = paired(
        Protocol::AnthropicMessages,
        &wire(&events, false),
        &expected,
    );
    let done = output(&deltas);
    assert_eq!(done.response.text(), "");
    assert_eq!(sealed_items(done), vec![server_tool_use, error_result]);
    assert_eq!(
        server_tool_deltas(&deltas).last().unwrap().3,
        ServerToolStatus::Completed
    );
}

#[test]
fn anthropic_server_tool_blocks_obey_limits_and_required_fields() {
    let fail = |events: &[Value], limits: StreamLimits| {
        collect_result(Protocol::AnthropicMessages, &wire(events, false), limits)
            .unwrap_err()
            .kind
    };
    let start = json!({"type": "content_block_start", "index": 0, "content_block": {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": [{"type": "web_search_result", "url": "https://example.test", "title": "x".repeat(64)}],
    }});
    assert_eq!(
        fail(
            &[
                json!({"type": "message_start", "message": {"content": []}}),
                start,
                json!({"type": "content_block_stop", "index": 0}),
                json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
                json!({"type": "message_stop"}),
            ],
            {
                let mut limits = StreamLimits::default();
                limits.max_output_bytes = 64;
                limits
            }
        ),
        ModelInvokeErrorKind::Undecodable
    );
    assert_eq!(
        fail(
            &[
                json!({"type": "message_start", "message": {"content": []}}),
                json!({"type": "content_block_start", "index": 0, "content_block": {
                    "type": "server_tool_use", "id": "s1", "name": "web_search",
                }}),
            ],
            StreamLimits::default()
        ),
        ModelInvokeErrorKind::Undecodable
    );
}

#[test]
fn anthropic_pause_turn_streams_like_batch_and_keeps_server_blocks() {
    let (mut events, mut body) = anthropic_fixture();
    let stop_index = events.len() - 2;
    body["stop_reason"] = json!("pause_turn");
    events[stop_index]["delta"]["stop_reason"] = json!("pause_turn");
    let expected = parse_anthropic_response(&body).unwrap();
    assert_eq!(expected.stop_reason, ModelStopReason::PauseTurn);
    let deltas = paired(
        Protocol::AnthropicMessages,
        &wire(&events, false),
        &expected,
    );
    let done = output(&deltas);
    assert_eq!(done.stop_reason, ModelStopReason::PauseTurn);
    assert_eq!(done.raw_stop_reason.as_deref(), Some("pause_turn"));
    assert_eq!(done.response.tool_calls().count(), 0);
    assert_eq!(
        sealed_items(done),
        vec![body["content"][0].clone(), body["content"][1].clone()]
    );
    // Unknown stop values still map to Unrecognized.
    body["stop_reason"] = json!("pause_turn_unknown");
    events[stop_index]["delta"]["stop_reason"] = json!("pause_turn_unknown");
    let unknown = parse_anthropic_response(&body).unwrap();
    assert_eq!(unknown.stop_reason, ModelStopReason::Unrecognized);
    let streamed = collect(Protocol::AnthropicMessages, &wire(&events, false));
    assert_eq!(output(&streamed).stop_reason, ModelStopReason::Unrecognized);
}
