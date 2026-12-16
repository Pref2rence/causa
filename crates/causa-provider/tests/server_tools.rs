//! Wiremock coverage for server-side tool declarations and streaming
//! observation through the built-in HTTP gateways.
use causa_kernel::{
    BlockContent, BlockId, CallControl, CancellationToken, ContentPart, Context, ContextBlock,
    ContextFrame, GenerationOptions, InvocationId, ModelGateway, ModelInvokeErrorKind, ModelOutput,
    ModelRef, ModelRequest, ModelStopReason, Role, RoundId, ServerToolStatus, StreamDelta, TurnId,
};
use causa_protocol::translation::anthropic::parse_anthropic_response;
use causa_protocol::translation::openai_chat::parse_openai_chat_response;
use causa_protocol::translation::openai_responses::parse_openai_responses_output;
use causa_provider::{
    AnthropicMessagesGateway, OpenAiChatCompletionsGateway, OpenAiResponsesGateway,
};
use causa_runtime::{ToolExecutor, ToolExecutorOptions, TurnResult, TurnRunOptions, TurnRunner};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

fn control() -> CallControl {
    CallControl::new(CancellationToken::new(), None)
}

fn frame() -> ContextFrame {
    ContextFrame {
        blocks: vec![ContextBlock::text(
            BlockId::new(uuid::Uuid::from_u128(1)),
            Role::User,
            "hi",
        )],
    }
}

fn request(extra_tools: Vec<Value>) -> ModelRequest {
    let mut request = ModelRequest::new(
        InvocationId {
            turn_id: TurnId::new("server-tools"),
            round_id: RoundId(0),
        },
        frame(),
        ModelRef::new("fixture-model"),
    );
    request.generation = GenerationOptions::default()
        .with_max_tokens(1024)
        .with_extra_tools(extra_tools);
    request
}

fn sse(events: &[Value], done: bool) -> String {
    let mut text = events
        .iter()
        .map(|value| format!("data: {value}\n\n"))
        .collect::<String>();
    if done {
        text.push_str("data: [DONE]\n\n");
    }
    text
}

async fn stream_deltas(gateway: &dyn ModelGateway, request: &ModelRequest) -> Vec<StreamDelta> {
    let mut stream = gateway.stream(request, &control()).await.unwrap();
    let mut deltas = Vec::new();
    while let Some(delta) = stream.next().await {
        deltas.push(delta);
    }
    deltas
}

fn done(deltas: &[StreamDelta]) -> &ModelOutput {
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

fn sealed_items(output: &ModelOutput) -> Vec<Value> {
    output
        .response
        .items
        .iter()
        .flat_map(|item| match &item.content {
            causa_kernel::ModelItemContent::Parts(parts) => parts
                .iter()
                .filter_map(|part| match part {
                    causa_kernel::ContentPart::Sealed(sealed) => Some(sealed.item.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect()
}

#[tokio::test]
async fn responses_gateway_streams_server_search_observation_and_batch_replays_it() {
    let server = MockServer::start().await;
    let search = json!({
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "causa"},
    });
    let message = json!({
        "type": "message",
        "id": "m0",
        "content": [{"type": "output_text", "text": "answer"}],
    });
    let response = json!({"id": "r1", "status": "completed", "output": [search.clone(), message]});
    let events = [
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
        json!({"type": "response.completed", "response": response.clone()}),
    ];
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse(&events, false), "text/event-stream"),
        )
        .mount(&server)
        .await;
    let gateway = OpenAiResponsesGateway::new("key").with_base_url(format!("{}/v1", server.uri()));
    let request = request(vec![json!({"type": "web_search"})]);
    let deltas = stream_deltas(&gateway, &request).await;
    let statuses: Vec<_> = deltas
        .iter()
        .filter_map(|delta| match delta {
            StreamDelta::ServerToolDelta {
                status, tool_name, ..
            } => Some((*status, tool_name.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        statuses,
        vec![
            (ServerToolStatus::Started, "web_search_call".into()),
            (ServerToolStatus::InProgress, "web_search_call".into()),
            (ServerToolStatus::Searching, "web_search_call".into()),
            (ServerToolStatus::Completed, "web_search_call".into()),
        ]
    );
    let streamed = done(&deltas);
    assert_eq!(streamed.stop_reason, ModelStopReason::EndTurn);
    assert_eq!(sealed_items(streamed), vec![search.clone()]);
    let expected = parse_openai_responses_output(&response).unwrap();
    assert_eq!(
        serde_json::to_value(streamed).unwrap(),
        serde_json::to_value(&expected).unwrap()
    );
    let received = server.received_requests().await.unwrap();
    let body: Value = serde_json::from_slice(&received[0].body).unwrap();
    assert_eq!(body["tools"], json!([{"type": "web_search"}]));

    // Batch invoke preserves the same sealed item.
    server.reset().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response))
        .mount(&server)
        .await;
    let batch = gateway.invoke(&request, &control()).await.unwrap();
    assert_eq!(sealed_items(&batch), vec![search]);
}

#[tokio::test]
async fn chat_gateway_preserves_extension_fields_stream_and_batch_alike() {
    let server = MockServer::start().await;
    let events = [
        json!({"id": "c1", "choices": [{"index": 0, "delta": {
            "content": "hi",
            "search_results": [{"id": "r1"}],
            "tool_calls": [],
        }, "finish_reason": null}]}),
        json!({"id": "c1", "choices": [{"index": 0, "delta": {
            "content": "!",
            "search_results": [{"id": "r2"}],
        }, "finish_reason": "stop"}]}),
    ];
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse(&events, true), "text/event-stream"),
        )
        .mount(&server)
        .await;
    let gateway =
        OpenAiChatCompletionsGateway::new("key").with_base_url(format!("{}/v1", server.uri()));
    let request = request(vec![json!({"type": "provider_tool"})]);
    let deltas = stream_deltas(&gateway, &request).await;
    let streamed = done(&deltas);
    assert_eq!(streamed.response.text(), "hi!");
    assert_eq!(
        sealed_items(streamed),
        vec![json!({"search_results": [{"id": "r1"}, {"id": "r2"}]})]
    );
    let received = server.received_requests().await.unwrap();
    let body: Value = serde_json::from_slice(&received[0].body).unwrap();
    assert_eq!(body["tools"], json!([{"type": "provider_tool"}]));

    let batch_body = json!({
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "hi!",
                "search_results": [{"id": "r1"}, {"id": "r2"}],
            },
            "finish_reason": "stop",
        }],
    });
    let expected = parse_openai_chat_response(&batch_body).unwrap();
    assert_eq!(
        serde_json::to_value(streamed).unwrap(),
        serde_json::to_value(&expected).unwrap()
    );

    // Batch invoke preserves the same extension residue and text.
    server.reset().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&batch_body))
        .mount(&server)
        .await;
    let batch = gateway.invoke(&request, &control()).await.unwrap();
    assert_eq!(batch.response.text(), "hi!");
    assert_eq!(
        sealed_items(&batch),
        vec![json!({"search_results": [{"id": "r1"}, {"id": "r2"}]})]
    );
}

#[tokio::test]
async fn anthropic_gateway_streams_server_blocks_citations_and_pause_turn() {
    let server = MockServer::start().await;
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
    let citation = json!({
        "type": "web_search_result_location",
        "url": "https://example.test",
        "title": "Example",
        "cited_text": "Answer",
        "encrypted_index": "idx",
    });
    let events = [
        json!({"type": "message_start", "message": {"content": []}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {
            "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {},
        }}),
        json!({"type": "content_block_delta", "index": 0, "delta": {
            "type": "input_json_delta", "partial_json": "{\"query\":\"causa\"}",
        }}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": search_result.clone()}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "content_block_start", "index": 2, "content_block": {
            "type": "text", "text": "",
        }}),
        json!({"type": "content_block_delta", "index": 2, "delta": {
            "type": "text_delta", "text": "Answer",
        }}),
        json!({"type": "content_block_delta", "index": 2, "delta": {
            "type": "citations_delta", "citation": citation.clone(),
        }}),
        json!({"type": "content_block_stop", "index": 2}),
        json!({"type": "message_delta", "delta": {"stop_reason": "pause_turn"}}),
        json!({"type": "message_stop"}),
    ];
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse(&events, false), "text/event-stream"),
        )
        .mount(&server)
        .await;
    let gateway =
        AnthropicMessagesGateway::new("key").with_base_url(format!("{}/v1", server.uri()));
    let request = request(vec![json!({
        "type": "web_search_20250305",
        "name": "web_search",
        "max_uses": 1,
    })]);
    let deltas = stream_deltas(&gateway, &request).await;
    assert!(deltas.iter().any(|delta| matches!(
        delta,
        StreamDelta::ServerToolDelta {
            status: ServerToolStatus::Started,
            tool_name,
            ..
        } if tool_name == "web_search"
    )));
    assert!(deltas.iter().any(|delta| matches!(
        delta,
        StreamDelta::ServerToolDelta {
            status: ServerToolStatus::Completed,
            ..
        }
    )));
    let streamed = done(&deltas);
    assert_eq!(streamed.stop_reason, ModelStopReason::PauseTurn);
    assert_eq!(streamed.raw_stop_reason.as_deref(), Some("pause_turn"));
    assert_eq!(streamed.response.text(), "Answer");
    assert_eq!(streamed.response.tool_calls().count(), 0);
    assert_eq!(
        sealed_items(streamed),
        vec![server_tool_use.clone(), search_result.clone()]
    );
    assert_eq!(streamed.citations.len(), 1);
    assert_eq!(
        streamed.citations[0].url.as_deref(),
        Some("https://example.test")
    );
    let batch_body = json!({
        "content": [
            server_tool_use.clone(),
            search_result.clone(),
            {"type": "text", "text": "Answer", "citations": [citation.clone()]},
        ],
        "stop_reason": "pause_turn",
    });
    let expected = parse_anthropic_response(&batch_body).unwrap();
    assert_eq!(
        serde_json::to_value(streamed).unwrap(),
        serde_json::to_value(&expected).unwrap()
    );
    let received = server.received_requests().await.unwrap();
    let body: Value = serde_json::from_slice(&received[0].body).unwrap();
    assert_eq!(
        body["tools"],
        json!([{
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": 1,
        }])
    );

    // Batch invoke carries the same sealed blocks, citations and stop reason.
    server.reset().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&batch_body))
        .mount(&server)
        .await;
    let batch = gateway.invoke(&request, &control()).await.unwrap();
    assert_eq!(batch.response.text(), "Answer");
    assert_eq!(batch.stop_reason, ModelStopReason::PauseTurn);
    assert_eq!(sealed_items(&batch), vec![server_tool_use, search_result]);
    assert_eq!(batch.citations.len(), 1);
}

struct QueuedResponder(Arc<Mutex<VecDeque<ResponseTemplate>>>);
impl Respond for QueuedResponder {
    fn respond(&self, _request: &Request) -> ResponseTemplate {
        self.0
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| ResponseTemplate::new(500).set_body_string("script exhausted"))
    }
}

#[tokio::test]
async fn anthropic_gateway_pause_turn_round_trips_through_runner_and_replays_sealed_blocks() {
    let server = MockServer::start().await;
    let paused = json!({
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_1",
                "name": "web_search",
                "input": {"query": "causa"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_1",
                "content": [{
                    "type": "web_search_result",
                    "url": "https://example.test",
                    "title": "Example",
                    "encrypted_content": "enc",
                }],
            },
            {
                "type": "text",
                "text": "paused answer",
                "citations": [{
                    "type": "web_search_result_location",
                    "url": "https://example.test",
                    "title": "Example",
                    "cited_text": "paused",
                    "encrypted_index": "idx",
                }],
            },
        ],
        "stop_reason": "pause_turn",
    });
    let finished = json!({
        "content": [{"type": "text", "text": "final answer"}],
        "stop_reason": "end_turn",
    });
    let script = Arc::new(Mutex::new(VecDeque::from([
        ResponseTemplate::new(200).set_body_json(&paused),
        ResponseTemplate::new(200).set_body_json(&finished),
    ])));
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(QueuedResponder(script))
        .mount(&server)
        .await;
    let gateway: Arc<dyn ModelGateway> = Arc::new(
        AnthropicMessagesGateway::new("key").with_base_url(format!("{}/v1", server.uri())),
    );
    let runner = TurnRunner::new(
        gateway,
        Arc::new(ToolExecutor::new(vec![], ToolExecutorOptions::default()).unwrap()),
    );
    let context = Context::from_blocks(vec![ContextBlock::text(
        BlockId::new(uuid::Uuid::from_u128(1)),
        Role::User,
        "search",
    )])
    .unwrap();
    let options = TurnRunOptions::new(ModelRef::new("fixture-model")).with_generation(
        GenerationOptions::default()
            .with_max_tokens(1024)
            .with_extra_tools(vec![json!({
                "type": "web_search_20250305",
                "name": "web_search",
            })]),
    );
    let outcome = runner
        .run(TurnId::new("server-tools"), context, options, control())
        .await;
    match outcome.result {
        TurnResult::Completed { final_output } => {
            assert_eq!(final_output.response.text(), "final answer");
        }
        other => panic!("expected completion, got {other:?}"),
    }
    assert!(outcome.uncommitted_tool_batch.is_none());
    let mut text = String::new();
    let mut sealed_types = Vec::new();
    for block in outcome.context.blocks() {
        if let BlockContent::Message {
            role: causa_kernel::Role::Assistant,
            parts,
        } = block.content()
        {
            for part in parts {
                match part {
                    ContentPart::Text(payload) => text.push_str(&payload.0),
                    ContentPart::Sealed(sealed) => {
                        if let Some(kind) = sealed.item.get("type").and_then(Value::as_str) {
                            sealed_types.push(kind.to_string());
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    assert_eq!(text, "paused answerfinal answer");
    assert_eq!(sealed_types, ["server_tool_use", "web_search_tool_result"]);
    let received = server.received_requests().await.unwrap();
    assert_eq!(received.len(), 2);
    let replay: Value = serde_json::from_slice(&received[1].body).unwrap();
    let messages = serde_json::to_string(&replay["messages"]).unwrap();
    assert!(messages.contains("\"server_tool_use\""));
    assert!(messages.contains("\"web_search_tool_result\""));
    assert!(messages.contains("\"paused answer\""));
}

#[tokio::test]
async fn malformed_extra_tools_never_reach_http_for_any_gateway() {
    let server = MockServer::start().await;
    let gateways: Vec<Box<dyn ModelGateway>> = vec![
        Box::new(
            AnthropicMessagesGateway::new("test").with_base_url(format!("{}/v1", server.uri())),
        ),
        Box::new(
            OpenAiChatCompletionsGateway::new("test").with_base_url(format!("{}/v1", server.uri())),
        ),
        Box::new(OpenAiResponsesGateway::new("test").with_base_url(format!("{}/v1", server.uri()))),
    ];
    for extra in [json!("bad"), json!([]), json!({})] {
        let request = request(vec![extra]);
        for gateway in &gateways {
            let error = gateway.invoke(&request, &control()).await.unwrap_err();
            assert_eq!(error.kind, ModelInvokeErrorKind::InvalidRequest);
            let error = match gateway.stream(&request, &control()).await {
                Ok(_) => panic!("invalid request unexpectedly produced a stream"),
                Err(error) => error,
            };
            assert_eq!(error.kind, ModelInvokeErrorKind::InvalidRequest);
        }
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}
