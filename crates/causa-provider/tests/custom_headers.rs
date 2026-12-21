//! `with_header` attaches custom HTTP headers to `invoke` and `stream`
//! requests across all three protocols without overriding auth or version
//! headers and without exposing header values in `Debug`.
use causa_kernel::{
    BlockId, CallControl, CancellationToken, Context, ContextBlock, GenerationOptions,
    InvocationId, ModelGateway, ModelInvokeErrorKind, ModelRef, ModelRequest, Role, RoundId,
    TurnId,
};
use causa_provider::{
    AnthropicMessagesGateway, OpenAiChatCompletionsGateway, OpenAiResponsesGateway,
};
use wiremock::MockServer;

fn request() -> ModelRequest {
    let block = ContextBlock::text(BlockId::new(uuid::Uuid::from_u128(1)), Role::User, "hi");
    let mut request = ModelRequest::new(
        InvocationId {
            turn_id: TurnId::new("custom-headers"),
            round_id: RoundId(0),
        },
        Context::from_blocks(vec![block]).unwrap().frame(),
        ModelRef::new("test"),
    );
    request.generation = GenerationOptions::default().with_max_tokens(1024);
    request
}

#[tokio::test]
async fn custom_headers_apply_to_invoke_and_stream_without_overriding_auth() {
    type Build = fn(String) -> Box<dyn ModelGateway>;
    let cases: [(&str, Build, &str, &str); 3] = [
        (
            "anthropic",
            |uri| {
                Box::new(
                    AnthropicMessagesGateway::new("real-key")
                        .with_base_url(uri)
                        .with_header("x-session-id", "stale")
                        .with_header("x-session-id", "sess-123")
                        .with_header("x-api-key", "forged-key")
                        .with_header("anthropic-version", "1999-01-01"),
                )
            },
            "x-api-key",
            "real-key",
        ),
        (
            "openai-chat",
            |uri| {
                Box::new(
                    OpenAiChatCompletionsGateway::new("real-key")
                        .with_base_url(uri)
                        .with_header("x-session-id", "stale")
                        .with_header("x-session-id", "sess-123")
                        .with_header("authorization", "Bearer forged-key"),
                )
            },
            "authorization",
            "Bearer real-key",
        ),
        (
            "openai-responses",
            |uri| {
                Box::new(
                    OpenAiResponsesGateway::new("real-key")
                        .with_base_url(uri)
                        .with_header("x-session-id", "stale")
                        .with_header("x-session-id", "sess-123")
                        .with_header("authorization", "Bearer forged-key"),
                )
            },
            "authorization",
            "Bearer real-key",
        ),
    ];

    for (name, build, auth_header, expected_auth) in cases {
        let server = MockServer::start().await;
        let gateway = build(server.uri());
        let control = CallControl::new(CancellationToken::new(), None);

        let _ = gateway.invoke(&request(), &control).await;
        let _ = gateway.stream(&request(), &control).await;

        let received = server.received_requests().await.expect("recording enabled");
        assert_eq!(received.len(), 2, "{name}: invoke and stream");
        for (idx, req) in received.iter().enumerate() {
            assert_eq!(
                req.headers
                    .get("x-session-id")
                    .and_then(|v| v.to_str().ok()),
                Some("sess-123"),
                "{name} #{idx}: x-session-id"
            );
            assert_eq!(
                req.headers.get(auth_header).and_then(|v| v.to_str().ok()),
                Some(expected_auth),
                "{name} #{idx}: {auth_header} must not be overridden"
            );
            if name == "anthropic" {
                assert_eq!(
                    req.headers
                        .get("anthropic-version")
                        .and_then(|v| v.to_str().ok()),
                    Some("2023-06-01"),
                    "{name} #{idx}: anthropic-version must not be overridden"
                );
            }
        }
    }
}

#[test]
fn debug_hides_custom_header_values() {
    let gateway =
        OpenAiChatCompletionsGateway::new("k").with_header("x-custom-secret", "super-secret-value");
    let rendered = format!("{gateway:?}");
    assert!(rendered.contains("extra_headers: 1"), "{rendered}");
    assert!(!rendered.contains("super-secret-value"), "{rendered}");
}

#[tokio::test]
async fn invalid_header_value_fails_before_http() {
    let server = MockServer::start().await;
    let gateway = OpenAiChatCompletionsGateway::new("k")
        .with_base_url(server.uri())
        .with_header("x-session-id", "bad\nvalue");
    let control = CallControl::new(CancellationToken::new(), None);

    let err = gateway.invoke(&request(), &control).await.unwrap_err();
    assert_eq!(err.kind, ModelInvokeErrorKind::Permanent);
    let received = server.received_requests().await.expect("recording enabled");
    assert!(received.is_empty(), "invalid header must not hit the wire");
}
