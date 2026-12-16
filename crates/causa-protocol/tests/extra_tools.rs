//! Server-side tool declarations render beside client tool definitions.
use causa_kernel::{
    BlockContent, BlockId, BlockMeta, CacheDirective, ContextBlock, ContextFrame,
    GenerationOptions, ModelInvokeError, ModelInvokeErrorKind, ModelRef, Role, ToolChange,
    ToolDefinition,
};
use causa_protocol::translation::anthropic::render_anthropic_messages;
use causa_protocol::translation::media::MediaSet;
use causa_protocol::translation::openai_chat::render_openai_chat_messages;
use causa_protocol::translation::openai_responses::render_openai_responses_input;
use causa_protocol::translation::render_options::{
    AnthropicRenderOptions, ChatRenderOptions, ResponsesRenderOptions,
};
use serde_json::{Value, json};

fn user_block() -> ContextBlock {
    ContextBlock::text(BlockId::new(uuid::Uuid::from_u128(2)), Role::User, "hi")
}

fn declaration(tools: Vec<ToolDefinition>) -> ContextBlock {
    ContextBlock::new(
        BlockId::new(uuid::Uuid::from_u128(1)),
        BlockContent::ToolChange(ToolChange::new(tools, vec![])),
        BlockMeta::default(),
    )
}

fn local_tool() -> ToolDefinition {
    ToolDefinition::new("local", "local tool", json!({"type": "object"}))
}

fn frame() -> ContextFrame {
    ContextFrame {
        blocks: vec![user_block()],
    }
}

fn client_tool_frame() -> ContextFrame {
    ContextFrame {
        blocks: vec![declaration(vec![local_tool()]), user_block()],
    }
}

fn adding_tool_frame() -> ContextFrame {
    ContextFrame {
        blocks: vec![
            declaration(vec![local_tool()]),
            ContextBlock::new(
                BlockId::new(uuid::Uuid::from_u128(3)),
                BlockContent::ToolChange(ToolChange::new(
                    vec![ToolDefinition::new(
                        "second",
                        "second tool",
                        json!({"type": "object"}),
                    )],
                    vec![],
                )),
                BlockMeta::default(),
            ),
            user_block(),
        ],
    }
}

fn render(
    protocol: usize,
    frame: &ContextFrame,
    generation: &GenerationOptions,
) -> Result<Value, ModelInvokeError> {
    match protocol {
        0 => render_openai_chat_messages(
            frame,
            &MediaSet::new(),
            generation,
            &ModelRef::new("m"),
            CacheDirective::None,
            &ChatRenderOptions::default(),
        ),
        1 => render_openai_responses_input(
            frame,
            &MediaSet::new(),
            generation,
            &ModelRef::new("m"),
            CacheDirective::None,
            &ResponsesRenderOptions::default(),
        ),
        _ => render_anthropic_messages(
            frame,
            &MediaSet::new(),
            generation,
            &ModelRef::new("m"),
            CacheDirective::None,
            &AnthropicRenderOptions::default(),
        ),
    }
}

fn generation(extra: Vec<Value>) -> GenerationOptions {
    GenerationOptions::default()
        .with_max_tokens(1024)
        .with_extra_tools(extra)
}

#[test]
fn extra_tools_join_client_tools_on_every_protocol() {
    let extra = json!({"type": "provider_search", "max_uses": 2});
    let generation = generation(vec![extra.clone()]);
    let frame = client_tool_frame();
    for protocol in 0..=2 {
        let body = render(protocol, &frame, &generation).unwrap();
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2, "protocol {protocol}");
        assert_eq!(tools[1], extra, "protocol {protocol}");
        match protocol {
            0 => {
                assert_eq!(tools[0]["type"], "function");
                assert_eq!(tools[0]["function"]["name"], "local");
            }
            1 => {
                assert_eq!(tools[0]["type"], "function");
                assert_eq!(tools[0]["name"], "local");
            }
            _ => {
                assert_eq!(tools[0]["name"], "local");
                assert_eq!(tools[0]["input_schema"], json!({"type": "object"}));
            }
        }
    }
}

#[test]
fn extra_tools_render_when_no_client_tool_is_offered() {
    let extra = json!({"type": "provider_search"});
    let opts = generation(vec![extra.clone()]);
    for protocol in 0..=2 {
        let body = render(protocol, &frame(), &opts).unwrap();
        assert_eq!(body["tools"], json!([extra]), "protocol {protocol}");
    }
    for protocol in 0..=2 {
        let body = render(protocol, &frame(), &generation(vec![])).unwrap();
        assert!(body.get("tools").is_none(), "protocol {protocol}");
    }
}

#[test]
fn malformed_extra_tools_fail_before_the_wire() {
    for extra in [json!("tool"), json!(null), json!([]), json!([1]), json!({})] {
        let generation = generation(vec![json!({"type": "provider_search"}), extra.clone()]);
        for protocol in 0..=2 {
            let error = render(protocol, &frame(), &generation).unwrap_err();
            assert_eq!(
                error.kind,
                ModelInvokeErrorKind::InvalidRequest,
                "protocol {protocol} extra {extra}"
            );
            assert!(
                error.message.contains("extra_tools[1]"),
                "protocol {protocol}: {error}"
            );
        }
    }
}

#[test]
fn anthropic_stable_prefix_marks_the_last_merged_tool_before_any_placeholder() {
    let extra = json!({"type": "provider_search"});
    let generation = generation(vec![extra]);
    let frame = client_tool_frame();

    let body = render_anthropic_messages(
        &frame,
        &MediaSet::new(),
        &generation,
        &ModelRef::new("m"),
        CacheDirective::StablePrefix,
        &AnthropicRenderOptions::default(),
    )
    .unwrap();
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2);
    assert!(tools[0].get("cache_control").is_none());
    assert_eq!(
        tools[1]["cache_control"],
        json!({"type": "ephemeral"}),
        "the cache anchor lands on the last merged tool definition"
    );

    let mut options = AnthropicRenderOptions::default();
    options.native_tool_changes = true;
    let body = render_anthropic_messages(
        &frame,
        &MediaSet::new(),
        &generation,
        &ModelRef::new("m"),
        CacheDirective::StablePrefix,
        &options,
    )
    .unwrap();
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 3);
    assert_eq!(tools[0]["name"], "local");
    assert_eq!(tools[1]["type"], "provider_search");
    assert_eq!(tools[1]["cache_control"], json!({"type": "ephemeral"}));
    assert_eq!(tools[2]["name"], "__causa_deferred_placeholder__");
    assert!(tools[2].get("cache_control").is_none());
}

#[test]
fn responses_additional_tools_never_carry_server_tools() {
    let extra = json!({"type": "provider_search"});
    let generation = generation(vec![extra.clone()]);
    let mut options = ResponsesRenderOptions::default();
    options.additional_tools = true;
    let body = render_openai_responses_input(
        &adding_tool_frame(),
        &MediaSet::new(),
        &generation,
        &ModelRef::new("m"),
        CacheDirective::None,
        &options,
    )
    .unwrap();
    assert_eq!(
        body["tools"],
        json!([
            {"type": "function", "name": "local", "description": "local tool", "parameters": {"type": "object"}},
            extra,
        ])
    );
    let input = body["input"].as_array().unwrap();
    let additional = input
        .iter()
        .find(|item| item["type"] == "additional_tools")
        .expect("additional_tools item");
    assert_eq!(
        additional["tools"],
        json!([{
            "type": "function",
            "name": "second",
            "description": "second tool",
            "parameters": {"type": "object"},
        }])
    );
}

#[test]
fn extra_body_never_replaces_the_rendered_tools_array() {
    let extra = json!({"type": "provider_search"});
    for with_client_tool in [false, true] {
        let mut generation = generation(vec![extra.clone()]);
        generation.extra_body.insert(
            "tools".into(),
            json!([{"type": "override", "name": "override"}]),
        );
        let frame = if with_client_tool {
            client_tool_frame()
        } else {
            frame()
        };
        for protocol in 0..=2 {
            let body = render(protocol, &frame, &generation).unwrap();
            let tools = body["tools"].as_array().unwrap();
            assert!(
                tools
                    .iter()
                    .all(|tool| tool.get("type") != Some(&json!("override"))),
                "protocol {protocol} with_client_tool={with_client_tool}: {tools:?}"
            );
            assert!(
                tools.iter().any(|tool| tool["type"] == "provider_search"),
                "protocol {protocol}"
            );
        }
    }
}
