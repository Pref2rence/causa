//! Every stop reason the kernel names is classified in one place: the runner
//! commits EndTurn, ToolUse and PauseTurn, and returns the complete
//! uncommitted output for the other four.
mod common;
use causa_kernel::*;
use causa_runtime::*;
use common::*;

/// One exhaustive match per stop reason. Adding a variant to the kernel enum
/// breaks this test until the new behaviour is stated here, which is the point.
fn outcome_of(reason: ModelStopReason) -> &'static str {
    match reason {
        ModelStopReason::EndTurn => "commit",
        ModelStopReason::ToolUse => "tool round",
        ModelStopReason::PauseTurn => "pause",
        ModelStopReason::MaxTokens => "ModelMaxTokens",
        ModelStopReason::Refusal => "ModelRefusal",
        ModelStopReason::ContextWindowExceeded => "ModelContextWindowExceeded",
        ModelStopReason::Unrecognized => "ModelStopUnrecognized",
    }
}

fn paused_output() -> ModelOutput {
    ModelOutput::new(
        ModelResponse {
            items: vec![ModelItem::new(ModelItemContent::Parts(vec![
                ContentPart::Text(TextPayload::new("paused body")),
                ContentPart::Sealed(SealedPart::new(
                    "anthropic_messages",
                    serde_json::json!({"type":"server_tool_use","id":"srv_1","name":"search","input":{"q":"x"}}),
                )),
            ]))],
        },
        ModelStopReason::PauseTurn,
    )
}

fn cause(out: &TurnOutcome) -> &TurnInterruption {
    match &out.result {
        TurnResult::Interrupted { cause } => cause,
        _ => panic!("expected interruption"),
    }
}

#[tokio::test]
async fn every_stop_reason_is_committed_or_reported_whole() {
    for reason in [
        ModelStopReason::EndTurn,
        ModelStopReason::ToolUse,
        ModelStopReason::PauseTurn,
        ModelStopReason::MaxTokens,
        ModelStopReason::Refusal,
        ModelStopReason::ContextWindowExceeded,
        ModelStopReason::Unrecognized,
    ] {
        let mut output = endturn_output("body the model produced");
        output.stop_reason = reason;
        output.raw_stop_reason = Some("wire-value".into());
        output.usage = Some(ModelUsage::new(7, 3));
        let outputs = if reason == ModelStopReason::PauseTurn {
            vec![Ok(output), Ok(endturn_output("after pause"))]
        } else {
            vec![Ok(output)]
        };
        let gateway = RecordingGateway::scripted(outputs);
        let out = runner_with(gateway, vec![])
            .run(TurnId::new("terminal"), Context::new(), options(), ctrl())
            .await;
        match outcome_of(reason) {
            "commit" => {
                assert!(matches!(out.result, TurnResult::Completed { .. }));
            }
            "pause" => {
                assert!(matches!(out.result, TurnResult::Completed { .. }));
                assert_eq!(out.context.blocks().len(), 2);
            }
            "tool round" => {
                // ToolUse with no declaration is a conversion failure carrying
                // the output, not a commit.
                let interruption = cause(&out);
                assert!(
                    matches!(interruption, TurnInterruption::ModelConversionFailed { .. }),
                    "{reason:?} produced {interruption:?}"
                );
                assert_eq!(out.context.blocks().len(), 0);
            }
            variant => {
                let interruption = cause(&out);
                match (variant, interruption) {
                    ("ModelMaxTokens", TurnInterruption::ModelMaxTokens { output, .. })
                    | ("ModelRefusal", TurnInterruption::ModelRefusal { output, .. })
                    | (
                        "ModelContextWindowExceeded",
                        TurnInterruption::ModelContextWindowExceeded { output, .. },
                    )
                    | (
                        "ModelStopUnrecognized",
                        TurnInterruption::ModelStopUnrecognized { output, .. },
                    ) => {
                        // The output, its usage and the wire value stay whole.
                        assert_eq!(output.response.text(), "body the model produced");
                        assert_eq!(
                            output.raw_stop_reason.as_deref(),
                            Some("wire-value"),
                            "{reason:?} must keep the wire stop value"
                        );
                        assert_eq!(output.usage.as_ref().map(|u| u.input_tokens), Some(7));
                    }
                    other => panic!("{reason:?} produced {other:?}"),
                }
                assert_eq!(
                    out.context.blocks().len(),
                    0,
                    "{reason:?} must not commit a block"
                );
            }
        }
    }
}

/// A paused server-side tool loop commits its output and continues on the
/// next model round until a normal end, while the sealed material replays
/// unchanged and the invocation round advances.
#[tokio::test]
async fn pause_turn_commits_sealed_output_and_continues_until_end_turn() {
    let gateway =
        RecordingGateway::scripted(vec![Ok(paused_output()), Ok(endturn_output("final"))]);
    let out = runner_with(gateway.clone(), vec![])
        .run(TurnId::new("pause"), input("hello"), options(), ctrl())
        .await;
    let TurnResult::Completed { final_output } = out.result else {
        panic!("expected completion, got {:?}", out.result)
    };
    assert_eq!(final_output.response.text(), "final");
    let requests = gateway.recorded.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].invocation_id.round_id, RoundId(0));
    assert_eq!(requests[1].invocation_id.round_id, RoundId(1));
    assert_eq!(out.context.blocks().len(), 3);
    let BlockContent::Message { parts, .. } = out.context.blocks()[1].content() else {
        panic!("paused output must commit as an assistant message")
    };
    assert!(matches!(
        parts.last(),
        Some(ContentPart::Sealed(sealed))
            if sealed.format == "anthropic_messages"
                && sealed.item["type"] == "server_tool_use"
    ));
    assert!(out.uncommitted_tool_batch.is_none());
}

/// The paused round counts against `max_model_rounds`: no extra model call
/// is made once the limit is reached, and the committed paused output stays.
#[tokio::test]
async fn pause_turn_stops_at_max_model_rounds() {
    let gateway = RecordingGateway::scripted(vec![
        Ok(paused_output()),
        Ok(endturn_output("never requested")),
    ]);
    let mut opts = options();
    opts.limits.max_model_rounds = 1;
    let out = runner_with(gateway.clone(), vec![])
        .run(TurnId::new("pause-limit"), Context::new(), opts, ctrl())
        .await;
    assert!(matches!(
        cause(&out),
        TurnInterruption::MaxModelRounds { limit: 1, .. }
    ));
    assert_eq!(gateway.recorded.lock().unwrap().len(), 1);
    assert_eq!(out.context.blocks().len(), 1);
    assert!(out.uncommitted_tool_batch.is_none());
}

/// A stop observed after the paused output is committed ends the run before
/// another model round is requested.
#[tokio::test]
async fn pause_turn_honors_cancellation_after_commit() {
    let gateway = RecordingGateway::scripted(vec![
        Ok(paused_output()),
        Ok(endturn_output("never requested")),
    ]);
    let token = CancellationToken::new();
    let cancel = token.clone();
    let mut opts = options();
    opts.observer = Some(std::sync::Arc::new(move |event| {
        if matches!(event, RunEvent::BlocksCommitted { .. }) {
            cancel.cancel();
        }
    }));
    let out = runner_with(gateway.clone(), vec![])
        .run(
            TurnId::new("pause-cancel"),
            Context::new(),
            opts,
            CallControl::new(token, None),
        )
        .await;
    assert!(matches!(
        cause(&out),
        TurnInterruption::Cancelled {
            invocation_id: Some(_),
            ..
        }
    ));
    assert_eq!(gateway.recorded.lock().unwrap().len(), 1);
    assert_eq!(out.context.blocks().len(), 1);
    assert!(out.uncommitted_tool_batch.is_none());
}

/// The provider's stop value is text of any length and content. It reaches
/// the host on the output, never through the interruption's message.
#[tokio::test]
async fn an_unrecognized_stop_value_stays_out_of_the_message() {
    let wire = format!("{}\nsecond line\u{1b}[31m", "x".repeat(4096));
    let mut output = endturn_output("body");
    output.stop_reason = ModelStopReason::Unrecognized;
    output.raw_stop_reason = Some(wire.clone());
    let gateway = RecordingGateway::scripted(vec![Ok(output)]);
    let out = runner_with(gateway, vec![])
        .run(TurnId::new("terminal"), Context::new(), options(), ctrl())
        .await;
    let interruption = cause(&out);
    let message = interruption.to_string();
    assert_eq!(
        message,
        "the provider stopped for a reason this version does not recognize"
    );
    assert!(!message.chars().any(char::is_control));
    let TurnInterruption::ModelStopUnrecognized { output, .. } = interruption else {
        panic!("produced {interruption:?}");
    };
    assert_eq!(output.raw_stop_reason.as_deref(), Some(wire.as_str()));
}

/// A normal-end stop value with tool calls present is not reclassified: the
/// runner reports the conversion failure and hands the output back whole.
#[tokio::test]
async fn end_turn_with_tool_calls_is_a_conversion_failure_carrying_the_output() {
    let mut output = tooluse_output("text", "echo", serde_json::json!({}));
    output.stop_reason = ModelStopReason::EndTurn;
    output.raw_stop_reason = Some("end_turn".into());
    let gateway = RecordingGateway::scripted(vec![Ok(output)]);
    let out = runner_with(gateway, vec![])
        .run(TurnId::new("mismatch"), Context::new(), options(), ctrl())
        .await;
    let TurnInterruption::ModelConversionFailed { error, output, .. } = cause(&out) else {
        panic!("typed conversion failure expected, got {:?}", out.result)
    };
    assert!(matches!(
        error,
        ModelBlockError::EndTurnWithToolCalls { count: 1, .. }
    ));
    assert_eq!(output.response.tool_calls().count(), 1);
    assert_eq!(output.raw_stop_reason.as_deref(), Some("end_turn"));
    assert_eq!(out.context.blocks().len(), 0);
}
