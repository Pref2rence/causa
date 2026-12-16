//! Logical model invocation contracts.
//!
//! `ModelGateway` port — the model-invocation seam drivers call into.
//! Transport-free; concrete gateways live outside the kernel. The port is
//! self-contained: its request parameters, result envelope, and transport
//! error all live here. Fact vocabulary (`ModelResponse`, `ModelStopReason`,
//! ids) comes from `crate::context`.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::time::Duration;

use crate::context::ids::InvocationId;
use crate::context::material::ContextFrame;
use crate::context::model::{ModelResponse, ModelStopReason};
use crate::ports::control::CallControl;

/// Opaque model identifier handed to the gateway. The kernel never parses
/// it; resolution is the gateway's job.
///
/// Serializable for logs and tests; the serialized form is not part of the
/// stable set and may change in any release.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRef(pub String);
impl ModelRef {
    /// Wraps a raw model-id string.
    pub fn new(s: impl Into<String>) -> Self {
        Self(s.into())
    }
}

/// Generation knobs a caller may pin for the invocation. `None` leaves the
/// provider default in force.
/// Protocol adapters reject options they cannot faithfully render. Hosts own
/// model-specific capability validation, defaults, and aggregate budgets;
/// `reasoning_effort` and `extra_body` are sent as given for that reason.
///
/// Serializable for logs and tests; the serialized form is not part of the
/// stable set and may change in any release.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GenerationOptions {
    /// Sampling temperature; `None` leaves the provider default in force.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Upper bound on generated tokens, including reasoning tokens where the
    /// provider counts them. `None` leaves the limit unconstrained by the caller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Reasoning effort, written to the protocol's effort key exactly as
    /// given: Chat `reasoning_effort`, Responses `reasoning.effort`, Anthropic
    /// `output_config.effort`. `None` omits the key. The value is not checked
    /// or mapped; which values a model accepts is the host's knowledge, and a
    /// value the provider refuses comes back as the provider's error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Further request fields, merged into the request body exactly as
    /// given. This is where protocol- or model-specific settings go, such as
    /// an Anthropic `thinking` object. Where the adapter wrote an object and
    /// the same key here is an object too, the two are merged key by key, so
    /// `{"reasoning": {"summary": "auto"}}` joins the effort the adapter
    /// wrote. Any other value the adapter writes itself (`model`, the
    /// messages, `tools`, the options above) is kept and the value given
    /// here is dropped without an error. `output_schema` is kept whole: a
    /// key beside the schema is merged, a key inside it is not. Every other
    /// key is sent unchecked, a `null` included.
    ///
    /// "Kept" goes by the key the adapter wrote, not by meaning: a key the
    /// protocol also understands under another name is sent beside the
    /// adapter's own. An adapter may write further keys by default, and on a
    /// streaming call it sets the keys that turn streaming on whatever is
    /// given here; the adapter's documentation lists them. A field that
    /// changes the shape of the response can make it unreadable to the
    /// adapter.
    ///
    /// A serialized `null` reads as empty.
    #[serde(
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "serde_json::Map::is_empty"
    )]
    pub extra_body: serde_json::Map<String, serde_json::Value>,
    /// JSON Schema the final response should satisfy, rendered natively
    /// where the underlying protocol supports it. Schema validation and
    /// corrective retry stay host-side. `None` omits it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_schema: Option<serde_json::Value>,
    /// Provider-defined server-side tool declarations passed through to the
    /// protocol's `tools` array, appended after any client [`crate::ToolDefinition`]
    /// the frame offers. Each entry must be a non-empty JSON object; the host
    /// owns every protocol- and model-specific tool name, shape and URL.
    /// Server-side tools never enter the context's client tool state and are
    /// not invoked by the runtime. An empty list omits the key.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_tools: Vec<serde_json::Value>,
}

impl GenerationOptions {
    /// Sets the sampling temperature.
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Sets the upper bound on generated tokens.
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Sets the reasoning effort.
    pub fn with_reasoning_effort(mut self, reasoning_effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(reasoning_effort.into());
        self
    }

    /// Replaces the extra request body fields.
    pub fn with_extra_body(
        mut self,
        extra_body: serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        self.extra_body = extra_body;
        self
    }

    /// Sets the JSON Schema the final response should satisfy.
    pub fn with_output_schema(mut self, output_schema: serde_json::Value) -> Self {
        self.output_schema = Some(output_schema);
        self
    }

    /// Replaces the provider-defined server-side tool declarations.
    pub fn with_extra_tools(mut self, extra_tools: Vec<serde_json::Value>) -> Self {
        self.extra_tools = extra_tools;
        self
    }
}

fn null_as_empty<'de, D>(
    deserializer: D,
) -> Result<serde_json::Map<String, serde_json::Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::deserialize(deserializer)?.unwrap_or_default())
}

/// Provider-reported token accounting for one model response.
///
/// Reports four non-overlapping raw counts with the same meaning across all
/// wire protocols. Any reasoning or thinking tokens are included in
/// [`Self::output_tokens`].
///
/// Serializable for logs and tests; the serialized form is not part of the
/// stable set and may change in any release.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelUsage {
    /// Input tokens that neither hit nor were written to the prompt cache
    /// (uncached input).
    ///
    /// The meaning is the same across all wire protocols. This count does not
    /// overlap with [`Self::cache_read_tokens`], [`Self::cache_write_tokens`],
    /// or [`Self::output_tokens`].
    pub input_tokens: usize,
    /// All tokens generated by the model on the output side of the exchange,
    /// including any reasoning or thinking tokens.
    ///
    /// The meaning is the same across all wire protocols. This count does not
    /// overlap with [`Self::input_tokens`], [`Self::cache_read_tokens`], or
    /// [`Self::cache_write_tokens`].
    pub output_tokens: usize,
    /// Tokens read from the prompt cache, if disclosed by the endpoint.
    ///
    /// The meaning is the same across all wire protocols. `None` indicates the
    /// endpoint did not report it (never fabricated as 0). This count does
    /// not overlap with [`Self::input_tokens`], [`Self::cache_write_tokens`],
    /// or [`Self::output_tokens`].
    #[serde(default)]
    pub cache_read_tokens: Option<usize>,
    /// Tokens written to the prompt cache, if disclosed by the endpoint.
    ///
    /// The meaning is the same across all wire protocols. `None` indicates the
    /// endpoint did not report it (never fabricated as 0). This count does not
    /// overlap with [`Self::input_tokens`], [`Self::cache_read_tokens`], or
    /// [`Self::output_tokens`].
    #[serde(default)]
    pub cache_write_tokens: Option<usize>,
    /// Reasoning or thinking tokens generated by the model, if disclosed by
    /// the endpoint.
    ///
    /// The meaning is the same across all wire protocols. `None` indicates the
    /// endpoint did not report it. When present, this count is a subset of
    /// [`Self::output_tokens`]; hosts must not add it to output or total
    /// sums.
    #[serde(default)]
    pub reasoning_tokens: Option<usize>,
}
impl ModelUsage {
    /// Usage with the two counts every provider reports (uncached input tokens
    /// and total output tokens); the optional counts start undisclosed (`None`).
    pub fn new(input_tokens: usize, output_tokens: usize) -> Self {
        Self {
            input_tokens,
            output_tokens,
            cache_read_tokens: None,
            cache_write_tokens: None,
            reasoning_tokens: None,
        }
    }
}

/// Structured reasoning content: the model's readable thinking text.
/// Recorded as-is by callers; the kernel does not interpret or persist it.
///
/// Opaque provider items that must be echoed back on later turns are carried
/// as context material (such as [`crate::ContentPart::Sealed`] parts). This
/// observation is display-only.
///
/// Serializable for logs and tests; the serialized form is not part of the
/// stable set and may change in any release.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ReasoningPayload {
    /// The model's thinking text.
    pub text: String,
}
impl ReasoningPayload {
    /// A payload holding the given thinking text.
    pub fn new(text: impl Into<String>) -> Self {
        Self { text: text.into() }
    }
}

/// One read-only citation observation extracted from a provider's text
/// annotations or citations. It never changes the response text or the sealed
/// wire material replayed on later turns; it is display-only.
///
/// Serializable for logs and tests; the serialized form is not part of the
/// stable set and may change in any release.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Citation {
    /// The wire annotation or citation type, verbatim when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// A reference URL, when the provider supplied one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// A display title or document title, when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The quoted source text, when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cited_text: Option<String>,
    /// A zero-based start position in the cited text, when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_index: Option<usize>,
    /// A zero-based end position in the cited text, when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_index: Option<usize>,
}

/// Lifecycle phase of a server-side tool call observed on a stream.
///
/// More phases may be added; a match needs a wildcard arm. The value is
/// display-only and never authoritative: the complete output is in
/// [`StreamDelta::Done`].
///
/// Serializable for logs and tests; the serialized form is not part of the
/// stable set and may change in any release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ServerToolStatus {
    /// The provider started the server-side tool call.
    Started,
    /// The call is running.
    InProgress,
    /// The provider is searching or retrieving for the call.
    Searching,
    /// The call completed and produced a result.
    Completed,
}

/// The gateway result envelope. Pure response conversion consumes neither
/// this value nor its usage and reasoning; execution consumers retain them.
///
/// Serializable for logs and tests; the serialized form is not part of the
/// stable set and may change in any release.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelOutput {
    /// What the model said and asked: the [`ModelResponse`] fact.
    pub response: ModelResponse,
    /// Token accounting, when the provider disclosed it.
    pub usage: Option<ModelUsage>,
    /// Why generation ended: the [`ModelStopReason`] fact.
    pub stop_reason: ModelStopReason,
    /// The stop value exactly as the upstream provider or model sent it,
    /// so a host can inspect what an unrecognized stop condition was. `None`
    /// only for gateways with no wire value, such as test doubles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_stop_reason: Option<String>,
    /// Structured reasoning payload, when the provider emitted one.
    pub reasoning: Option<ReasoningPayload>,
    /// Read-only citation observations in wire order, extracted from message
    /// annotations or text citations. Empty when the provider sent none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub citations: Vec<Citation>,
}
impl ModelOutput {
    /// An output with its response and stop reason; usage, the raw stop value,
    /// reasoning and citations start absent.
    pub fn new(response: ModelResponse, stop_reason: ModelStopReason) -> Self {
        Self {
            response,
            stop_reason,
            usage: None,
            raw_stop_reason: None,
            reasoning: None,
            citations: Vec::new(),
        }
    }
}

/// Classification of a logical model invocation failure.
///
/// More kinds may be added; a match needs a wildcard arm, and an unknown kind
/// is best treated like [`Self::Permanent`]: not retried.
///
/// Serializable for logs and tests; the serialized form is not part of the
/// stable set and may change in any release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ModelInvokeErrorKind {
    /// Recoverable failure a retry policy may allow: transport hiccups,
    /// rate limits, server-side errors.
    Transient,
    /// The request exceeded its deadline.
    TimedOut,
    /// The invocation was cancelled through its [`CallControl`], before send
    /// or while in flight.
    Cancelled,
    /// Another attempt will not help. Usually the provider refused: a
    /// rejected credential, an unknown model or path, or any other refusal
    /// not classified below; such an error carries a status, or a code when
    /// it arrived inside a successful response. Without either, the fault is
    /// local: the transport could not build the request.
    Permanent,
    /// The provider answered and the adapter could not use the answer: a
    /// success body or stream that is malformed or breaks the protocol's own
    /// rules, or any response over a configured size limit. Not retryable. Unlike
    /// [`Self::Permanent`], changing the credential, model or endpoint
    /// setting is not the remedy; the adapter and the server disagree about
    /// the wire.
    Undecodable,
    /// The request itself is malformed. Either the provider rejected it, or
    /// the adapter refused it before anything was sent: options outside the
    /// protocol's range, a body that is not an object, or a decoder used
    /// against its contract.
    InvalidRequest,
    /// No observable outcome — e.g. a stream that ended without `Done`.
    UnknownOutcome,
}

/// A model-invocation failure: a [`ModelInvokeErrorKind`] plus human-readable
/// detail (provider text included where available).
///
/// `status` and `code` repeat, as data, what the message says in words, so a
/// host can choose what to tell its user without parsing the message.
///
/// `retry_delay` carries a server-requested wait (an HTTP `retry-after` or
/// `retry-after-ms` header) when the transport filled one. The kernel does
/// not act on it; a caller-side retry policy decides whether to honor it.
///
/// `Display` prints the message alone; the kind is data, not prose.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{message}")]
#[non_exhaustive]
pub struct ModelInvokeError {
    /// The failure classification.
    pub kind: ModelInvokeErrorKind,
    /// Human-readable failure detail.
    pub message: String,
    /// The HTTP status of a non-success response. `None` when the failure
    /// did not come from one: a transport fault, a local check, or an error
    /// reported inside a successful response.
    pub status: Option<u16>,
    /// The provider's own error code or type, such as `rate_limit_error`.
    /// `None` when the provider named none or the value was not a short
    /// identifier.
    pub code: Option<String>,
    /// Server-requested delay before another attempt, when the provider sent
    /// one. `None` when no usable delay was disclosed.
    pub retry_delay: Option<Duration>,
}
impl ModelInvokeError {
    /// Assembles an error from its kind and message, with no status, code or
    /// retry delay.
    pub fn new(kind: ModelInvokeErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            status: None,
            code: None,
            retry_delay: None,
        }
    }
    /// Records the HTTP status of the non-success response behind this error.
    pub fn with_status(mut self, status: u16) -> Self {
        self.status = Some(status);
        self
    }
    /// Records the provider's error code or type. The caller passes only a
    /// short identifier; the kernel stores it as given.
    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }
    /// Sets the server-requested retry delay. A retry policy may wait this
    /// long instead of using its own backoff.
    pub fn with_retry_delay(mut self, delay: Duration) -> Self {
        self.retry_delay = Some(delay);
        self
    }
}

/// Prompt-cache instruction carried on a [`ModelRequest`]. Adapters map this
/// directive to protocol-specific cache mechanisms or treat it as a no-op where
/// caching is automatic or unsupported.
///
/// Exhaustive on purpose: a renderer that marks cache anchors matches every
/// directive, so a new one is a breaking change.
///
/// Serializable for logs and tests; the serialized form is not part of the
/// stable set and may change in any release.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheDirective {
    /// Mark no explicit cache breakpoints (the default).
    #[default]
    None,
    /// Mark the stable-prefix anchors so provider caches cover the tool
    /// surface, the system prefix, and the latest stable conversation
    /// message.
    StablePrefix,
}

/// Everything one logical invocation needs. All fields stay unchanged across
/// internal retries; the gateway owns any attempt numbering and retry policy.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ModelRequest {
    /// Identifies the turn + round this logical invocation belongs to; the same id
    /// recurs on every retry.
    pub invocation_id: InvocationId,
    /// The [`ContextFrame`] the gateway renders for the invocation.
    pub frame: ContextFrame,
    /// Which model to invoke.
    pub model: ModelRef,
    /// The [`GenerationOptions`] governing sampling.
    pub generation: GenerationOptions,
    /// The prompt-cache instruction the translation face renders. Invariant
    /// across retries like the rest of the request.
    pub cache: CacheDirective,
}
impl ModelRequest {
    /// A request with default generation options and no cache directive. The
    /// tools offered are the frame's [`crate::ToolChange`] blocks.
    pub fn new(invocation_id: InvocationId, frame: ContextFrame, model: ModelRef) -> Self {
        Self {
            invocation_id,
            frame,
            model,
            generation: GenerationOptions::default(),
            cache: CacheDirective::None,
        }
    }
}

/// The model-invocation port: concrete gateways (provider adapters) live
/// outside the kernel and translate [`ModelRequest`]s onto their transport,
/// honoring the invocation's control plane.
#[async_trait]
pub trait ModelGateway: Send + Sync {
    /// Runs one logical invocation, returning the
    /// assembled [`ModelOutput`], or a classified [`ModelInvokeError`].
    /// Cancellation and the deadline arrive through `control`.
    async fn invoke(
        &self,
        request: &ModelRequest,
        control: &CallControl,
    ) -> Result<ModelOutput, ModelInvokeError>;

    /// Streams one logical output. Once any delta has been yielded, transparent
    /// retries are prohibited. The final Done alone supplies material for
    /// submission. Default implementation: degenerates to a
    /// single [`StreamDelta::Done`] after `invoke` — providers that never
    /// implemented streaming keep working through the same port; streaming
    /// providers override to expose real token increments.
    async fn stream(
        &self,
        request: &ModelRequest,
        control: &CallControl,
    ) -> Result<ModelStream, ModelInvokeError> {
        let output = self.invoke(request, control).await?;
        Ok(completed_model_stream(output))
    }
}

/// Bounded stream of provider deltas. Cancellation is observable through
/// the same `CallControl` the `invoke` path uses — drivers race
/// `next()` against the cancellation token, never poll.
pub type ModelStream = std::pin::Pin<Box<dyn futures_core::Stream<Item = StreamDelta> + Send>>;

struct OnceModelStream {
    item: Option<ModelOutput>,
}

impl futures_core::Stream for OnceModelStream {
    type Item = StreamDelta;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let delta = self
            .item
            .take()
            .map(|final_output| StreamDelta::Done { final_output });
        std::task::Poll::Ready(delta)
    }
}

/// Wrap an already-complete output as a single-`Done` stream — the
/// degenerate form the default `stream` implementation and tests use.
pub fn completed_model_stream(output: ModelOutput) -> ModelStream {
    Box::pin(OnceModelStream { item: Some(output) })
}

/// One incremental observation from a streaming provider.
///
/// Contract: `Done` MUST carry the fully-assembled [`ModelOutput`] (ordered
/// items, tool-call drafts with stable ids, usage) — deltas are advisory
/// observations for hosts, never the source of truth. A stream that ends
/// without `Done` is an `UnknownOutcome`-shaped failure at the driver.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum StreamDelta {
    /// An increment of assistant text.
    TextDelta {
        /// The new text fragment.
        delta: String,
    },
    /// An increment of reasoning/thinking text.
    ReasoningDelta {
        /// The new reasoning fragment.
        delta: String,
    },
    /// An increment of one streamed tool call, identified by its position
    /// among the model's tool calls. A call seen here is an observation: the
    /// calls to act on are the ones in `Done`, which leaves out a call the
    /// response stopped in the middle of.
    ToolCallDelta {
        /// Position of this call among the model's tool-call drafts — how
        /// deltas are matched to calls.
        call_index: usize,
        /// Provider-issued id retained verbatim when the gateway assembles
        /// the complete tool declaration in `Done`.
        provider_call_id: Option<String>,
        /// Incremental fragment of the tool name, when the provider streams it.
        name_delta: Option<String>,
        /// Incremental fragment of the call's JSON arguments.
        arguments_delta: Option<String>,
    },
    /// A read-only observation of a provider-executed server-side tool call.
    /// It is display-only: the authoritative result and any replay material
    /// stay in `Done`, and server-side calls never enter the client tool
    /// batch.
    ServerToolDelta {
        /// Ordinal of this server-side call among the stream's server-side
        /// tool calls, assigned in first-seen order.
        call_index: usize,
        /// Provider-issued identifier, when disclosed.
        provider_call_id: Option<String>,
        /// Provider tool name or item type, verbatim (for example a
        /// protocol item type or a named server tool).
        tool_name: String,
        /// Lifecycle phase reported by the provider.
        status: ServerToolStatus,
        /// Optional display-only fragment, such as streamed argument JSON.
        detail: Option<String>,
    },
    /// A mid-stream token-usage observation.
    Usage(ModelUsage),
    /// Terminal delta: generation ended. Carries the fully-assembled output —
    /// the source of truth per this enum's contract, including its
    /// [`ModelStopReason`].
    Done {
        /// The fully-assembled [`ModelOutput`] — the authoritative result.
        final_output: ModelOutput,
    },
    /// In-stream failure observation carrying the gateway's own
    /// [`ModelInvokeError`], so an error before any delta keeps its
    /// classification and any server-requested retry delay.
    Error {
        /// The failure the gateway produced.
        error: ModelInvokeError,
    },
}
