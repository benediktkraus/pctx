use crate::{
    connection_pool::McpConnectionPool,
    error::RegistryError,
    events::{
        CallbackInvocationEvent, EventOutcome, McpToolCallEvent, RegistryEvent, RegistryTrace,
    },
};
use pctx_config::server::ServerConfig;
use rmcp::{
    RoleClient,
    model::{
        CallToolRequestParams, CallToolResult, CancelledNotification, CancelledNotificationParam,
        ClientRequest, JsonObject, RawContent, Request, RequestId, ServerResult,
    },
    service::{Peer, PeerRequestOptions},
};
use serde_json::json;
use std::{
    collections::HashMap,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex as StdMutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Instant, SystemTime},
};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, instrument, warn};

struct PendingMcpRequest {
    peer: Peer<RoleClient>,
    request_id: RequestId,
}

static NEXT_PENDING_MCP_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

pub type CallbackFn = Arc<
    dyn Fn(
            Option<serde_json::Value>,
        ) -> Pin<Box<dyn Future<Output = Result<serde_json::Value, String>> + Send>>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct McpToolId {
    pub sever_name: String,
    pub tool_name: String,
}
impl McpToolId {
    pub fn id(&self) -> String {
        format!("{}__{}", &self.sever_name, self.tool_name)
    }
}

#[derive(Clone)]
pub enum RegistryAction {
    Mcp(McpToolId),
    Callback(CallbackFn),
}

#[derive(Clone, Default)]
pub struct PctxRegistry {
    /// All registered actions keyed by their id. An action is either an MCP
    /// tool call (identified by server + tool name) or a local Rust callback.
    actions: Arc<RwLock<HashMap<String, RegistryAction>>>,
    /// Configuration for each registered upstream MCP server, keyed by server
    /// name. Used by [`invoke`] to look up connection details when dispatching
    /// an [`RegistryAction::Mcp`] action.
    ///
    /// [`invoke`]: PctxRegistry::invoke
    servers: Arc<RwLock<HashMap<String, ServerConfig>>>,
    /// Connection pool used for upstream MCP calls. By default each registry
    /// gets its own fresh pool, so connections are scoped to the registry's
    /// lifetime. Pass a shared pool via [`with_pool`] to reuse connections
    /// across multiple registries (e.g. for a session-scoped pool).
    ///
    /// [`with_pool`]: PctxRegistry::with_pool
    connection_pool: Arc<McpConnectionPool>,
    /// Append-only log of every [`invoke`] call: inputs, outputs, and timing.
    ///
    /// All clones of this registry share the same log. Use [`trace`] to
    /// obtain a handle for reading or passing to other components.
    ///
    /// [`invoke`]: PctxRegistry::invoke
    /// [`trace`]: PctxRegistry::trace
    trace: RegistryTrace,
    /// Cancellation inherited from the enclosing Code Mode request, when present.
    cancellation_token: Option<CancellationToken>,
    /// Active upstream peers needed to send cancellation after a Deno op future is dropped.
    pending_mcp_requests: Arc<StdMutex<HashMap<u64, PendingMcpRequest>>>,
}

impl PctxRegistry {
    /// Returns the ids of this Pctx Registry.
    ///
    /// # Panics
    ///
    /// Panics if it fails acquiring the lock
    pub fn ids(&self) -> Vec<String> {
        self.actions
            .read()
            .unwrap()
            .keys()
            .map(String::from)
            .collect()
    }

    /// Replaces the registry's connection pool with the provided one.
    ///
    /// Use this to share a session-scoped pool across multiple registries so
    /// that upstream connections survive across `execute_typescript` calls.
    pub fn with_pool(mut self, pool: Arc<McpConnectionPool>) -> Self {
        self.connection_pool = pool;
        self
    }

    /// Attach the enclosing MCP request cancellation signal to downstream calls.
    /// Pending request tracking is scoped to this cancellation owner even when
    /// actions, traces, and the connection pool are shared with registry clones.
    pub fn with_cancellation_token(mut self, token: CancellationToken) -> Self {
        self.cancellation_token = Some(token);
        self.pending_mcp_requests = Arc::default();
        self
    }

    fn track_pending_mcp_request(&self, peer: Peer<RoleClient>, request_id: RequestId) -> u64 {
        let key = NEXT_PENDING_MCP_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
        self.pending_mcp_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, PendingMcpRequest { peer, request_id });
        key
    }

    fn remove_pending_mcp_request(&self, key: u64) -> Option<PendingMcpRequest> {
        self.pending_mcp_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key)
    }

    /// Forward cancellation for active upstream calls before dropping a Code Mode runtime.
    pub async fn cancel_pending_mcp_requests(&self) {
        let pending = {
            let mut requests = self
                .pending_mcp_requests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            requests
                .drain()
                .map(|(_, request)| request)
                .collect::<Vec<_>>()
        };

        for request in pending {
            let notification = CancelledNotification::new(CancelledNotificationParam {
                request_id: request.request_id.clone(),
                reason: Some("enclosing MCP request cancelled".to_string()),
            });
            if let Err(error) = request.peer.send_notification(notification.into()).await {
                warn!(request_id = ?request.request_id, error = %error, "Could not forward MCP cancellation");
            }
        }
    }

    /// Returns the underlying connection pool shared by this registry.
    pub fn pool(&self) -> Arc<McpConnectionPool> {
        self.connection_pool.clone()
    }

    /// Returns the trace shared by all clones of this registry.
    pub fn trace(&self) -> &RegistryTrace {
        &self.trace
    }

    /// Eagerly opens connections to all registered MCP servers.
    ///
    /// Iterates every server config currently held in the registry and calls
    /// [`McpConnectionPool::get_or_connect`] so that the connections are ready
    /// before the first tool call arrives. Failures are logged as warnings
    /// rather than returned as errors so that a single unreachable server does
    /// not block the others from warming up.
    pub async fn prewarm_pool(&self) -> Result<(), RegistryError> {
        let server_configs = self
            .servers
            .read()
            .map_err(|e| {
                RegistryError::Config(format!(
                    "Failed obtaining write lock on MCP server registry: {e}"
                ))
            })?
            .clone();

        for server in server_configs.values() {
            match self.connection_pool.get_or_connect(server).await {
                Ok(_) => debug!("pool: pre-warmed connection to \"{}\"", &server.name),
                Err(e) => warn!("pool: pre-warm failed for \"{}\": {e}", &server.name),
            };
        }

        Ok(())
    }

    pub fn add_mcp(&self, tool_names: &[String], cfg: ServerConfig) -> Result<(), RegistryError> {
        // confirm unique server name
        let mut servers = self.servers.write().map_err(|e| {
            RegistryError::Config(format!(
                "Failed obtaining write lock on MCP server registry: {e}"
            ))
        })?;
        if servers.contains_key(&cfg.name) {
            return Err(RegistryError::Config(format!(
                "MCP Server with name \"{}\" is already registered, you cannot register two MCP servers with the same name",
                cfg.name
            )));
        }

        // confirm unique MCP tool ids
        let to_add: Vec<McpToolId> = tool_names
            .into_iter()
            .map(|n| McpToolId {
                sever_name: cfg.name.clone(),
                tool_name: n.clone(),
            })
            .collect();

        let mut actions = self.actions.write().map_err(|e| {
            RegistryError::Config(format!(
                "Failed obtaining write lock on action registry: {e}"
            ))
        })?;
        let already_exists: Vec<String> = to_add
            .iter()
            .filter_map(|t| {
                if actions.contains_key(&t.id()) {
                    Some(t.id())
                } else {
                    None
                }
            })
            .collect();
        if servers.contains_key(&cfg.name) {
            return Err(RegistryError::Config(format!(
                "Registry action(s) with id(s) {already_exists:?} are already registered, you cannot register two registry actions with the same id",
            )));
        }

        // register
        servers.insert(cfg.name.clone(), cfg);
        actions.extend(to_add.into_iter().map(|t| (t.id(), RegistryAction::Mcp(t))));

        Ok(())
    }

    pub fn add_callback(&self, id: &str, callback: CallbackFn) -> Result<(), RegistryError> {
        let mut actions = self.actions.write().map_err(|e| {
            RegistryError::Config(format!(
                "Failed obtaining write lock on action registry: {e}"
            ))
        })?;

        if actions.contains_key(id) {
            return Err(RegistryError::Config(format!(
                "Registry action with id {id:?} is already registered, you cannot register two registry actions with the same id",
            )));
        }

        actions.insert(id.into(), RegistryAction::Callback(callback));

        Ok(())
    }

    /// Remove an action from the registry by id
    ///
    /// # Panics
    ///
    /// Panics if cannot obtain lock
    pub fn remove(&self, id: &str) -> Option<RegistryAction> {
        let mut actions = self.actions.write().unwrap();
        actions.remove(id)
    }

    /// Get an action from the registry by id
    ///
    /// # Panics
    ///
    /// Panics if the internal lock is poisoned (i.e., a thread panicked while holding the lock)
    pub fn get(&self, id: &str) -> Option<RegistryAction> {
        let actions = self.actions.read().unwrap();
        actions.get(id).cloned()
    }

    /// Confirms the  registry contains a given id
    ///
    /// # Panics
    ///
    /// Panics if the internal lock is poisoned (i.e., a thread panicked while holding the lock)
    pub fn has(&self, id: &str) -> bool {
        let actions = self.actions.read().unwrap();
        actions.contains_key(id)
    }

    /// invokes the action with the provided args
    ///
    /// # Errors
    ///
    /// This function will return an error if an action by the provided id doesn't exist
    /// or if the action itself fails
    #[instrument(name = "invoke_registry_action", skip_all, fields(id = id), err)]
    pub async fn invoke(
        &self,
        id: &str,
        args: Option<JsonObject>,
    ) -> Result<serde_json::Value, RegistryError> {
        let action = self.get(id).ok_or_else(|| {
            RegistryError::ToolCall(format!("Action with id \"{id}\" does not exist"))
        })?;

        match action {
            RegistryAction::Callback(callback_fn) => {
                let args_json = args.as_ref().map(|a| json!(a));
                let started_at = SystemTime::now();
                let timer = Instant::now();

                info!("Invoking callback");
                debug!(args = ?args_json, "Callback arguments");

                let result = callback_fn(args.map(|a| json!(a))).await.map_err(|e| {
                    RegistryError::ExecutionError(format!(
                        "Failed calling callback with id \"{id}\": {e}",
                    ))
                });

                match &result {
                    Ok(_) => info!(
                        duration_ms = timer.elapsed().as_millis(),
                        "Callback succeeded"
                    ),
                    Err(e) => warn!(
                        duration_ms = timer.elapsed().as_millis(),
                        error = %e,
                        "Callback failed"
                    ),
                }

                self.trace
                    .push(RegistryEvent::CallbackInvocation(CallbackInvocationEvent {
                        id: id.to_string(),
                        args: args_json,
                        outcome: match &result {
                            Ok(v) => EventOutcome::Success { output: v.clone() },
                            Err(e) => EventOutcome::Error {
                                message: e.to_string(),
                            },
                        },
                        started_at,
                        ended_at: SystemTime::now(),
                    }));

                result
            }

            RegistryAction::Mcp(mcp_id) => {
                let server = {
                    let servers = self.servers.read().map_err(|e| {
                        RegistryError::Config(format!(
                            "Failed obtaining read lock on MCP server registry: {e}"
                        ))
                    })?;
                    servers
                        .get(&mcp_id.sever_name)
                        .ok_or(RegistryError::ToolCall(format!(
                            "MCP server with name \"{}\" does not exist",
                            &mcp_id.sever_name
                        )))?
                        .clone()
                };

                let args_json = args.as_ref().map(|a| json!(a));
                let started_at = SystemTime::now();
                let timer = Instant::now();

                info!("Calling MCP tool");
                debug!(args = ?args_json, "MCP tool arguments");

                let connection = if let Some(token) = self.cancellation_token.as_ref() {
                    tokio::select! {
                        biased;
                        _ = token.cancelled() => {
                            return Err(RegistryError::ToolCall(
                                "MCP request cancelled while connecting".to_string(),
                            ));
                        }
                        result = self.connection_pool.get_or_connect(&server) => result,
                    }
                } else {
                    self.connection_pool.get_or_connect(&server).await
                };
                let (client, cached_client) = connection.map_err(|err| {
                    warn!(
                        server = %mcp_id.sever_name,
                        error = %err,
                        "Could not connect to MCP: initialization failure"
                    );
                    err
                })?;

                let mut params = CallToolRequestParams::new(mcp_id.tool_name.to_string());
                if let Some(args) = args {
                    params = params.with_arguments(args);
                }
                let mut request = client
                    .send_cancellable_request(
                        ClientRequest::CallToolRequest(Request::new(params)),
                        PeerRequestOptions::no_options(),
                    )
                    .await
                    .map_err(|e| {
                        RegistryError::ToolCall(format!(
                            "Tool call \"{}\" failed: {e}",
                            mcp_id.id()
                        ))
                    })?;
                let pending_request_id =
                    self.track_pending_mcp_request(request.peer.clone(), request.id.clone());
                let response = if let Some(token) = self.cancellation_token.as_ref() {
                    let response = tokio::select! {
                        biased;
                        _ = token.cancelled() => None,
                        response = &mut request.rx => Some(response),
                    };
                    match response {
                        None => {
                            // The enclosing executor sends the tracked cancellation after it
                            // drops this Deno op future, so the notification is awaited on a
                            // live runtime rather than being canceled with this future.
                            return Err(RegistryError::ToolCall(format!(
                                "Tool call \"{}\" cancelled",
                                mcp_id.id()
                            )));
                        }
                        Some(response) => {
                            self.remove_pending_mcp_request(pending_request_id);
                            response.map_err(|_| {
                                RegistryError::ToolCall(format!(
                                    "Tool call \"{}\" transport closed",
                                    mcp_id.id()
                                ))
                            })?
                        }
                    }
                } else {
                    let response = request.await_response().await;
                    self.remove_pending_mcp_request(pending_request_id);
                    response
                };
                let tool_result = response
                    .map_err(|e| {
                        RegistryError::ToolCall(format!(
                            "Tool call \"{}\" failed: {e}",
                            mcp_id.id()
                        ))
                    })
                    .and_then(|response| match response {
                        ServerResult::CallToolResult(result) => Ok(result),
                        other => Err(RegistryError::ToolCall(format!(
                            "Tool call \"{}\" returned an unexpected response: {other:?}",
                            mcp_id.id()
                        ))),
                    });

                let result = tool_result.and_then(|tool_result| {
                    let is_error = tool_result.is_error.unwrap_or(false);
                    let val = tool_result_value(&mcp_id, tool_result);

                    // Surface the server's error content so callers can see why it failed
                    if is_error {
                        return Err(RegistryError::ToolCall(tool_error_message(&mcp_id, &val)));
                    }

                    Ok(val)
                });

                match &result {
                    Ok(_) => info!(
                        cached_client,
                        duration_ms = timer.elapsed().as_millis(),
                        "MCP tool call succeeded"
                    ),
                    Err(e) => warn!(
                        cached_client,
                        duration_ms = timer.elapsed().as_millis(),
                        error = %e,
                        "MCP tool call failed"
                    ),
                }

                self.trace
                    .push(RegistryEvent::McpToolCall(McpToolCallEvent {
                        server: mcp_id.sever_name.clone(),
                        tool: mcp_id.tool_name.clone(),
                        cached_client,
                        args: args_json,
                        outcome: match &result {
                            Ok(v) => EventOutcome::Success { output: v.clone() },
                            Err(e) => EventOutcome::Error {
                                message: e.to_string(),
                            },
                        },
                        started_at,
                        ended_at: SystemTime::now(),
                    }));

                result
            }
        }
    }
}

/// Maximum number of bytes of upstream error content included in a tool call error message
const MAX_TOOL_ERROR_DETAIL_BYTES: usize = 8 * 1024;

/// Converts an MCP tool result into a JSON value, preferring `structuredContent`,
/// then the first text content (parsed as JSON when possible), then the raw content array.
fn tool_result_value(mcp_id: &McpToolId, tool_result: CallToolResult) -> serde_json::Value {
    if let Some(structured) = tool_result.structured_content {
        debug!(tool = %mcp_id.id(), "tool result: using structured content");
        structured
    } else if let Some(RawContent::Text(text_content)) = tool_result.content.first().map(|a| &**a) {
        // Try to parse as JSON, fallback to string value
        match serde_json::from_str(&text_content.text) {
            Ok(json) => {
                debug!(
                    tool = %mcp_id.id(),
                    "tool result: parsed text content as JSON"
                );
                json
            }
            Err(e) => {
                debug!(
                    tool = %mcp_id.id(),
                    error = %e,
                    "tool result: text content is not JSON, using raw string"
                );
                serde_json::Value::String(text_content.text.clone())
            }
        }
    } else {
        // Return the whole content array as JSON
        debug!(
            tool = %mcp_id.id(),
            content_len = tool_result.content.len(),
            "tool result: no structured or text content, using raw content array"
        );
        json!(tool_result.content)
    }
}

/// Builds the error message for a tool result with `isError: true`, including the
/// server-provided error content (truncated to `MAX_TOOL_ERROR_DETAIL_BYTES`)
fn tool_error_message(mcp_id: &McpToolId, content: &serde_json::Value) -> String {
    let detail = match content {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(s) => s.trim().to_string(),
        serde_json::Value::Array(a) if a.is_empty() => String::new(),
        other => other.to_string(),
    };

    if detail.is_empty() {
        return format!("Tool call \"{}\" failed", mcp_id.id());
    }

    let detail = if detail.len() > MAX_TOOL_ERROR_DETAIL_BYTES {
        let mut end = MAX_TOOL_ERROR_DETAIL_BYTES;
        while !detail.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}... (truncated)", &detail[..end])
    } else {
        detail
    };

    format!("Tool call \"{}\" failed: {detail}", mcp_id.id())
}

impl std::fmt::Debug for PctxRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let actions: Vec<String> = match self.actions.read() {
            Ok(a) => a.keys().cloned().collect(),
            Err(_) => vec!["<locked>".to_string()],
        };
        let servers: Vec<String> = match self.servers.read() {
            Ok(s) => s.keys().cloned().collect(),
            Err(_) => vec!["<locked>".to_string()],
        };
        f.debug_struct("PctxRegistry")
            .field("actions", &actions)
            .field("servers", &servers)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Display for PctxRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let actions = self.actions.read();
        let servers = self.servers.read();
        let action_count = actions.as_ref().map(|a| a.len()).unwrap_or(0);
        let server_count = servers.as_ref().map(|s| s.len()).unwrap_or(0);
        write!(
            f,
            "PctxRegistry({action_count} actions, {server_count} servers)"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::model::Content;

    fn id() -> McpToolId {
        McpToolId {
            sever_name: "ledger".to_string(),
            tool_name: "post_entry".to_string(),
        }
    }

    fn error_message(result: CallToolResult) -> String {
        tool_error_message(&id(), &tool_result_value(&id(), result))
    }

    #[test]
    fn error_includes_text_content() {
        let msg = error_message(CallToolResult::error(vec![Content::text(
            "account_id 42 does not exist",
        )]));
        assert_eq!(
            msg,
            "Tool call \"ledger__post_entry\" failed: account_id 42 does not exist"
        );
    }

    #[test]
    fn error_includes_json_text_content() {
        let msg = error_message(CallToolResult::error(vec![Content::text(
            r#"{"code":"INSUFFICIENT_FUNDS","retryable":false}"#,
        )]));
        assert_eq!(
            msg,
            r#"Tool call "ledger__post_entry" failed: {"code":"INSUFFICIENT_FUNDS","retryable":false}"#
        );
    }

    #[test]
    fn error_includes_structured_content() {
        let msg = error_message(CallToolResult::structured_error(
            json!({"code": "RATE_LIMITED"}),
        ));
        assert_eq!(
            msg,
            r#"Tool call "ledger__post_entry" failed: {"code":"RATE_LIMITED"}"#
        );
    }

    #[test]
    fn error_without_content_keeps_generic_message() {
        let msg = error_message(CallToolResult::error(vec![]));
        assert_eq!(msg, "Tool call \"ledger__post_entry\" failed");
    }

    #[test]
    fn error_detail_is_truncated_on_char_boundary() {
        let long = "é".repeat(MAX_TOOL_ERROR_DETAIL_BYTES);
        let msg = error_message(CallToolResult::error(vec![Content::text(long)]));
        assert!(msg.ends_with("... (truncated)"));
        assert!(msg.len() < MAX_TOOL_ERROR_DETAIL_BYTES + 100);
    }
}
