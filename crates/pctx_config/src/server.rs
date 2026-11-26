use futures::{StreamExt, stream::BoxStream};
use http::{HeaderMap, HeaderName, HeaderValue};
use rmcp::{
    RoleClient, ServiceExt,
    model::{
        ClientCapabilities, ClientInfo, ClientJsonRpcMessage, ClientNotification, Implementation,
        InitializeRequestParams, RequestId,
    },
    service::{ClientInitializeError, RunningService},
    transport::{
        StreamableHttpClientTransport,
        child_process::{ConfigureCommandExt, TokioChildProcess},
        streamable_http_client::{
            SseError, StreamableHttpClient, StreamableHttpClientTransportConfig,
            StreamableHttpError, StreamableHttpPostResponse,
        },
    },
};
use serde::{Deserialize, Serialize};
use sse_stream::Sse;
use std::str::FromStr;
use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, Weak},
};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

pub use rmcp::ServiceError;

use super::auth::AuthConfig;

#[derive(Clone)]
struct CancellableHttpClient {
    inner: reqwest::Client,
    active_requests: Arc<Mutex<HashMap<RequestId, Weak<CancellationToken>>>>,
}

impl CancellableHttpClient {
    fn new(inner: reqwest::Client) -> Self {
        Self {
            inner,
            active_requests: Arc::default(),
        }
    }

    fn remove_request(
        active_requests: &Mutex<HashMap<RequestId, Weak<CancellationToken>>>,
        request_id: &RequestId,
        token: &Arc<CancellationToken>,
    ) {
        let weak_token = Arc::downgrade(token);
        let mut requests = active_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if requests
            .get(request_id)
            .is_some_and(|registered| registered.ptr_eq(&weak_token))
        {
            requests.remove(request_id);
        }
    }

    fn cancel_notification(
        active_requests: &Mutex<HashMap<RequestId, Weak<CancellationToken>>>,
        message: &ClientJsonRpcMessage,
    ) {
        if let ClientJsonRpcMessage::Notification(notification) = message
            && let ClientNotification::CancelledNotification(cancelled) = &notification.notification
        {
            Self::cancel_request(active_requests, &cancelled.params.request_id);
        }
    }

    fn cancel_request(
        active_requests: &Mutex<HashMap<RequestId, Weak<CancellationToken>>>,
        request_id: &RequestId,
    ) {
        let token = active_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(request_id)
            .and_then(|token| token.upgrade());
        if let Some(token) = token {
            token.cancel();
        }
    }

    fn cancellable_stream(
        stream: BoxStream<'static, Result<Sse, SseError>>,
        request_id: RequestId,
        token: Arc<CancellationToken>,
        active_requests: Arc<Mutex<HashMap<RequestId, Weak<CancellationToken>>>>,
    ) -> BoxStream<'static, Result<Sse, SseError>> {
        futures::stream::unfold(
            (stream, request_id, token, active_requests),
            |(mut stream, request_id, token, active_requests)| async move {
                tokio::select! {
                    event = stream.next() => match event {
                        Some(event) => Some((event, (stream, request_id, token, active_requests))),
                        None => {
                            Self::remove_request(&active_requests, &request_id, &token);
                            None
                        }
                    },
                    () = token.cancelled() => {
                        Self::remove_request(&active_requests, &request_id, &token);
                        None
                    }
                }
            },
        )
        .boxed()
    }
}

impl StreamableHttpClient for CancellableHttpClient {
    type Error = reqwest::Error;

    async fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>> {
        let pending_request = match &message {
            ClientJsonRpcMessage::Request(request) => {
                let request_id = request.id.clone();
                let token = Arc::new(CancellationToken::new());
                let mut requests = self
                    .active_requests
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                requests.retain(|_, registered| registered.strong_count() > 0);
                requests.insert(request_id.clone(), Arc::downgrade(&token));
                Some((request_id, token))
            }
            ClientJsonRpcMessage::Notification(_) => {
                Self::cancel_notification(&self.active_requests, &message);
                None
            }
            _ => None,
        };

        let response = self
            .inner
            .post_message(uri, message, session_id, auth_header, custom_headers)
            .await;
        match response {
            Ok(StreamableHttpPostResponse::Sse(stream, session_id)) => {
                if let Some((request_id, token)) = pending_request {
                    let stream = Self::cancellable_stream(
                        stream,
                        request_id,
                        token,
                        Arc::clone(&self.active_requests),
                    );
                    Ok(StreamableHttpPostResponse::Sse(stream, session_id))
                } else {
                    Ok(StreamableHttpPostResponse::Sse(stream, session_id))
                }
            }
            other => {
                if let Some((request_id, token)) = pending_request {
                    Self::remove_request(&self.active_requests, &request_id, &token);
                }
                other
            }
        }
    }

    async fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<(), StreamableHttpError<Self::Error>> {
        self.inner
            .delete_session(uri, session_id, auth_header, custom_headers)
            .await
    }

    async fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<BoxStream<'static, Result<Sse, SseError>>, StreamableHttpError<Self::Error>> {
        self.inner
            .get_stream(uri, session_id, last_event_id, auth_header, custom_headers)
            .await
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub name: String,
    #[serde(flatten)]
    pub transport: ServerTransport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ServerTransport {
    Http(HttpServerConfig),
    Stdio(StdioServerConfig),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HttpServerConfig {
    pub url: url::Url,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auth: Option<AuthConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StdioServerConfig {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
}

impl ServerConfig {
    pub fn new(name: String, url: url::Url) -> Self {
        Self {
            name,
            transport: ServerTransport::Http(HttpServerConfig { url, auth: None }),
        }
    }

    pub fn new_stdio(
        name: String,
        command: String,
        args: Vec<String>,
        env: BTreeMap<String, String>,
    ) -> Self {
        Self {
            name,
            transport: ServerTransport::Stdio(StdioServerConfig { command, args, env }),
        }
    }

    pub fn http(&self) -> Option<&HttpServerConfig> {
        match &self.transport {
            ServerTransport::Http(cfg) => Some(cfg),
            ServerTransport::Stdio(_) => None,
        }
    }

    pub fn http_mut(&mut self) -> Option<&mut HttpServerConfig> {
        match &mut self.transport {
            ServerTransport::Http(cfg) => Some(cfg),
            ServerTransport::Stdio(_) => None,
        }
    }

    pub fn stdio(&self) -> Option<&StdioServerConfig> {
        match &self.transport {
            ServerTransport::Stdio(cfg) => Some(cfg),
            ServerTransport::Http(_) => None,
        }
    }

    pub fn set_auth(&mut self, auth: Option<AuthConfig>) {
        if let Some(http_cfg) = self.http_mut() {
            http_cfg.auth = auth;
        }
    }

    pub fn display_target(&self) -> String {
        match &self.transport {
            ServerTransport::Http(cfg) => cfg.url.to_string(),
            ServerTransport::Stdio(cfg) => {
                if cfg.args.is_empty() {
                    cfg.command.clone()
                } else {
                    format!("{} {}", cfg.command, cfg.args.join(" "))
                }
            }
        }
    }

    /// Connects to the MCP server as specified in the `ServerConfig`
    ///
    /// # Errors
    ///
    /// This function will return an error if unable to connect and send the
    /// initialization request
    pub async fn connect(
        &self,
    ) -> Result<RunningService<RoleClient, InitializeRequestParams>, McpConnectionError> {
        let init_request = ClientInfo::new(
            ClientCapabilities::default(),
            Implementation::new(
                "pctx-client",
                option_env!("CARGO_PKG_VERSION").unwrap_or("0.1.0"),
            ),
        );

        match &self.transport {
            ServerTransport::Http(http_cfg) => {
                let mut default_headers = HeaderMap::new();

                // Add auth to http client
                if let Some(a) = &http_cfg.auth {
                    match a {
                        AuthConfig::Bearer { token } => {
                            let resolved = token
                                .resolve()
                                .await
                                .map_err(|e| McpConnectionError::Failed(e.to_string()))?;
                            default_headers.append(
                                http::header::AUTHORIZATION,
                                HeaderValue::from_str(&format!("Bearer {resolved}"))
                                    .map_err(|e| McpConnectionError::Failed(e.to_string()))?,
                            );
                        }
                        AuthConfig::Headers { headers } => {
                            for (name, val) in headers {
                                let resolved = val
                                    .resolve()
                                    .await
                                    .map_err(|e| McpConnectionError::Failed(e.to_string()))?;
                                default_headers.append(
                                    HeaderName::from_str(name)
                                        .map_err(|e| McpConnectionError::Failed(e.to_string()))?,
                                    HeaderValue::from_str(&resolved)
                                        .map_err(|e| McpConnectionError::Failed(e.to_string()))?,
                                );
                            }
                        }
                    }
                }

                let reqwest_client = reqwest::Client::builder()
                    .default_headers(default_headers)
                    .build()
                    .map_err(|e| McpConnectionError::Failed(e.to_string()))?;

                let transport = StreamableHttpClientTransport::with_client(
                    CancellableHttpClient::new(reqwest_client),
                    StreamableHttpClientTransportConfig::with_uri(http_cfg.url.as_str()),
                );
                match init_request.serve(transport).await {
                    Ok(c) => Ok(c),
                    Err(ClientInitializeError::TransportError { error, .. }) => {
                        if let Some(s_err) = error
                            .error
                            .downcast_ref::<StreamableHttpError<reqwest::Error>>()
                            && let StreamableHttpError::AuthRequired(_) = s_err
                        {
                            return Err(McpConnectionError::RequiresAuth);
                        }
                        Err(McpConnectionError::Failed(error.error.to_string()))
                    }
                    Err(e) => Err(McpConnectionError::Failed(format!("{e}"))),
                }
            }
            ServerTransport::Stdio(stdio_cfg) => {
                // Parse the command using shell-style parsing if it contains spaces and no explicit args
                let (cmd, args) = if stdio_cfg.args.is_empty() && stdio_cfg.command.contains(' ') {
                    // Parse the command string using shell-style parsing
                    let parts = shlex::split(&stdio_cfg.command).ok_or_else(|| {
                        McpConnectionError::Failed(format!(
                            "Failed to parse command: {}",
                            stdio_cfg.command
                        ))
                    })?;

                    if parts.is_empty() {
                        return Err(McpConnectionError::Failed("Empty command".to_string()));
                    }

                    (parts[0].clone(), parts[1..].to_vec())
                } else {
                    // Use command and args as-is
                    (stdio_cfg.command.clone(), stdio_cfg.args.clone())
                };

                let transport =
                    TokioChildProcess::new(Command::new(&cmd).configure(|cmd_builder| {
                        cmd_builder.args(&args);
                        if !stdio_cfg.env.is_empty() {
                            cmd_builder.envs(&stdio_cfg.env);
                        }
                    }))
                    .map_err(|e| McpConnectionError::Failed(e.to_string()))?;

                init_request
                    .serve(transport)
                    .await
                    .map_err(|e| McpConnectionError::Failed(format!("{e}")))
            }
        }
    }
}

/// Simplified error types for MCP server connection failures
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpConnectionError {
    /// Server requires authentication
    #[error("Server requires authentication")]
    RequiresAuth,
    /// Connection failed (network error, invalid URL, etc.)
    #[error("Failed to connect: {0}")]
    Failed(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_deserialize_http_server_config() {
        let payload = json!({
            "name": "http",
            "url": "http://localhost:8080/mcp"
        });
        let cfg: ServerConfig = serde_json::from_value(payload).unwrap();
        let http = cfg.http().expect("expected http config");
        assert_eq!(http.url.as_str(), "http://localhost:8080/mcp");
    }

    #[test]
    fn test_deserialize_stdio_server_config() {
        let payload = json!({
            "name": "stdio",
            "command": "node",
            "args": ["./server.js"],
            "env": {
                "NODE_ENV": "development"
            }
        });
        let cfg: ServerConfig = serde_json::from_value(payload).unwrap();
        let stdio = cfg.stdio().expect("expected stdio config");
        assert_eq!(stdio.command, "node");
        assert_eq!(stdio.args, vec!["./server.js"]);
        assert_eq!(
            stdio.env.get("NODE_ENV").map(String::as_str),
            Some("development")
        );
    }

    #[tokio::test]
    async fn matching_cancelled_notification_stops_only_its_sse_stream() {
        let active_requests: Arc<Mutex<HashMap<RequestId, Weak<CancellationToken>>>> =
            Arc::default();
        let request_id = RequestId::Number(77);
        let other_request_id = RequestId::Number(78);
        let request_token = Arc::new(CancellationToken::new());
        let other_request_token = Arc::new(CancellationToken::new());
        {
            let mut requests = active_requests.lock().unwrap();
            requests.insert(request_id.clone(), Arc::downgrade(&request_token));
            requests.insert(
                other_request_id.clone(),
                Arc::downgrade(&other_request_token),
            );
        }

        let mut stream = CancellableHttpClient::cancellable_stream(
            futures::stream::pending().boxed(),
            request_id.clone(),
            Arc::clone(&request_token),
            Arc::clone(&active_requests),
        );
        let notification: ClientJsonRpcMessage = serde_json::from_value(serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": { "requestId": 77, "reason": "request cancelled" }
        }))
        .expect("valid MCP cancellation notification");

        CancellableHttpClient::cancel_notification(&active_requests, &notification);

        assert!(stream.next().await.is_none());
        assert!(request_token.is_cancelled());
        assert!(!other_request_token.is_cancelled());
        assert!(
            active_requests
                .lock()
                .unwrap()
                .contains_key(&other_request_id)
        );
    }
}
