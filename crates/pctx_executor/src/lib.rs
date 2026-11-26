use deno_core::JsRuntime;
use deno_core::ModuleCodeString;
use deno_core::RuntimeOptions;
use deno_core::anyhow;
use deno_core::error::CoreError;
use futures::future::poll_fn;
use pctx_registry::PctxRegistry;
use pctx_type_check_runtime::init_v8_platform;
pub use pctx_type_check_runtime::{CheckResult, Diagnostic, is_relevant_error};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock, mpsc};
use std::{
    future::Future,
    rc::Rc,
    task::{Context, Poll, Wake, Waker},
    time::{Duration, Instant, SystemTime},
};
use thiserror::Error;
use tokio::runtime::Handle;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tracing::{Span, debug, warn};

pub mod events;

struct ExecutionRequest {
    code: String,
    options: ExecuteOptions,
    cancellation_token: CancellationToken,
    span: Span,
    reply: oneshot::Sender<Result<ExecuteResult>>,
}

/// V8 initializes on this thread, which owns creation of each execution thread.
static EXECUTION_DISPATCHER: OnceLock<std::result::Result<mpsc::Sender<ExecutionRequest>, String>> =
    OnceLock::new();

fn execution_dispatcher() -> Result<&'static mpsc::Sender<ExecutionRequest>> {
    EXECUTION_DISPATCHER
        .get_or_init(|| {
            let (request_tx, request_rx) = mpsc::channel::<ExecutionRequest>();
            let (initialized_tx, initialized_rx) = mpsc::sync_channel(0);
            std::thread::Builder::new()
                .name("pctx-v8-dispatcher".to_string())
                .spawn(move || {
                    init_v8_platform();
                    let _ = initialized_tx.send(());
                    while let Ok(request) = request_rx.recv() {
                        let spawn_result = std::thread::Builder::new()
                            .name("pctx-v8-execution".to_string())
                            .spawn(move || {
                                let ExecutionRequest {
                                    code,
                                    options,
                                    cancellation_token,
                                    span,
                                    reply,
                                } = request;
                                let _span = span.enter();
                                let result = match tokio::runtime::Builder::new_current_thread()
                                    .enable_all()
                                    .build()
                                {
                                    Ok(runtime) => runtime.block_on(execute_inner(
                                        &code,
                                        options,
                                        Some(cancellation_token),
                                    )),
                                    Err(error) => Err(DenoExecutorError::InternalError(format!(
                                        "Failed to start execution runtime: {error}"
                                    ))),
                                };
                                let _ = reply.send(result);
                            });
                        if let Err(error) = spawn_result {
                            tracing::error!(%error, "Failed to start V8 execution thread");
                        }
                    }
                })
                .map_err(|error| format!("Failed to start V8 dispatcher: {error}"))?;
            initialized_rx
                .recv()
                .map_err(|_| "V8 dispatcher exited during initialization".to_string())?;
            Ok(request_tx)
        })
        .as_ref()
        .map_err(|error| DenoExecutorError::InternalError(error.clone()))
}

/// Synchronous serialization for V8 entry points and runtime destruction.
///
/// Unlike `V8_MUTEX`, this lock is also available to `Drop` paths, where async
/// mutex acquisition is not possible.
static V8_ACCESS: StdMutex<()> = StdMutex::new(());

fn lock_v8_access() -> std::sync::MutexGuard<'static, ()> {
    V8_ACCESS.lock().unwrap_or_else(|error| error.into_inner())
}

struct ThreadUnparker(std::thread::Thread);

impl Wake for ThreadUnparker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

struct WatchdogStop {
    stopped: Arc<AtomicBool>,
    thread: Arc<StdMutex<Option<std::thread::Thread>>>,
}

impl WatchdogStop {
    fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        if let Some(thread) = self
            .thread
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .as_ref()
        {
            thread.unpark();
        }
    }
}

impl Drop for WatchdogStop {
    fn drop(&mut self) {
        self.stop();
    }
}

struct SerializedJsRuntime(Option<JsRuntime>);

impl SerializedJsRuntime {
    fn new(runtime: JsRuntime) -> Self {
        Self(Some(runtime))
    }

    fn get_mut(&mut self) -> &mut JsRuntime {
        self.0.as_mut().expect("runtime already dropped")
    }

    fn drop_under_guard(&mut self) {
        drop(self.0.take());
    }
}

impl Drop for SerializedJsRuntime {
    fn drop(&mut self) {
        if self.0.is_some() {
            let _guard = lock_v8_access();
            self.drop_under_guard();
        }
    }
}

struct CancelExecutionOnDrop {
    token: CancellationToken,
    armed: bool,
}

impl Drop for CancelExecutionOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.token.cancel();
        }
    }
}

pub type Result<T> = std::result::Result<T, DenoExecutorError>;

/// How long a script may run before it is stopped.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);
const NO_TIMEOUT: Duration = Duration::MAX;

#[derive(Clone)]
pub struct ExecuteOptions {
    pub registry: PctxRegistry,
    pub timeout: Duration,
}

impl Default for ExecuteOptions {
    fn default() -> Self {
        Self {
            registry: PctxRegistry::default(),
            timeout: DEFAULT_TIMEOUT,
        }
    }
}

impl std::fmt::Debug for ExecuteOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExecuteOptions")
            .field("registry", &self.registry.ids())
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl ExecuteOptions {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the unified local registry
    ///
    /// This registry contains all local tool callbacks, and mcp server actions
    #[must_use]
    pub fn with_registry(mut self, registry: PctxRegistry) -> Self {
        self.registry = registry;
        self
    }

    /// Stop the script after `timeout` (default [`DEFAULT_TIMEOUT`]).
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Do not stop execution based on elapsed wall-clock time.
    ///
    /// Use [`execute_with_cancellation`] to also stop when the owning request is cancelled.
    #[must_use]
    pub fn without_timeout(mut self) -> Self {
        self.timeout = NO_TIMEOUT;
        self
    }
}

#[derive(Clone, Debug)]
pub struct ExecuteResult {
    pub success: bool,

    /// Type checking diagnostics (if any)
    pub diagnostics: Vec<Diagnostic>,

    /// Runtime error information (if execution failed)
    pub runtime_error: Option<ExecutionError>,

    /// The default export value from the module (if any)
    pub output: Option<serde_json::Value>,

    /// Standard output from execution
    pub stdout: String,

    /// Standard error from execution
    pub stderr: String,

    pub registry: PctxRegistry,

    /// Full trace of this execution flow.
    pub trace: events::ExecutionTrace,
}

#[derive(Debug, Error)]
pub enum DenoExecutorError {
    #[error("Execution cancelled")]
    Cancelled,

    #[error("Internal check error: {0}")]
    InternalError(String),

    #[error("Parse error: {0}")]
    ParseError(String),

    #[error("Type check error: {0}")]
    TypeCheckError(#[from] pctx_type_check_runtime::TypeCheckError),
}

/// Execute TypeScript code with type checking and runtime execution
///
/// This function combines type checking and execution:
/// 1. First runs TypeScript type checking via `run_type_check()`
/// 2. If type checking passes, executes transpiled code with Deno runtime
/// 3. Returns unified result with diagnostics and runtime output
///
/// # Arguments
/// * `code` - The TypeScript code to check and execute
/// * `options` - Execution options (registry with local tools and MCP server actions)
///
/// # Returns
/// * `Ok(ExecuteResult)` - Contains type diagnostics, runtime errors, stdout/stderr, and default export value
///
/// # Errors
/// * Returns `Err` only if internal tooling fails (e.g. type check infrastructure); type errors
///   and runtime errors are captured in the returned `ExecuteResult`
///
/// # Example
/// ```rust,no_run
/// use pctx_executor::{execute, ExecuteOptions};
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let result = execute("const x = 1 + 1; export default x;", ExecuteOptions::new()).await?;
/// assert_eq!(result.output, Some(serde_json::json!(2)));
/// # Ok(())
/// # }
/// ```
pub async fn execute(code: &str, options: ExecuteOptions) -> Result<ExecuteResult> {
    dispatch_execution(code, options, None).await
}

/// Execute code with a request cancellation signal and the supplied execution options.
///
/// This is the cancellable counterpart of [`execute`].
pub async fn execute_with_cancellation(
    code: &str,
    options: ExecuteOptions,
    cancellation_token: CancellationToken,
) -> Result<ExecuteResult> {
    dispatch_execution(code, options, Some(cancellation_token)).await
}

async fn dispatch_execution(
    code: &str,
    options: ExecuteOptions,
    cancellation_token: Option<CancellationToken>,
) -> Result<ExecuteResult> {
    Handle::try_current().map_err(|error| {
        DenoExecutorError::InternalError(format!("No Tokio runtime is active: {error}"))
    })?;
    let cancellation_token =
        cancellation_token.map_or_else(CancellationToken::new, |token| token.child_token());
    let mut cancel_on_drop = CancelExecutionOnDrop {
        token: cancellation_token.clone(),
        armed: true,
    };
    let registry = options
        .registry
        .clone()
        .with_cancellation_token(cancellation_token.clone());
    let options = options.with_registry(registry);
    let (reply, result) = oneshot::channel();
    execution_dispatcher()?
        .send(ExecutionRequest {
            code: code.to_string(),
            options,
            cancellation_token,
            span: Span::current(),
            reply,
        })
        .map_err(|_| DenoExecutorError::InternalError("V8 dispatcher exited".to_string()))?;
    let result = result.await.map_err(|_| {
        DenoExecutorError::InternalError("V8 execution thread exited unexpectedly".to_string())
    })?;
    cancel_on_drop.armed = false;
    result
}

async fn execute_inner(
    code: &str,
    options: ExecuteOptions,
    cancellation_token: Option<CancellationToken>,
) -> Result<ExecuteResult> {
    debug!(
        code_length = code.len(),
        "Code submitted for typecheck & execution"
    );

    let started_at = SystemTime::now();
    if cancellation_token
        .as_ref()
        .is_some_and(CancellationToken::is_cancelled)
    {
        return Err(DenoExecutorError::Cancelled);
    }

    let typecheck_started_at = SystemTime::now();
    let check_result = {
        let _active_v8 = lock_v8_access();
        run_type_check(code, options.registry.clone())?
    };
    let typecheck_ended_at = SystemTime::now();

    if cancellation_token
        .as_ref()
        .is_some_and(CancellationToken::is_cancelled)
    {
        return Err(DenoExecutorError::Cancelled);
    }

    // Check if we have diagnostics
    if !check_result.diagnostics.is_empty() {
        // Format diagnostics as rich stderr output
        let stderr = format_diagnostics(&check_result.diagnostics);

        warn!(
            runtime = "type_check",
            diagnostic = %stderr,
            diagnostic_count = check_result.diagnostics.len(),
            "Type check failed with diagnostics"
        );

        let events = vec![events::ExecutionEvent::TypeCheck(events::TypeCheckEvent {
            started_at: typecheck_started_at,
            ended_at: typecheck_ended_at,
            outcome: events::TypecheckOutcome::Failed {
                diagnostics: check_result.diagnostics.clone(),
            },
        })];

        return Ok(ExecuteResult {
            success: false,
            diagnostics: check_result.diagnostics,
            runtime_error: None,
            output: None,
            stdout: String::new(),
            stderr,
            trace: events::ExecutionTrace {
                code: code.to_string(),
                started_at,
                ended_at: SystemTime::now(),
                events,
            },
            registry: options.registry,
        });
    }

    debug!(runtime = "type_check", "Type check passed");

    let exec_result = execute_code(code, options, cancellation_token)
        .await
        .map_err(|e| DenoExecutorError::InternalError(e.to_string()))?;

    let stderr = if let Some(ref err) = exec_result.error {
        err.message.clone()
    } else {
        String::new()
    };

    let ended_at = SystemTime::now();

    let mut events = vec![events::ExecutionEvent::TypeCheck(events::TypeCheckEvent {
        started_at: typecheck_started_at,
        ended_at: typecheck_ended_at,
        outcome: events::TypecheckOutcome::Passed,
    })];
    for registry_event in exec_result.registry.trace().events() {
        events.push(match registry_event {
            events::RegistryEvent::McpToolCall(e) => events::ExecutionEvent::McpToolCall(e),
            events::RegistryEvent::CallbackInvocation(e) => {
                events::ExecutionEvent::CallbackInvocation(e)
            }
        });
    }
    events.sort_by_key(|e| e.started_at());

    Ok(ExecuteResult {
        success: exec_result.success,
        diagnostics: Vec::new(), // No type-check diagnostics if we reach execution
        runtime_error: exec_result.error,
        output: exec_result.output,
        stdout: exec_result.stdout,
        stderr: if exec_result.stderr.is_empty() {
            stderr
        } else {
            exec_result.stderr
        },
        trace: events::ExecutionTrace {
            code: code.to_string(),
            started_at,
            ended_at,
            events,
        },
        registry: exec_result.registry,
    })
}

async fn poll_v8_future<F: Future>(future: F) -> F::Output {
    let mut future = Some(Box::pin(future));
    poll_fn(|cx| {
        let _active_v8 = lock_v8_access();
        let result = future
            .as_mut()
            .expect("V8 future already completed")
            .as_mut()
            .poll(cx);
        match result {
            Poll::Ready(result) => {
                drop(future.take());
                Poll::Ready(result)
            }
            Poll::Pending => Poll::Pending,
        }
    })
    .await
}

#[tracing::instrument(skip(code), fields(runtime = "type_check", code_length = code.len()))]
fn run_type_check(code: &str, registry: PctxRegistry) -> Result<CheckResult> {
    let runtime_options = RuntimeOptions {
        module_loader: Some(Rc::new(deno_core::NoopModuleLoader)),
        startup_snapshot: Some(pctx_code_execution_runtime::RUNTIME_SNAPSHOT),
        extensions: vec![
            pctx_code_execution_runtime::pctx_runtime_snapshot::init(registry),
            pctx_type_check_runtime::type_check_extension(),
        ],
        ..Default::default()
    };
    let mut check_result =
        pctx_type_check_runtime::type_check_with_runtime_options(code, runtime_options)?;

    if !check_result.success && !check_result.diagnostics.is_empty() {
        // filter for only relevant diagnostics
        check_result.diagnostics = check_result
            .diagnostics
            .into_iter()
            .filter(is_relevant_error)
            .collect();
    }

    Ok(check_result)
}

/// Format diagnostics as rich stderr output with line numbers, columns, and error codes
fn format_diagnostics(diagnostics: &[Diagnostic]) -> String {
    diagnostics
        .iter()
        .map(|d| {
            let mut parts = Vec::new();

            // Add position if available
            if let Some(line) = d.line {
                if let Some(col) = d.column {
                    parts.push(format!("Line {line}, Column {col}"));
                } else {
                    parts.push(format!("Line {line}"));
                }
            }

            if let Some(code) = d.code {
                parts.push(format!("TS{code}"));
            }

            // Clean the message by removing internal file paths
            // The type checker uses "file:///check.ts" as an internal detail
            let cleaned_message = d
                .message
                .replace("file:///check.ts:", "")
                .trim()
                .to_string();

            // Build the formatted error
            if parts.is_empty() {
                cleaned_message
            } else {
                format!("{}: {}", parts.join(", "), cleaned_message)
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionError {
    pub message: String,
    pub stack: Option<String>,
}

/// Internal execution result used by `execute_code`
#[derive(Debug, Clone)]
struct InternalExecuteResult {
    pub success: bool,
    pub output: Option<serde_json::Value>,
    pub error: Option<ExecutionError>,
    pub stdout: String,
    pub stderr: String,
    pub registry: PctxRegistry,
}

/// Execute TypeScript/JavaScript code with `pctx_runtime`
///
/// This function executes code in an isolated Deno runtime with MCP client functionality built-in.
/// The runtime is loaded from a pre-compiled snapshot for faster startup.
///
/// # Arguments
/// * `code` - The TypeScript/JavaScript code to execute
/// * `allowed_hosts` - Optional list of hosts that network requests are allowed to access
/// * `mcp_configs` - Optional list of MCP server configurations to pre-register
/// * `local_tools` - Optional list of local tool definitions to pre-register
///
/// # Returns
/// * `Ok(ExecuteResult)` - Contains execution result or error information
///
/// # Errors
/// * Returns error only if internal Deno runtime initialization fails
#[tracing::instrument(
    skip(code, options),
    fields(runtime = "execution", code_length = code.len())
)]
async fn execute_code(
    code: &str,
    options: ExecuteOptions,
    cancellation_token: Option<CancellationToken>,
) -> anyhow::Result<InternalExecuteResult> {
    debug!("Starting code execution");

    // Transpile TypeScript to JavaScript
    let js_code = match pctx_deno_transpiler::transpile(code, None) {
        Ok(js) => {
            debug!(
                runtime = "execution",
                transpiled_code_length = js.len(),
                "Code transpiled successfully"
            );
            js
        }
        Err(e) => {
            warn!(runtime = "execution", error = %e, "Transpilation failed");
            return Ok(InternalExecuteResult {
                success: false,
                output: None,
                error: Some(ExecutionError {
                    message: format!("Transpilation failed: {e}"),
                    stack: None,
                }),
                stdout: String::new(),
                stderr: String::new(),
                registry: options.registry,
            });
        }
    };

    // Build extensions list
    let extensions = vec![
        pctx_code_execution_runtime::pctx_runtime_snapshot::init(options.registry.clone()),
        pctx_type_check_runtime::type_check_extension(),
    ];

    // Create JsRuntime from `pctx_runtime` snapshot and extension
    // The snapshot contains the ESM code pre-compiled, and init() registers both ops and ESM
    // Deno handles the deduplication when loading from snapshot
    //
    // User code is passed in directly and the runtime's own modules come from the snapshot,
    // so nothing needs a module loader. `NoopModuleLoader` rejects every `import()`; a
    // filesystem loader would let sandboxed code read arbitrary files from the host.
    let mut js_runtime = SerializedJsRuntime::new({
        let _active_v8 = lock_v8_access();
        JsRuntime::new(RuntimeOptions {
            module_loader: Some(Rc::new(deno_core::NoopModuleLoader)),
            startup_snapshot: Some(pctx_code_execution_runtime::RUNTIME_SNAPSHOT),
            extensions,
            ..Default::default()
        })
    });

    // Create the main module specifier
    let main_module = deno_core::resolve_url("file:///execute.js")?;

    // Load and evaluate the transpiled code as a module
    debug!(main_module =? main_module, "Loading module into runtime");
    let load_future = {
        let _active_v8 = lock_v8_access();
        js_runtime
            .get_mut()
            .load_side_es_module_from_code(&main_module, ModuleCodeString::from(js_code))
    };
    let mod_id = match poll_v8_future(load_future).await {
        Ok(id) => {
            debug!(module_id = id, "Module loaded successfully");
            id
        }
        Err(e) => {
            warn!(error = %e, "Failed to load module");
            return Ok(InternalExecuteResult {
                success: false,
                output: None,
                error: Some(ExecutionError {
                    message: e.to_string(),
                    stack: None,
                }),
                stdout: String::new(),
                stderr: String::new(),
                registry: options.registry,
            });
        }
    };

    // A watchdog runs outside the executor thread so cancellation can interrupt
    // synchronous JavaScript that never yields. Polling the token here only sets
    // the cancellation signal; it does not impose an elapsed-time limit.
    let timeout = (options.timeout != NO_TIMEOUT).then_some(options.timeout);
    let isolate = {
        let _active_v8 = lock_v8_access();
        js_runtime.get_mut().v8_isolate().thread_safe_handle()
    };
    let terminated = Arc::new(AtomicBool::new(false));
    let (watchdog_stop, watchdog) = if timeout.is_some() || cancellation_token.is_some() {
        let stopped = Arc::new(AtomicBool::new(false));
        let watcher_thread = Arc::new(StdMutex::new(None));
        let stopped_for_thread = stopped.clone();
        let thread_for_thread = watcher_thread.clone();
        let terminated = terminated.clone();
        let cancellation_token = cancellation_token.clone();
        let watchdog_isolate = isolate.clone();
        let deadline = timeout.and_then(|duration| Instant::now().checked_add(duration));
        let watchdog = std::thread::spawn(move || {
            let current_thread = std::thread::current();
            *thread_for_thread
                .lock()
                .unwrap_or_else(|error| error.into_inner()) = Some(current_thread.clone());
            let waker = Waker::from(Arc::new(ThreadUnparker(current_thread.clone())));
            let mut context = Context::from_waker(&waker);
            let mut cancellation_future =
                cancellation_token.map(|token| Box::pin(token.cancelled_owned()));
            loop {
                if stopped_for_thread.load(Ordering::SeqCst) {
                    break;
                }
                let cancelled = cancellation_future.as_mut().is_some_and(|future| {
                    matches!(future.as_mut().poll(&mut context), Poll::Ready(()))
                });
                let timed_out = deadline.is_some_and(|deadline| Instant::now() >= deadline);
                if cancelled || timed_out {
                    terminated.store(true, Ordering::SeqCst);
                    watchdog_isolate.terminate_execution();
                    break;
                }
                match deadline {
                    Some(deadline) => std::thread::park_timeout(
                        deadline.saturating_duration_since(Instant::now()),
                    ),
                    None => std::thread::park(),
                }
            }
        });
        (
            Some(WatchdogStop {
                stopped,
                thread: watcher_thread,
            }),
            Some(watchdog),
        )
    } else {
        (None, None)
    };

    // Evaluate the module
    debug!("Evaluating module");
    let eval_future = {
        let _active_v8 = lock_v8_access();
        js_runtime.get_mut().mod_evaluate(mod_id)
    };

    // Run the event loop to completion
    debug!("Running event loop");
    let event_loop_future = {
        let _active_v8 = lock_v8_access();
        js_runtime
            .get_mut()
            .run_event_loop(deno_core::PollEventLoopOptions {
                wait_for_inspector: false,
            })
    };

    // Each execution owns its OS thread; serialize only active V8 access so an
    // isolate awaiting MCP I/O does not block another execution.
    let mut joined_future = Box::pin(async { futures::join!(eval_future, event_loop_future) });
    let mut execution_future = Box::pin(poll_fn(|cx| {
        let _active_v8 = lock_v8_access();
        joined_future.as_mut().poll(cx)
    }));

    let cancellation = async {
        match cancellation_token.as_ref() {
            Some(token) => token.cancelled().await,
            None => std::future::pending().await,
        }
    };
    let timeout_future = async {
        match timeout {
            Some(timeout) => tokio::time::sleep(timeout).await,
            None => std::future::pending().await,
        }
    };
    tokio::pin!(cancellation);
    tokio::pin!(timeout_future);

    enum ExecutionOutcome {
        Completed(
            (
                std::result::Result<(), CoreError>,
                std::result::Result<(), CoreError>,
            ),
        ),
        Cancelled,
        TimedOut,
    }
    let outcome = tokio::select! {
        biased;
        result = &mut execution_future => ExecutionOutcome::Completed(result),
        _ = &mut cancellation => ExecutionOutcome::Cancelled,
        _ = &mut timeout_future => ExecutionOutcome::TimedOut,
    };

    let stop_reason = match &outcome {
        ExecutionOutcome::Cancelled => Some("Execution cancelled and was stopped".to_string()),
        ExecutionOutcome::TimedOut => Some(format!(
            "Execution exceeded {}s and was stopped",
            timeout
                .expect("timeout branch requires a timeout")
                .as_secs()
        )),
        ExecutionOutcome::Completed(_) if terminated.load(Ordering::SeqCst) => {
            if cancellation_token
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
            {
                Some("Execution cancelled and was stopped".to_string())
            } else {
                Some(format!(
                    "Execution exceeded {}s and was stopped",
                    timeout.unwrap_or_default().as_secs()
                ))
            }
        }
        ExecutionOutcome::Completed(_) => None,
    };

    if stop_reason.is_some() {
        terminated.store(true, Ordering::SeqCst);
        isolate.terminate_execution();
    }
    if let Some(watchdog_stop) = &watchdog_stop {
        watchdog_stop.stop();
    }
    if let Some(watchdog) = watchdog {
        let _ = watchdog.join();
    }

    // Drop V8 futures while serialized, then forward any active MCP cancellations.
    let active_guard = lock_v8_access();
    drop(execution_future);
    drop(joined_future);
    drop(active_guard);
    if let Some(message) = stop_reason {
        options.registry.cancel_pending_mcp_requests().await;
        let active_guard = lock_v8_access();
        js_runtime.drop_under_guard();
        drop(active_guard);
        return Ok(InternalExecuteResult {
            success: false,
            output: None,
            error: Some(ExecutionError {
                message,
                stack: None,
            }),
            stdout: String::new(),
            stderr: String::new(),
            registry: options.registry,
        });
    }

    let ExecutionOutcome::Completed((eval_result, event_loop_result)) = outcome else {
        unreachable!("stopped execution returned above")
    };
    debug!("Eval and event loop futures resolved");

    let active_guard = lock_v8_access();
    let result = process_execution_results(
        js_runtime.get_mut(),
        mod_id,
        eval_result.err(),
        event_loop_result.err(),
        options.registry,
    );
    js_runtime.drop_under_guard();
    drop(active_guard);
    Ok(result?)
}

#[tracing::instrument(skip_all)]
fn process_execution_results(
    js_runtime: &mut JsRuntime,
    mod_id: usize,
    eval_err: Option<CoreError>,
    event_loop_err: Option<CoreError>,
    registry: PctxRegistry,
) -> anyhow::Result<InternalExecuteResult> {
    // Check for errors from either future
    let (success, error) = match (eval_err, event_loop_err) {
        (None, None) => {
            debug!("Code executed successfully");
            (true, None)
        }
        (Some(e), _) | (_, Some(e)) => {
            warn!( error = %e, "Code execution failed");
            (
                false,
                Some(ExecutionError {
                    message: e.to_string(),
                    stack: None,
                }),
            )
        }
    };

    // Get console output (even if there was an error)
    let capture_script = r"
        ({
            stdout: globalThis.__stdout || [],
            stderr: globalThis.__stderr || []
        })
    ";

    // Execute the capture script to get the console output
    let console_global = js_runtime
        .execute_script("<capture_output>", capture_script)
        .ok();

    // Get module namespace
    let module_namespace = if success {
        js_runtime.get_module_namespace(mod_id).ok()
    } else {
        None
    };

    // Extract console output and module exports using scope
    deno_core::scope!(scope, js_runtime);

    let console_output = console_global.and_then(|global| {
        let local = deno_core::v8::Local::new(scope, global);
        deno_core::serde_v8::from_v8::<serde_json::Value>(scope, local).ok()
    });

    let stdout_str = console_output
        .as_ref()
        .and_then(|v| v["stdout"].as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();

    let stderr_str = console_output
        .as_ref()
        .and_then(|v| v["stderr"].as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();

    // Extract default export from module namespace
    let output: Option<serde_json::Value> = module_namespace.and_then(|module_namespace| {
        let namespace = deno_core::v8::Local::new(scope, module_namespace);
        let default_key = deno_core::v8::String::new(scope, "default")?;

        namespace
            .get(scope, default_key.into())
            .and_then(|default_value| {
                // Skip undefined (no default export)
                if default_value.is_undefined() {
                    return None;
                }

                // Handle Promise
                if default_value.is_promise() {
                    let promise = default_value.cast::<deno_core::v8::Promise>();
                    if promise.state() == deno_core::v8::PromiseState::Fulfilled {
                        let result = promise.result(scope);
                        return deno_core::serde_v8::from_v8(scope, result).ok();
                    }
                    return None;
                }

                deno_core::serde_v8::from_v8(scope, default_value).ok()
            })
    });

    Ok(InternalExecuteResult {
        success,
        output,
        error,
        stdout: stdout_str,
        stderr: stderr_str,
        registry,
    })
}

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests;
