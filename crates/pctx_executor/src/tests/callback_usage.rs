use std::sync::Arc;

use pctx_code_execution_runtime::PctxRegistry;
use serde::Deserialize;
use serde_json::json;

use super::serial;
use crate::{ExecuteOptions, execute};

#[serial]
#[tokio::test]
async fn test_execute_with_callbacks() {
    let registry = PctxRegistry::default();
    registry
        .add_callback(
            "my_math.add",
            Arc::new(move |args: Option<serde_json::Value>| {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct AddArgs {
                        a: isize,
                        b: isize,
                    }

                    let args = args.ok_or_else(|| "Missing arguments".to_string())?;
                    let parsed: AddArgs =
                        serde_json::from_value(args).map_err(|e| format!("Invalid args: {e}"))?;

                    Ok(json!(parsed.a + parsed.b))
                })
            }),
        )
        .expect("callback registration should succeed");

    let code = r#"
async function test() {
    try {
        const val = await invokeInternal({ name: "my_math.add", arguments: { a: 12, b: 4 } });
        return { error: false, value: val };
    } catch (e) {
        return { error: true, message: e instanceof Error ? e.message : String(e) };
    }
}

export default await test();
"#;

    let result = execute(code, ExecuteOptions::new().with_registry(registry))
        .await
        .expect("execution should succeed");

    assert_eq!(result.output, Some(json!({"error": false, "value": 16})));
    assert!(
        result.success,
        "Code with callbacks should execute successfully"
    );
    assert!(
        result.runtime_error.is_none(),
        "Should have no runtime errors"
    );
    assert!(result.diagnostics.is_empty(), "Should have no type errors");
}

#[serial]
#[tokio::test]
async fn test_execute_with_async_callbacks() {
    let registry = PctxRegistry::default();
    registry
        .add_callback(
            "my_async__wait",
            Arc::new(move |args: Option<serde_json::Value>| {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct WaitArgs {
                        ms: u64,
                    }

                    let args = args.ok_or_else(|| "Missing arguments".to_string())?;
                    let parsed: WaitArgs =
                        serde_json::from_value(args).map_err(|e| format!("Invalid args: {e}"))?;
                    tokio::time::sleep(tokio::time::Duration::from_millis(parsed.ms)).await;

                    Ok(json!(format!("Waited for {}ms", parsed.ms)))
                })
            }),
        )
        .expect("callback registration should succeed");

    let code = r#"
async function test() {
    try {
        const val = await invokeInternal({ name: "my_async__wait", arguments: { ms: 50 } });
        return { error: false, value: val };
    } catch (e) {
        return { error: true, message: e instanceof Error ? e.message : String(e) };
    }
}

export default await test();
"#;

    let result = execute(code, ExecuteOptions::new().with_registry(registry))
        .await
        .expect("execution should succeed");

    assert_eq!(
        result.output,
        Some(json!({"error": false, "value": "Waited for 50ms"}))
    );
    assert!(
        result.success,
        "Code with callbacks should execute successfully"
    );
    assert!(
        result.runtime_error.is_none(),
        "Should have no runtime errors"
    );
    assert!(result.diagnostics.is_empty(), "Should have no type errors");
}

#[serial]
#[tokio::test]
async fn an_execution_waiting_on_a_tool_does_not_block_an_independent_execution() {
    use std::sync::Mutex as StdMutex;
    use std::time::Duration;

    let registry = PctxRegistry::default();
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    let started_tx = Arc::new(StdMutex::new(Some(started_tx)));
    let release_rx = Arc::new(StdMutex::new(Some(release_rx)));
    registry
        .add_callback(
            "overlap__wait",
            Arc::new(move |_| {
                let started = started_tx
                    .lock()
                    .expect("started lock")
                    .take()
                    .expect("wait tool called once");
                let release = release_rx
                    .lock()
                    .expect("release lock")
                    .take()
                    .expect("wait tool called once");
                Box::pin(async move {
                    let _ = started.send(());
                    release.await.map_err(|error| error.to_string())?;
                    Ok(json!("released"))
                })
            }),
        )
        .expect("register the wait callback");
    registry
        .add_callback(
            "overlap__quick",
            Arc::new(move |_| Box::pin(async { Ok(json!("pong")) })),
        )
        .expect("register the quick callback");

    let waiting_registry = registry.clone();
    let waiting = tokio::spawn(async move {
        execute(
            r#"export default await invokeInternal({ name: "overlap__wait" });"#,
            ExecuteOptions::new()
                .with_registry(waiting_registry)
                .without_timeout(),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(10), started_rx)
        .await
        .expect("the waiting execution should reach its tool")
        .expect("the wait callback should signal start");

    let quick = tokio::time::timeout(
        Duration::from_secs(10),
        execute(
            r#"export default await invokeInternal({ name: "overlap__quick" });"#,
            ExecuteOptions::new().with_registry(registry),
        ),
    )
    .await
    .expect("the independent execution should finish while the first tool waits")
    .expect("the independent execution should return a result");
    assert!(quick.success, "stderr: {}", quick.stderr);
    assert_eq!(quick.output, Some(json!("pong")));

    release_tx.send(()).expect("release the pending tool");
    let waiting = waiting
        .await
        .expect("the waiting execution task should finish")
        .expect("the waiting execution should return a result");
    assert!(waiting.success, "stderr: {}", waiting.stderr);
    assert_eq!(waiting.output, Some(json!("released")));
}
