use super::serial;
use crate::{ExecuteOptions, execute, execute_with_cancellation};
use pctx_registry::PctxRegistry;
use serde_json::json;
use std::{sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;

fn one_second() -> ExecuteOptions {
    ExecuteOptions::new().with_timeout(Duration::from_secs(1))
}

#[tokio::test]
#[serial]
async fn a_busy_loop_is_stopped_and_the_next_run_works() {
    let result = execute("while (true) {}", one_second())
        .await
        .expect("executor should report the timeout as a failed run");
    assert!(!result.success);
    assert!(
        result.stderr.contains("exceeded 1s"),
        "stderr: {}",
        result.stderr
    );

    let next = execute("export default 1 + 1;", ExecuteOptions::new())
        .await
        .expect("the next run should not wait on the stopped one");
    assert_eq!(next.output, Some(json!(2)));
}

#[tokio::test]
#[serial]
async fn a_run_waiting_forever_is_stopped() {
    let code = r"
async function test() {
    await new Promise((r) => setTimeout(r, 600_000));
}
export default await test();
";
    let result = execute(code, one_second())
        .await
        .expect("executor should report the timeout as a failed run");
    assert!(!result.success);
    assert!(
        result.stderr.contains("exceeded 1s"),
        "stderr: {}",
        result.stderr
    );
}

#[tokio::test]
#[serial]
async fn without_timeout_clears_an_explicit_deadline() {
    let code = r"
async function test() {
    await new Promise((r) => setTimeout(r, 25));
    return 42;
}
export default await test();
";
    let result = execute(
        code,
        ExecuteOptions::new()
            .with_timeout(Duration::from_millis(1))
            .without_timeout(),
    )
    .await
    .expect("executor should run after the explicit deadline is disabled");

    assert!(result.success, "stderr: {}", result.stderr);
    assert_eq!(result.output, Some(json!(42)));
}

#[tokio::test]
#[serial]
async fn a_busy_loop_without_a_deadline_stops_on_request_cancellation() {
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let registry = PctxRegistry::default();
    registry
        .add_callback(
            "test__begin",
            Arc::new(move |_| {
                let started_tx = started_tx.clone();
                Box::pin(async move {
                    started_tx.send(()).expect("signal script start");
                    Ok(json!(true))
                })
            }),
        )
        .expect("register the start callback");
    let cancellation = CancellationToken::new();
    let cancel_from_thread = cancellation.clone();
    let canceller = std::thread::spawn(move || {
        if started_rx.recv_timeout(Duration::from_secs(5)).is_ok() {
            std::thread::sleep(Duration::from_millis(50));
        }
        cancel_from_thread.cancel();
    });

    let result = execute_with_cancellation(
        r#"
async function run() {
    await invokeInternal({ name: "test__begin" });
    while (true) {}
}
export default await run();
"#,
        ExecuteOptions::new()
            .with_registry(registry)
            .without_timeout(),
        cancellation,
    )
    .await
    .expect("cancellation should stop the running script cleanly");
    canceller.join().expect("cancellation thread should finish");

    assert!(!result.success);
    assert!(
        result.stderr.contains("cancelled"),
        "stderr: {}",
        result.stderr
    );
    let next = execute("export default 6 * 7;", ExecuteOptions::new())
        .await
        .expect("another execution should work after cancellation");
    assert_eq!(next.output, Some(json!(42)));
}

#[tokio::test]
#[serial]
async fn dropping_an_execute_future_cancels_its_worker() {
    let registry = PctxRegistry::default();
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let started_tx = Arc::new(std::sync::Mutex::new(Some(started_tx)));
    registry
        .add_callback(
            "test__start_drop",
            Arc::new(move |_| {
                let started_tx = started_tx
                    .lock()
                    .expect("started lock")
                    .take()
                    .expect("start callback called once");
                Box::pin(async move {
                    let _ = started_tx.send(());
                    Ok(json!(true))
                })
            }),
        )
        .expect("register start callback");

    let execution = tokio::spawn(async move {
        execute_with_cancellation(
            r#"
async function run() {
    await invokeInternal({ name: "test__start_drop" });
    while (true) {}
}
export default await run();
"#,
            ExecuteOptions::new()
                .with_registry(registry)
                .without_timeout(),
            CancellationToken::new(),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(10), started_rx)
        .await
        .expect("execution should reach the callback")
        .expect("callback should signal start");

    execution.abort();
    assert!(
        execution
            .await
            .expect_err("caller task should be aborted")
            .is_cancelled()
    );

    let next = tokio::time::timeout(
        Duration::from_secs(10),
        execute("export default 6 * 7;", ExecuteOptions::new()),
    )
    .await
    .expect("next execution should not wait behind the cancelled worker")
    .expect("next execution should return a result");
    assert_eq!(next.output, Some(json!(42)));
}
