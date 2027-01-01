use super::*;
#[test]
fn pool_and_redact() -> Result<()> {
    let r = json!({"prompt":100,"generated":11,"ttft_s":1,"total_s":2,"cached":0,"limit":1024,"speculation":"mtp-2","mtp":{"accepted":[0,2,2],"proposed":8,"shortlist":true}});
    let log = format!(
        "Metrics {r}\nMetrics {r}\nMetrics {{\"generated\":\"secret\"}}\nInference failed: secret\n"
    );
    let report = summarize(log.as_bytes(), None)?;
    assert_eq!(report["invalid_metrics"], 1);
    assert_eq!(report["groups"][0]["acceptance"], 0.75);
    assert_eq!(report["groups"][0]["decode_tps"], 10.);
    assert!(!report.to_string().contains("secret"));
    Ok(())
}
