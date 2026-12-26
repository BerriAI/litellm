use criterion::{Criterion, criterion_group, criterion_main};
use serde_json::{Value, json};
use std::hint::black_box;

fn agent_request() -> Value {
    let output = format!(
        "{}\nTraceback (most recent call last):\n  File \"app.py\", line 3\nKeyError: 'user_id'\nFAILED tests/test_app.py",
        "collected 412 items ... ok\n".repeat(80)
    );
    let turns = (0..30).flat_map(|turn| {
        [
            json!({"role": "assistant", "content": [{"type": "tool_use", "id": turn.to_string(), "name": "Bash", "input": {"command": "pytest tests/unit -x"}}]}),
            json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": turn.to_string(), "content": output}]}),
        ]
    });
    json!({"messages": std::iter::once(json!({"role": "user", "content": "make the test suite pass"})).chain(turns).collect::<Vec<_>>()})
}

fn bench(c: &mut Criterion) {
    let request = agent_request();
    assert!(serde_json::to_string(&request).unwrap().len() >= 60 * 1024);
    c.bench_function("label_60kb_agent_request", |b| {
        b.iter(|| litellm_lens::label(black_box(&request)))
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
