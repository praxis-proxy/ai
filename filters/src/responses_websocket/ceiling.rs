// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Conservative limits for independent text turns with byte-level tokenizers.
//! The provider must enforce `max_output_tokens` including hidden reasoning.

use anyhow::{Context as _, Result, ensure};
use serde_json::Value;

use super::{metering::Usage, response::Event};

/// The aggregate reservation includes prompt framing and generated tokens.
pub(super) struct Ceiling {
    /// Maximum accepted provider usage.
    total: u32,
    /// Maximum output, sent on the provider wire.
    pub output: u32,
    /// Running byte count. A byte-level tokenizer cannot emit more tokens
    /// than UTF-8 bytes for ordinary text.
    streamed: u32,
}

impl Ceiling {
    /// Reject without consuming an operation key when no output can fit.
    pub fn new(total: u32, framing: u32, input: &str) -> Option<Self> {
        let output = total
            .checked_sub(framing)?
            .checked_sub(u32::try_from(input.len()).ok()?)?;
        (output > 0).then_some(Self {
            total,
            output,
            streamed: 0,
        })
    }

    /// Check each correlated event before forwarding. Final snapshots repeat
    /// streamed text, so validate them independently instead of double counting.
    pub fn check(&mut self, event: &Value, kind: &Event) -> Result<()> {
        if *kind == Event::Delta {
            let delta = event["delta"].as_str().context("missing text")?;
            self.streamed = self
                .streamed
                .checked_add(u32::try_from(delta.len())?)
                .context("output overflow")?;
            ensure!(self.streamed <= self.output, "stream limit");
        }
        if let Some(raw) = event.pointer("/response/usage").filter(|v| !v.is_null()) {
            self.usage(raw)?;
        }
        let mut remaining = self.output;
        check_snapshot(event, &mut remaining)?;
        Ok(())
    }

    /// Reconsider only an already correlated terminal that was blocked by
    /// the delivery check. A long UTF-8 snapshot may fit the token budget.
    /// A nonempty blocked snapshot cannot legitimately report zero output.
    pub(super) fn withheld_usage(&self, event: &Value) -> Option<Usage> {
        let raw = event.pointer("/response/usage")?;
        self.usage(raw).ok()?;
        let usage = Usage::from_event(event);
        (usage.total_tokens? > 0 && usage.output_tokens != Some(0)).then_some(usage)
    }

    /// Do not settle from contradictory component counts or an invalid total.
    fn usage(&self, raw: &Value) -> Result<()> {
        let count = |v: &Value| v.as_u64().and_then(|n| u32::try_from(n).ok()).context("invalid usage");
        let total = count(&raw["total_tokens"])?;
        ensure!(
            total <= self.total && (total > 0 || self.streamed == 0),
            "invalid total"
        );
        if raw.get("input_tokens").is_some() || raw.get("output_tokens").is_some() {
            let input = count(&raw["input_tokens"])?;
            let output = count(&raw["output_tokens"])?;
            ensure!(
                input.checked_add(output) == Some(total) && output <= self.output && (output > 0 || self.streamed == 0),
                "inconsistent usage"
            );
        }
        Ok(())
    }
}

/// Cover text repeated by done, content-part, output-item and terminal events.
fn check_snapshot(value: &Value, remaining: &mut u32) -> Result<()> {
    match value {
        Value::Array(parts) => {
            for part in parts {
                check_snapshot(part, remaining)?;
            }
        },
        Value::Object(fields) => {
            for (field, child) in fields {
                if matches!(field.as_str(), "text" | "output_text" | "refusal")
                    && let Some(text) = child.as_str()
                {
                    *remaining = remaining
                        .checked_sub(u32::try_from(text.len())?)
                        .context("output snapshot limit")?;
                } else if child.is_object() || child.is_array() {
                    check_snapshot(child, remaining)?;
                }
            }
        },
        _ => {},
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn bounds_input_stream_and_final_snapshot() -> Result<()> {
        assert!(Ceiling::new(10, 8, "é").is_none());
        let mut limit = Ceiling::new(12, 8, "hi").context("expected capacity")?;
        limit.check(&json!({"delta":"é"}), &Event::Delta)?;
        assert!(limit.check(&json!({"delta":"x"}), &Event::Delta).is_err());
        for event in [
            json!({"response":{"usage":{"total_tokens":13}}}),
            json!({"response":{"usage":{"total_tokens":1,"input_tokens":1,"output_tokens":1}}}),
            json!({"response":{"output":[{"content":[{"text":"too long"}]}]}}),
        ] {
            assert!(limit.check(&event, &Event::Terminal("completed")).is_err());
        }
        Ok(())
    }

    #[test]
    fn blocked_snapshot_preserves_only_valid_usage() -> Result<()> {
        let mut limit = Ceiling::new(30, 8, "hello").context("expected capacity")?;
        limit.check(&json!({"delta":"é"}), &Event::Delta)?;
        let mut snapshot = json!({"response":{"output":[{"content":[{"text":"é".repeat(10)}]}],
            "usage":{"total_tokens":17,"input_tokens":11,"output_tokens":6}}});
        assert!(limit.check(&snapshot, &Event::Terminal("completed")).is_err());
        assert_eq!(
            limit.withheld_usage(&snapshot).and_then(|usage| usage.total_tokens),
            Some(17)
        );
        for invalid in [
            Value::Null,
            json!({"total_tokens":0}),
            json!({"total_tokens":31}),
            json!({"total_tokens":17,"input_tokens":17,"output_tokens":0}),
            json!({"total_tokens":17,"input_tokens":12,"output_tokens":6}),
        ] {
            snapshot["response"]["usage"] = invalid;
            assert!(limit.withheld_usage(&snapshot).is_none());
        }
        Ok(())
    }
}
