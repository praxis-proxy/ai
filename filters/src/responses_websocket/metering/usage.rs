// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Extract correlated token counts and estimate costs using integer arithmetic.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Provider counts only. A missing count is distinct from an explicit zero.
/// Cached and reasoning counts are subsets of input and output respectively.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Usage {
    /// Provider-reported aggregate count.
    pub total_tokens: Option<u32>,
    /// Total input, including cached input.
    pub input_tokens: Option<u32>,
    /// Total output, including reasoning tokens.
    pub output_tokens: Option<u32>,
    /// Cached portion of the input.
    pub cached_tokens: Option<u32>,
    /// Reasoning portion of the output.
    pub reasoning_tokens: Option<u32>,
}

impl Usage {
    /// Read only representable counts from the correlated response.
    pub(crate) fn from_event(event: &Value) -> Self {
        let Some(raw) = event.pointer("/response/usage") else {
            return Self::default();
        };
        let count = |value: &Value| value.as_u64().and_then(|n| u32::try_from(n).ok());
        let input = count(&raw["input_tokens"]);
        let output = count(&raw["output_tokens"]);
        let total = count(&raw["total_tokens"]);
        // Preserve the existing quota contract. Ignore contradictory detail
        // rather than estimating a price from inconsistent components.
        if let (Some(i), Some(o), Some(t)) = (input, output, total)
            && i.checked_add(o) != Some(t)
        {
            return Self {
                total_tokens: total,
                ..Self::default()
            };
        }
        Self {
            total_tokens: total,
            input_tokens: input,
            output_tokens: output,
            cached_tokens: raw
                .pointer("/input_tokens_details/cached_tokens")
                .and_then(count)
                .filter(|n| input.is_some_and(|i| *n <= i)),
            reasoning_tokens: raw
                .pointer("/output_tokens_details/reasoning_tokens")
                .and_then(count)
                .filter(|n| output.is_some_and(|o| *n <= o)),
        }
    }
}

/// Prices in billionths of a US dollar per token, so rates and totals
/// can be represented exactly without floating-point rounding.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Price {
    /// Price per uncached input token.
    input: u32,
    /// Price per output token.
    output: u32,
    /// Optional cached input price.
    cached_input: Option<u32>,
}

impl Price {
    /// Calculate a cost only when the component counts reconcile.
    pub(super) fn estimate(&self, usage: Usage) -> Option<u64> {
        let input = usage.input_tokens?;
        let output = usage.output_tokens?;
        if input.checked_add(output)? != usage.total_tokens? {
            return None;
        }
        let cached = match self.cached_input {
            Some(_) => usage.cached_tokens?,
            None => 0,
        };
        let cost = |tokens: u32, rate: u32| u64::from(tokens) * u64::from(rate);
        Some(
            cost(input.checked_sub(cached)?, self.input)
                + cost(cached, self.cached_input.unwrap_or(self.input))
                + cost(output, self.output),
        )
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "assertions on controlled test fixtures")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "fixture assertions and complete lifecycle tests"
)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn subsets_are_never_charged_twice() {
        let price = Price {
            input: 1000,
            output: 2000,
            cached_input: Some(250),
        };
        let mut event = json!({"response":{"usage":{
            "total_tokens":6, "input_tokens":2, "output_tokens":4,
            "input_tokens_details":{"cached_tokens":1}, "output_tokens_details":{"reasoning_tokens":2}
        }}});
        let usage = Usage::from_event(&event);
        assert_eq!(usage.reasoning_tokens, Some(2));
        assert_eq!(price.estimate(usage), Some(9250));
        event["response"]["usage"]["input_tokens_details"]["cached_tokens"] = json!(3);
        assert_eq!(price.estimate(Usage::from_event(&event)), None);
        event["response"]["usage"]["input_tokens"] = json!(3);
        let usage = Usage::from_event(&event);
        assert_eq!(usage.total_tokens, Some(6));
        assert_eq!(usage.output_tokens, None);
        assert_eq!(price.estimate(usage), None);
        assert_eq!(price.estimate(Usage::default()), None);
    }
}
