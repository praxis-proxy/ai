// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Bind the selected storage driver when loading a policy. Cargo features
//! determine which drivers are available. Only the driver opens connections,
//! on startup or on first use. Both protocol adapters work through `Ledger`.

use anyhow::{Result, ensure};
use serde::Deserialize;

use super::{AccountingConfig, Budgets, IdentityRule, Ledger, valid};

/// Wire representation kept separate from the validated runtime policy.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Policy {
    /// Explicit driver selection and driver-specific settings.
    backend: Option<Driver>,
    /// Compatibility with the original configuration. Never use both forms.
    postgres_url_env: Option<String>,
    /// Operator-owned tenant and project.
    tenant: String,
    /// Project inside the tenant.
    project: String,
    /// Trusted principal mapping.
    identity: IdentityRule,
    /// Fixed-window allowances.
    budgets: Budgets,
}

/// Recognize known drivers even in a lean build to give a useful startup error.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Driver {
    /// External database provisioned by the deployment owner.
    Postgres {
        /// Name of the secret environment variable, never the URL itself.
        url_env: String,
    },
}

impl TryFrom<Policy> for AccountingConfig {
    type Error = anyhow::Error;

    fn try_from(policy: Policy) -> Result<Self> {
        let driver = match (policy.backend, policy.postgres_url_env) {
            (Some(driver), None) => driver,
            (None, Some(url_env)) => Driver::Postgres { url_env },
            (None, None) => anyhow::bail!("accounting.policy.backend is required for durable accounting"),
            (Some(_), Some(_)) => anyhow::bail!("choose either backend or legacy postgres_url_env"),
        };
        Ok(Self {
            ledger: driver.bind(&policy.tenant, &policy.project)?,
            tenant: policy.tenant,
            project: policy.project,
            identity: policy.identity,
            budgets: policy.budgets,
        })
    }
}

impl Driver {
    /// Keep database I/O out of configuration checks. A missing driver must
    /// reject the policy instead of silently disabling enforcement.
    fn bind(self, tenant: &str, project: &str) -> Result<std::sync::Arc<dyn Ledger>> {
        // Invalid scopes must never enter the serving runtime's recovery inventory.
        ensure!(valid(tenant) && valid(project), "invalid tenant or project");
        match self {
            Self::Postgres { url_env } => {
                ensure!(
                    valid(&url_env)
                        && url_env
                            .bytes()
                            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'),
                    "expected the name of a PostgreSQL secret environment variable"
                );
                #[cfg(feature = "usage-accounting-postgres")]
                return Ok(super::postgres::monitor::track(url_env, tenant, project));
                #[cfg(not(feature = "usage-accounting-postgres"))]
                anyhow::bail!("PostgreSQL accounting requires the usage-accounting-postgres build feature")
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    /// No credential, environment variable or server is needed to bind a policy.
    fn parse(storage: Value) -> serde_json::Result<AccountingConfig> {
        let mut policy = json!({
            "tenant":"north","project":"support",
            "identity":{"source":"claims","tenant_claim":"org","project_claim":"team"},
            "budgets":{"window_seconds":60,"tenant":100,"project":50,"subject":25}
        });
        if let (Some(fields), Value::Object(options)) = (policy.as_object_mut(), storage) {
            fields.extend(options);
        }
        serde_json::from_value(policy)
    }

    #[test]
    fn reject_missing_unknown_or_ambiguous_drivers() {
        for config in [
            json!({}),
            json!({"backend":{"type":"unknown"}}),
            json!({"tenant":"","backend":{"type":"postgres","url_env":"USAGE_DSN"}}),
            json!({"project":" ","backend":{"type":"postgres","url_env":"USAGE_DSN"}}),
            json!({"backend":{"type":"postgres","url_env":"test url"}}),
            json!({"backend":{"type":"postgres","url_env":"USAGE_DSN","typo":true}}),
            json!({"backend":{"type":"postgres","url_env":"USAGE_DSN"},"postgres_url_env":"OTHER_DSN"}),
        ] {
            assert!(parse(config).is_err());
        }
    }

    #[test]
    fn explicit_and_legacy_selection_require_the_same_feature() -> Result<()> {
        for config in [
            json!({"backend":{"type":"postgres","url_env":"USAGE_DSN"}}),
            json!({"postgres_url_env":"USAGE_DSN"}),
        ] {
            let result = parse(config);
            #[cfg(feature = "usage-accounting-postgres")]
            result?.validate(10)?;
            #[cfg(not(feature = "usage-accounting-postgres"))]
            ensure!(
                result.is_err_and(|e| e.to_string().contains("usage-accounting-postgres")),
                "expected a missing backend error"
            );
        }
        Ok(())
    }
}
