// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Bind the installed `ModelCar` and its release manifest to the serving config.

use std::path::Path;

use praxis_core::config::Config;
use praxis_protocol::ListenerPipelines;

/// Deployment inputs rendered by the gateway installer.
const OCI_PIN: &str = "PRAXIS_MODELCAR_DIGEST";
/// Trusted SHA-256 of the release manifest next to the gateway configuration.
const MANIFEST_PIN: &str = "PRAXIS_MODELCAR_MANIFEST_SHA256";

/// Errors from checking the installed classifier configuration.
type DeploymentError = Box<dyn std::error::Error + Send + Sync>;

/// Validate the managed `ModelCar` before the CLI builds the request pipelines.
///
/// # Errors
/// Returns an error if the deployment pins, payload, or policy are incompatible.
pub fn validate_modelcar_deployment(config: &Config, config_path: Option<&Path>) -> Result<(), DeploymentError> {
    ModelCarDeployment::prepare(config, config_path)?;
    Ok(())
}

/// An immutable `ModelCar` release verified at startup.
#[derive(Default)]
pub(crate) struct ModelCarDeployment {
    /// Verified inputs for installs that supply the deployment pins.
    #[cfg(feature = "complexity-policy")]
    binding: Option<managed::Binding>,
}

impl ModelCarDeployment {
    /// Verify the deployment contract before the first factory runs.
    pub(crate) fn prepare(config: &Config, config_path: Option<&Path>) -> Result<Self, DeploymentError> {
        let (oci, manifest) = (std::env::var_os(OCI_PIN), std::env::var_os(MANIFEST_PIN));
        if oci.is_none() && manifest.is_none() {
            return Ok(Self::default());
        }
        #[cfg(not(feature = "complexity-policy"))]
        {
            let _ = (config, config_path);
            Err(
                "ModelCar deployment requires a gateway built with complexity-policy and the embedded classifier"
                    .into(),
            )
        }
        #[cfg(feature = "complexity-policy")]
        {
            // Cargo can enable the filter's classifier feature independently of
            // this binary's feature. Managed delivery requires this binary's
            // build-time implementation pin and its corresponding checks.
            if !cfg!(feature = "llmd-semantic-classifier") {
                return Err("ModelCar deployment requires the gateway llmd-semantic-classifier feature".into());
            }
            let (Some(oci), Some(manifest)) = (oci.as_deref(), manifest.as_deref()) else {
                return Err("ModelCar deployment requires both OCI and manifest pins".into());
            };
            let config_path = config_path.ok_or("ModelCar deployment requires a config file next to delivery.json")?;
            Ok(Self {
                binding: Some(managed::Binding::prepare(
                    config,
                    config_path,
                    oci.to_str().ok_or("ModelCar OCI pin is not UTF-8")?,
                    manifest.to_str().ok_or("ModelCar manifest pin is not UTF-8")?,
                )?),
            })
        }
    }

    /// Check the configuration that can actually be published on reload.
    #[cfg_attr(
        not(feature = "complexity-policy"),
        expect(clippy::unnecessary_wraps, reason = "matches the fallible feature-enabled signature")
    )]
    pub(crate) fn validate_reload(&self, config: &Config, live: &ListenerPipelines) -> Result<(), DeploymentError> {
        #[cfg(feature = "complexity-policy")]
        if let Some(binding) = &self.binding {
            binding.validate_reload(config, live)?;
        }
        #[cfg(not(feature = "complexity-policy"))]
        let _ = (self, config, live);
        Ok(())
    }

    /// Publish one series after the verified pipeline has finished construction.
    pub(crate) fn record_active_release(&self) {
        #[cfg(feature = "complexity-policy")]
        if let Some(binding) = &self.binding {
            binding.record_active_release();
        }
        #[cfg(not(feature = "complexity-policy"))]
        let _ = self;
    }
}

/// Model and policy verification for builds with complexity policy support.
#[cfg(feature = "complexity-policy")]
mod managed {
    use std::{
        path::{Path, PathBuf},
        time::{Duration, Instant},
    };

    use praxis_ai_filters::inference::complexity_policy::ClassifierRevision;
    use praxis_core::config::{Config, ExpandedFilterChains, FilterEntry, Listener, ProtocolKind};
    use tokio_util::sync::CancellationToken;

    use super::{DeploymentError, ListenerPipelines};
    use crate::modelcar::{MANIFEST_NAME, ManifestPin, ModelCarManifest};

    /// Bind the manifest to the classifier commit recorded by the build script.
    #[cfg(feature = "llmd-semantic-classifier")]
    fn verify_implementation_revision(build: Option<&str>, manifest: &str) -> Result<(), &'static str> {
        let build = build
            .filter(|revision| !revision.is_empty())
            .ok_or("Managed ModelCar verification requires a gateway built with a resolved llm-d-sc Git commit")?;
        if manifest != build {
            return Err("ModelCar implementation revision differs from the gateway build");
        }
        Ok(())
    }

    /// Verified inputs shared by every classifier-enabled listener in this process.
    pub(super) struct Binding {
        /// Model mount checked during startup.
        directory: PathBuf,
        /// Release identity independently pinned by the installer.
        manifest: ModelCarManifest,
    }

    impl Binding {
        /// Match the configured pair to the immutable release before warming.
        pub(super) fn prepare(
            config: &Config,
            config_path: &Path,
            oci_pin: &str,
            manifest_pin: &str,
        ) -> Result<Self, DeploymentError> {
            // The container runtime validates the OCI pull. Check the format
            // here so the managed contract cannot be enabled with a tag.
            crate::modelcar::validate_sha256_pin(oci_pin)?;
            let configured = configured_classifier(config, |listener| listener.protocol == ProtocolKind::Http)?;
            let directory = configured.directory;
            let manifest = ModelCarManifest::verify(
                &directory,
                &ManifestPin {
                    path: &config_path.with_file_name(MANIFEST_NAME),
                    sha256: manifest_pin,
                },
                &configured.revision,
                Instant::now() + Duration::from_secs(120),
                &CancellationToken::new(),
            )?;
            if manifest.expected_digest() != configured.digest {
                return Err("ModelCar expected_digest differs from the verified release manifest".into());
            }
            #[cfg(feature = "llmd-semantic-classifier")]
            if praxis_ai_filters::inference::semantic_classifier::qualified_model_revision(manifest.expected_digest())
                .as_ref()
                != Some(manifest.classifier())
            {
                return Err("ModelCar revisions differ from the embedded classifier's qualified release".into());
            }
            #[cfg(feature = "llmd-semantic-classifier")]
            verify_implementation_revision(
                option_env!("PRAXIS_BUILD_CLASSIFIER_REVISION"),
                manifest.implementation_revision(),
            )?;
            Ok(Self { directory, manifest })
        }

        /// Refuse pending policy changes that the resident `ModelCar` cannot serve.
        pub(super) fn validate_reload(&self, config: &Config, live: &ListenerPipelines) -> Result<(), DeploymentError> {
            let configured = configured_classifier(config, |listener| {
                live.protocol(&listener.name) == Some(ProtocolKind::Http)
            })?;
            // The data volume is immutable. The producer rechecks its native
            // digest on candidate construction. Keep the release identity fixed.
            if configured.directory != self.directory || configured.digest != self.manifest.expected_digest() {
                return Err("ModelCar directory or expected_digest changed; roll out a new pod".into());
            }
            if &configured.revision != self.manifest.classifier() {
                return Err("ModelCar policy revisions differ from the verified release manifest".into());
            }
            Ok(())
        }

        /// Report the one release tuple accepted for this process.
        pub(super) fn record_active_release(&self) {
            let revision = self.manifest.classifier();
            metrics::describe_gauge!(
                "praxis_ai_modelcar_info",
                "Verified ModelCar release used by the warmed gateway pipeline"
            );
            metrics::gauge!(
                "praxis_ai_modelcar_info",
                "model_revision" => revision.model_revision.clone(),
                "taxonomy_revision" => revision.taxonomy_revision.clone()
            )
            .set(1.0);
        }
    }

    /// The subset of the producer and policy contract needed by the installer.
    #[derive(PartialEq, Eq)]
    struct ConfiguredClassifier {
        /// Producer's configured model mount.
        directory: PathBuf,
        /// Pin checked by the producer against the mounted files.
        digest: String,
        /// Identity required by the configured downstream policy.
        revision: ClassifierRevision,
    }

    /// Resolve the same direct chains as the server. All semantic listeners must
    /// use the one release mounted in the pod.
    fn configured_classifier(
        config: &Config,
        eligible: impl Fn(&Listener) -> bool,
    ) -> Result<ConfiguredClassifier, DeploymentError> {
        let chains = ExpandedFilterChains::new(&config.filter_chains);
        let mut configured = None;
        for listener in config.listeners.iter().filter(|listener| eligible(listener)) {
            let entries = chains.for_listener(listener)?;
            let Some(pair) = classifier_pair(&entries)? else {
                continue;
            };
            if configured.as_ref().is_some_and(|previous| previous != &pair) {
                return Err("ModelCar listeners must use the same mounted release and classifier revisions".into());
            }
            configured = Some(pair);
        }
        configured.ok_or_else(|| {
            "ModelCar deployment requires semantic_classifier before the complexity policy on a serving HTTP listener".into()
        })
    }

    /// Locate the one producer and policy on a managed listener.
    fn classifier_pair(entries: &[FilterEntry]) -> Result<Option<ConfiguredClassifier>, DeploymentError> {
        let mut producers = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.filter_type == "semantic_classifier");
        let mut policies = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.filter_type == "model_selection")
            .filter_map(|(index, entry)| {
                entry
                    .config
                    .get("complexity_policy")
                    .filter(|policy| !policy.is_null())
                    .map(|policy| (index, entry, policy))
            });
        let (producer, policy) = (producers.next(), policies.next());
        match (producer, policy) {
            (None, None) => Ok(None),
            (Some((producer_index, producer)), Some((policy_index, selector, policy)))
                if producer_index < policy_index && producers.next().is_none() && policies.next().is_none() =>
            {
                read_binding(producer, selector, policy).map(Some)
            },
            _ => {
                Err("ModelCar deployment requires exactly one semantic_classifier before its complexity policy".into())
            },
        }
    }

    /// Read the existing producer and policy fields at the deployment boundary.
    fn read_binding(
        producer: &FilterEntry,
        selector: &FilterEntry,
        policy: &serde_yaml::Value,
    ) -> Result<ConfiguredClassifier, DeploymentError> {
        if serde_yaml::to_value(&producer.conditions)? != serde_yaml::to_value(&selector.conditions)? {
            return Err("ModelCar producer and complexity policy must have the same request conditions".into());
        }
        let field = |key| producer.config.get(key).and_then(serde_yaml::Value::as_str);
        let directory = PathBuf::from(field("model_dir").ok_or("ModelCar producer needs model_dir")?);
        let digest = field("expected_digest")
            .ok_or("ModelCar producer needs expected_digest")?
            .to_owned();
        let revision = serde_yaml::from_value(
            policy
                .get("classifier")
                .ok_or("ModelCar policy needs classifier revisions")?
                .clone(),
        )?;
        Ok(ConfiguredClassifier {
            directory,
            digest,
            revision,
        })
    }

    #[cfg(test)]
    #[expect(clippy::expect_used, reason = "ModelCar deployment test fixtures")]
    mod tests {
        use super::*;

        #[cfg(feature = "llmd-semantic-classifier")]
        #[test]
        fn managed_verification_requires_a_known_implementation_revision() {
            let revision = "a".repeat(40);
            for unavailable in [None, Some("")] {
                assert_eq!(
                    verify_implementation_revision(unavailable, &revision),
                    Err("Managed ModelCar verification requires a gateway built with a resolved llm-d-sc Git commit")
                );
            }
            assert_eq!(verify_implementation_revision(Some(&revision), &revision), Ok(()));
        }

        /// Installed release, independent of the policy that an operator reloads.
        fn binding() -> Binding {
            let manifest = serde_json::from_value(serde_json::json!({
                "schema_version": 1,
                "classifier": {
                    "classifier_id": "complexity",
                    "model_revision": "model-v1",
                    "tokenizer_revision": "tokenizer-v1",
                    "taxonomy_revision": "taxonomy-v1",
                    "score_semantics": "scores-v1",
                },
                "implementation_revision": "a".repeat(40),
                "expected_digest": format!("blake3:{}", "b".repeat(64)),
                "max_payload_bytes": 5,
                "files": vec![serde_json::json!({"path": "fixture", "bytes": 1, "sha256": "fixture"}); 5],
            }))
            .expect("parse fixture manifest");
            Binding {
                directory: "/models/complexity".into(),
                manifest,
            }
        }

        /// One classifier and one policy on a configured listener.
        fn candidate(listener: &str, taxonomy: &str) -> Config {
            Config::from_yaml(&format!(
                r#"
listeners:
  - name: {listener}
    address: "127.0.0.1:8080"
    filter_chains: [inference]
filter_chains:
  - name: inference
    filters:
      - filter: semantic_classifier
        model_dir: /models/complexity
        expected_digest: blake3:{}
      - filter: model_selection
        mode: auto_route
        complexity_policy:
          classifier:
            classifier_id: complexity
            model_revision: model-v1
            tokenizer_revision: tokenizer-v1
            taxonomy_revision: {taxonomy}
            score_semantics: scores-v1
"#,
                "b".repeat(64)
            ))
            .expect("parse fixture configuration")
        }

        fn bound_http(names: &[&str]) -> ListenerPipelines {
            use std::sync::Arc;

            use praxis_filter::{FilterPipeline, FilterRegistry};

            let pipeline =
                Arc::new(FilterPipeline::build(&mut [], &FilterRegistry::with_builtins()).expect("bound pipeline"));
            let slots = names
                .iter()
                .map(|&name| (name.to_owned(), Arc::clone(&pipeline)))
                .collect();
            let protocols = names
                .iter()
                .map(|&name| (name.to_owned(), ProtocolKind::Http))
                .collect();
            ListenerPipelines::with_protocols(slots, protocols)
        }

        #[test]
        fn reload_validates_all_bound_http_listeners_even_after_a_protocol_edit() {
            let live = bound_http(&["first", "second"]);
            let first = candidate("first", "taxonomy-v1");
            let mut next = candidate("second", "incompatible");
            let edited = next.listeners.first_mut().expect("fixture listener");
            edited.protocol = ProtocolKind::Tcp;
            edited.filter_chains = vec!["other".into()];
            next.filter_chains.first_mut().expect("fixture chain").name = "other".into();
            next.listeners.extend(first.listeners);
            next.filter_chains.extend(first.filter_chains);
            let error = binding()
                .validate_reload(&next, &live)
                .expect_err("conflicting bound releases");
            assert!(error.to_string().contains("must use the same mounted release"));
        }

        #[test]
        fn reload_requires_the_installed_policy_tuple_on_a_bound_listener() {
            let binding = binding();
            let live = bound_http(&["inference"]);
            let initial = candidate("inference", "taxonomy-v1");
            assert!(binding.validate_reload(&initial, &live).is_ok());
            let wrong_taxonomy = candidate("inference", "taxonomy-v2");
            let error = binding
                .validate_reload(&wrong_taxonomy, &live)
                .expect_err("a different taxonomy requires a new release");
            assert!(error.to_string().contains("policy revisions differ"));
            let unbound = candidate("new-listener", "taxonomy-v1");
            let error = binding
                .validate_reload(&unbound, &live)
                .expect_err("an unbound listener cannot carry the managed pipeline");
            assert!(error.to_string().contains("on a serving HTTP listener"));
        }
    }
}
