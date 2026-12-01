// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Provisioned Files backend: what the Files service takes from provisioning.
//!
//! The Files backend is composite. [`FilesBackendFactory`] is the only files
//! factory the lifecycle cache sees; it delegates to per-kind sub-factories
//! ([`FileCatalogFactory`] today), so catalog and store backends combine
//! without one hard-coded factory per pair.

use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;
use serde_json::{Map, Value};

use super::FileCatalog;
use crate::{
    factory::{
        BackendError, BackendHandle, BackendNamespaceKey, EffectiveConfigKey, ProvisionedBackend, RetireBackend,
        StoreBackendFactory,
    },
    schema_objects::SchemaObject,
};

/// Everything the Files service needs from provisioning, bound together.
///
/// Cloning copies `Arc`s only.
#[derive(Clone)]
pub struct FilesBackend {
    /// Durable file metadata, quota and cleanup state.
    pub catalog: Arc<dyn FileCatalog>,
}

/// A built file catalog and the hook that retires its resources.
pub struct ProvisionedFileCatalog {
    /// The catalog, ready for request-path use.
    pub catalog: Arc<dyn FileCatalog>,
    /// Retirement hook invoked on eviction.
    pub retire: Arc<dyn RetireBackend>,
}

/// Builds file catalogs of one kind from the `catalog` config mapping.
///
/// The config handed to every method is the `catalog` mapping with its
/// `backend` key removed.
#[async_trait]
pub trait FileCatalogFactory: Send + Sync {
    /// Stable identifier this factory provisions, for example `"postgres"`.
    fn backend_id(&self) -> &str;

    /// Compute the dedup key from config without I/O.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Config`] when the configuration is malformed.
    fn effective_key(&self, config: &Value) -> Result<EffectiveConfigKey, BackendError>;

    /// Compute the physical namespace the catalog mutates, for schema-object
    /// collision checks. Non-SQL factories may return `None`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Config`] when the configuration is malformed.
    fn namespace_key(&self, config: &Value) -> Result<Option<BackendNamespaceKey>, BackendError>;

    /// List the SQL tables and indexes the catalog creates; see
    /// [`StoreBackendFactory::schema_objects`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Config`] when the configuration is malformed.
    fn schema_objects(&self, config: &Value) -> Result<Option<Vec<SchemaObject>>, BackendError>;

    /// Validate configuration without I/O.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Config`] when the configuration is malformed.
    fn validate_config(&self, config: &Value) -> Result<(), BackendError>;

    /// Build and eagerly validate a catalog: open the pool and verify the
    /// schema.
    ///
    /// # Errors
    ///
    /// [`BackendError::Config`] and [`BackendError::Unavailable`] fail the build;
    /// [`BackendError::Transient`] invites a bounded retry from the caller.
    async fn build(&self, config: &Value) -> Result<ProvisionedFileCatalog, BackendError>;
}

/// The only files factory the lifecycle cache sees.
///
/// Config shape: `{ "catalog": { "backend": "<id>", .. } }`. Unknown
/// top-level keys are rejected.
pub struct FilesBackendFactory {
    /// Catalog sub-factories by backend id.
    catalogs: HashMap<Arc<str>, Arc<dyn FileCatalogFactory>>,
}

impl FilesBackendFactory {
    /// Backend id this factory answers to.
    pub const BACKEND_ID: &str = "files";

    /// Build a combinator over the given catalog sub-factories.
    #[must_use]
    pub fn new(catalogs: impl IntoIterator<Item = Arc<dyn FileCatalogFactory>>) -> Self {
        Self {
            catalogs: catalogs.into_iter().map(|f| (Arc::from(f.backend_id()), f)).collect(),
        }
    }

    /// Resolve the catalog sub-factory and its config (without `backend`).
    fn resolve_catalog(&self, config: &Value) -> Result<(&Arc<dyn FileCatalogFactory>, Value), BackendError> {
        let top = config
            .as_object()
            .ok_or_else(|| BackendError::Config("files: config must be a mapping".to_owned()))?;
        if let Some(key) = top.keys().find(|k| k.as_str() != "catalog") {
            return Err(BackendError::Config(format!("files: unknown config key '{key}'")));
        }
        let mut catalog: Map<String, Value> = top
            .get("catalog")
            .and_then(Value::as_object)
            .cloned()
            .ok_or_else(|| BackendError::Config("files: 'catalog' must be a mapping".to_owned()))?;
        let Some(Value::String(id)) = catalog.remove("backend") else {
            return Err(BackendError::Config(
                "files: 'catalog.backend' must be a string".to_owned(),
            ));
        };
        let factory = self
            .catalogs
            .get(id.as_str())
            .ok_or_else(|| BackendError::Config(format!("files: unknown catalog backend '{id}'")))?;
        Ok((factory, Value::Object(catalog)))
    }
}

#[async_trait]
impl StoreBackendFactory for FilesBackendFactory {
    fn backend_id(&self) -> &str {
        Self::BACKEND_ID
    }

    fn effective_key(&self, config: &Value) -> Result<EffectiveConfigKey, BackendError> {
        let (factory, sub_config) = self.resolve_catalog(config)?;
        let sub_key = factory.effective_key(&sub_config)?;
        // Sub-keys are opaque and may contain any separator, so the part is
        // length-prefixed: parts cannot run together once PR 2 appends more.
        let part = format!("{}:{}", factory.backend_id(), sub_key.as_str());
        Ok(EffectiveConfigKey::new(format!("files|{}:{part}", part.len())))
    }

    fn namespace_key(&self, config: &Value) -> Result<Option<BackendNamespaceKey>, BackendError> {
        let (factory, sub_config) = self.resolve_catalog(config)?;
        factory.namespace_key(&sub_config)
    }

    fn schema_objects(&self, config: &Value) -> Result<Option<Vec<SchemaObject>>, BackendError> {
        let (factory, sub_config) = self.resolve_catalog(config)?;
        factory.schema_objects(&sub_config)
    }

    fn validate_config(&self, config: &Value) -> Result<(), BackendError> {
        let (factory, sub_config) = self.resolve_catalog(config)?;
        factory.validate_config(&sub_config)
    }

    async fn build(&self, config: &Value) -> Result<ProvisionedBackend, BackendError> {
        let (factory, sub_config) = self.resolve_catalog(config)?;
        let ProvisionedFileCatalog { catalog, retire } = factory.build(&sub_config).await?;
        Ok(ProvisionedBackend {
            backend: BackendHandle::files(FilesBackend { catalog }),
            retire,
        })
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "tests"
)]
mod tests {
    use std::{
        sync::atomic::{AtomicBool, Ordering},
        time::Duration,
    };

    use serde_json::json;

    use super::*;
    use crate::{
        StateOwner,
        files::{
            CatalogError, CleanupClaim, FileCompletion, FileListQuery, FileRecord, FileRecordPage, NewFile, StoredFile,
        },
    };

    /// Catalog stand-in; the factory tests never call it.
    struct NoCatalog;

    #[async_trait]
    impl FileCatalog for NoCatalog {
        async fn create_pending(&self, _file: &NewFile) -> Result<u64, CatalogError> {
            unreachable!()
        }

        async fn complete_upload(
            &self,
            _owner: &StateOwner,
            _id: &str,
            _completion: FileCompletion,
        ) -> Result<FileRecord, CatalogError> {
            unreachable!()
        }

        async fn fail_upload(&self, _owner: &StateOwner, _id: &str) -> Result<(), CatalogError> {
            unreachable!()
        }

        async fn get_ready(&self, _owner: &StateOwner, _id: &str) -> Result<Option<StoredFile>, CatalogError> {
            unreachable!()
        }

        async fn list_ready(
            &self,
            _owner: &StateOwner,
            _query: &FileListQuery,
        ) -> Result<FileRecordPage, CatalogError> {
            unreachable!()
        }

        async fn mark_for_deletion(&self, _owner: &StateOwner, _id: &str) -> Result<bool, CatalogError> {
            unreachable!()
        }

        async fn mark_expired_for_deletion(&self, _limit: u32) -> Result<u32, CatalogError> {
            unreachable!()
        }

        async fn fail_abandoned_uploads(&self, _after: Duration, _limit: u32) -> Result<u32, CatalogError> {
            unreachable!()
        }

        async fn claim_cleanup(&self, _lease: Duration, _limit: u32) -> Result<Vec<CleanupClaim>, CatalogError> {
            unreachable!()
        }

        async fn complete_cleanup(&self, _claim: &CleanupClaim) -> Result<bool, CatalogError> {
            unreachable!()
        }
    }

    struct Retire(Arc<AtomicBool>);

    #[async_trait]
    impl RetireBackend for Retire {
        async fn retire(&self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    /// Fake sub-factory: the key is the `key` field, the namespace the `ns` field.
    struct Fake {
        retired: Arc<AtomicBool>,
    }

    #[async_trait]
    impl FileCatalogFactory for Fake {
        fn backend_id(&self) -> &str {
            "postgres"
        }

        fn effective_key(&self, config: &Value) -> Result<EffectiveConfigKey, BackendError> {
            let key = config["key"].as_str().unwrap_or_default();
            Ok(EffectiveConfigKey::new(key))
        }

        fn namespace_key(&self, config: &Value) -> Result<Option<BackendNamespaceKey>, BackendError> {
            Ok(config["ns"].as_str().map(BackendNamespaceKey::new))
        }

        fn schema_objects(&self, config: &Value) -> Result<Option<Vec<SchemaObject>>, BackendError> {
            Ok(Some(vec![SchemaObject::new(
                "fake table",
                format!("{}_t", config["key"]),
            )]))
        }

        fn validate_config(&self, config: &Value) -> Result<(), BackendError> {
            if config.get("bad").is_some() {
                return Err(BackendError::Config("bad".to_owned()));
            }
            Ok(())
        }

        async fn build(&self, _config: &Value) -> Result<ProvisionedFileCatalog, BackendError> {
            Ok(ProvisionedFileCatalog {
                catalog: Arc::new(NoCatalog),
                retire: Arc::new(Retire(Arc::clone(&self.retired))),
            })
        }
    }

    fn factory() -> (FilesBackendFactory, Arc<AtomicBool>) {
        let retired = Arc::new(AtomicBool::new(false));
        let fake: Arc<dyn FileCatalogFactory> = Arc::new(Fake {
            retired: Arc::clone(&retired),
        });
        (FilesBackendFactory::new([fake]), retired)
    }

    fn config(key: &str) -> Value {
        json!({ "catalog": { "backend": "postgres", "key": key, "ns": "db" } })
    }

    #[test]
    fn key_changes_with_the_sub_key() {
        let (f, _) = factory();
        assert_ne!(
            f.effective_key(&config("a")).unwrap(),
            f.effective_key(&config("b")).unwrap()
        );
        assert_eq!(
            f.effective_key(&config("a")).unwrap(),
            f.effective_key(&config("a")).unwrap()
        );
    }

    #[test]
    fn sub_keys_cannot_run_together() {
        let (f, _) = factory();
        // Without a length prefix, "x" + "|y" and "x|" + "y" style splices could collide.
        let k1 = f.effective_key(&config("1:a")).unwrap();
        let k2 = f.effective_key(&config("1")).unwrap();
        assert_ne!(k1, k2);
        assert!(k1.as_str().starts_with("files|"));
        assert!(k1.as_str().starts_with(&format!("files|{}:", "postgres:1:a".len())));
    }

    #[test]
    fn schema_objects_are_the_catalogs() {
        let (f, _) = factory();
        // The sub-factory sees the `catalog` mapping, so its `key` selects the name.
        assert_eq!(
            f.schema_objects(&config("a")).unwrap(),
            Some(vec![SchemaObject::new("fake table", "\"a\"_t")])
        );
        assert!(f.schema_objects(&json!({ "catalog": { "backend": "nope" } })).is_err());
    }

    #[test]
    fn namespace_key_is_the_catalogs() {
        let (f, _) = factory();
        let ns = f.namespace_key(&config("a")).unwrap();
        assert_eq!(ns, Some(BackendNamespaceKey::new("db")));
        assert_eq!(f.namespace_key(&config("b")).unwrap(), ns);
    }

    #[test]
    fn unknown_catalog_backend_is_a_config_error() {
        let (f, _) = factory();
        let cfg = json!({ "catalog": { "backend": "mongo" } });
        for result in [
            f.effective_key(&cfg).map(|_| ()),
            f.validate_config(&cfg),
            f.namespace_key(&cfg).map(|_| ()),
        ] {
            match result {
                Err(BackendError::Config(m)) => assert!(m.contains("unknown catalog backend 'mongo'"), "{m}"),
                other => panic!("expected config error, got {other:?}"),
            }
        }
    }

    #[test]
    fn unknown_top_level_key_is_a_config_error() {
        let (f, _) = factory();
        let mut cfg = config("a");
        cfg["store"] = json!({});
        assert!(matches!(
            f.validate_config(&cfg),
            Err(BackendError::Config(m)) if m.contains("unknown config key 'store'")
        ));
    }

    #[test]
    fn missing_or_malformed_catalog_is_a_config_error() {
        let (f, _) = factory();
        for cfg in [json!({}), json!([]), json!({ "catalog": 1 }), json!({ "catalog": {} })] {
            assert!(matches!(f.validate_config(&cfg), Err(BackendError::Config(_))), "{cfg}");
        }
    }

    #[test]
    fn validation_delegates_to_the_catalog_without_backend_key() {
        let (f, _) = factory();
        let mut cfg = config("a");
        cfg["catalog"]["bad"] = json!(true);
        assert!(f.validate_config(&cfg).is_err());
        assert!(f.validate_config(&config("a")).is_ok());
    }

    #[tokio::test]
    async fn build_returns_files_with_the_catalogs_retire() {
        let (f, retired) = factory();
        let built = f.build(&config("a")).await.unwrap();
        assert!(matches!(built.backend, BackendHandle::Files(_)));
        assert!(!retired.load(Ordering::SeqCst));
        built.retire.retire().await;
        assert!(retired.load(Ordering::SeqCst));
    }
}
