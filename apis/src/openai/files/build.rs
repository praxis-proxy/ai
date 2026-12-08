// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Construction of the Files byte store.
//!
//! The filter builds its store from the chain-binding context while a pipeline
//! is built. The cleanup reaper runs outside any pipeline, so it builds its own
//! store from the filter's YAML and the configured clusters. Both paths end in
//! the same S3 builder.

use std::sync::Arc;

#[cfg(feature = "openai-files-s3")]
use praxis_core::config::Cluster;
#[cfg(feature = "openai-files-s3")]
use praxis_filter::ClusterRef;
use praxis_filter::{ChainBindingContext, FilterError};

use super::{FILES_FILTER_NAME, FileStore, config::FilesConfig};
#[cfg(feature = "openai-files-s3")]
use super::{
    config::{StoreConfig, validate_config},
    store::{connector::SubrequestConnector, s3::build::build_s3_file_store},
};
use crate::subrequest::SubRequestClient;

/// Build the byte store: resolve the cluster and credentials, and connect the
/// S3 client to the cluster through the placeholder transport.
#[cfg(feature = "openai-files-s3")]
pub(super) fn build_store(
    cfg: &FilesConfig,
    ctx: &ChainBindingContext<'_>,
    client: SubRequestClient,
) -> Result<Arc<dyn FileStore>, FilterError> {
    let StoreConfig::S3(s3) = &cfg.store;
    let cluster = ctx.cluster(&s3.cluster)?;
    build_file_store(&cfg.store, cluster, client)
}

/// Without `openai-files-s3` there is no store to build.
#[cfg(not(feature = "openai-files-s3"))]
pub(super) fn build_store(
    _cfg: &FilesConfig,
    _ctx: &ChainBindingContext<'_>,
    _client: SubRequestClient,
) -> Result<Arc<dyn FileStore>, FilterError> {
    Err(format!("{FILES_FILTER_NAME}: the byte store requires a build with the 'openai-files-s3' feature").into())
}

/// Resolve a cluster declaration into the handle the store's transport needs.
///
/// Placeholder: core's `ClusterRef::resolve` is still `pub(crate)`. Until the
/// core hook lands this fails, so no cleanup store can be built and any
/// configuration with an `openai_files` filter is rejected when the store
/// plans are built. Replace the body with `ClusterRef::resolve(cluster)` and
/// delete the placeholder error.
#[cfg(feature = "openai-files-s3")]
fn resolve_cluster_ref(_cluster: &Cluster) -> Result<ClusterRef, FilterError> {
    Err(format!("{FILES_FILTER_NAME}: ClusterRef::resolve is not public yet (core hook pending)").into())
}

/// Build the byte store the cleanup sweep deletes from.
///
/// For a runner that has no [`ChainBindingContext`]: the store's cluster is
/// looked up by name in `clusters`, as `ChainBindingContext::cluster` does, and
/// `client` is the shared sub-request client. The config is parsed and
/// validated as the filter does, so the store is the same one the filter
/// builds. Construction is synchronous and makes no network call.
///
/// # Errors
///
/// Returns [`FilterError`] if the config is invalid, the store's cluster is not
/// in `clusters`, or a credential cannot be resolved.
#[cfg(feature = "openai-files-s3")]
pub fn build_cleanup_store(
    filter_config: &serde_yaml::Value,
    clusters: &[Cluster],
    client: SubRequestClient,
) -> Result<Arc<dyn FileStore>, FilterError> {
    let cfg: FilesConfig = praxis_filter::parse_filter_config(FILES_FILTER_NAME, filter_config)?;
    validate_config(&cfg)?;
    let StoreConfig::S3(s3) = &cfg.store;
    let cluster = clusters
        .iter()
        .find(|cluster| *cluster.name == *s3.cluster)
        .ok_or_else(|| {
            FilterError::from(format!(
                "{FILES_FILTER_NAME}: store cluster '{}' is not defined in 'clusters'",
                s3.cluster
            ))
        })?;
    build_file_store(&cfg.store, resolve_cluster_ref(cluster)?, client)
}

/// Without `openai-files-s3` there is no store to build.
///
/// # Errors
///
/// Always returns [`FilterError`].
#[cfg(not(feature = "openai-files-s3"))]
pub fn build_cleanup_store(
    _filter_config: &serde_yaml::Value,
    _clusters: &[praxis_core::config::Cluster],
    _client: SubRequestClient,
) -> Result<Arc<dyn FileStore>, FilterError> {
    Err(format!("{FILES_FILTER_NAME}: the byte store requires a build with the 'openai-files-s3' feature").into())
}

/// Build the store for the configured backend, connecting it to `cluster`.
///
/// The one place that maps a [`StoreConfig`] variant to its provider builder,
/// shared by the filter and the cleanup reaper.
#[cfg(feature = "openai-files-s3")]
fn build_file_store(
    store: &StoreConfig,
    cluster: ClusterRef,
    client: SubRequestClient,
) -> Result<Arc<dyn FileStore>, FilterError> {
    match store {
        // `None`: the default AWS endpoint, never dialed while the transport is a
        // placeholder. The working connector passes the cluster's authority.
        StoreConfig::S3(s3) => build_s3_file_store(s3, None, SubrequestConnector::new(client, cluster)),
    }
}
