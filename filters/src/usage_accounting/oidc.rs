// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Verify issuer-signed access tokens with operator-published JWKS and
//! revocation snapshots. Never discover endpoints from untrusted JWT headers.

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result, ensure};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD as BASE64};
use openssl::{bn::BigNum, hash::MessageDigest, pkey::PKey, rsa::Rsa, sign::Verifier};
use serde::{Deserialize, de::DeserializeOwned};
use tokio::io::AsyncReadExt as _;

use super::valid;

/// Configured issuer of RS256 access tokens for this resource server.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Issuer {
    /// Exact HTTPS issuer identifier.
    issuer: String,
    /// Required API audience.
    audience: String,
    /// Mandatory API role in the roles array.
    role: String,
    /// Trusted, atomically replaced issuer key set.
    jwks_file: PathBuf,
    /// Short-lived, externally refreshed revocation list.
    revocations_file: PathBuf,
    /// Cached public keys and revocations are shared only within this issuer.
    #[serde(skip)]
    cache: Box<TrustCache>,
}

/// Do not retain a bearer credential on a long-lived socket.
#[derive(Clone)]
pub(crate) struct SessionIdentity {
    /// Subject to charge after tenant and project validation.
    pub subject: String,
    /// Only locally verified access tokens have a renewable status check.
    #[cfg(feature = "responses-websocket-filter")]
    pub(super) lease: Option<Lease>,
}

/// The verified token lifetime, identifier and exact signing key.
#[derive(Clone)]
pub(super) struct Lease {
    /// Exclusive expiration in epoch seconds.
    expires: u64,
    /// Issuer-assigned token ID.
    id: String,
    /// Compare the material too, since issuers can reuse a kid.
    key: Key,
}

/// Reject unsupported critical extensions and embedded keys.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    /// Required access-token type.
    typ: String,
    /// Algorithm must be RS256.
    alg: String,
    /// Trusted key selector.
    kid: String,
}

/// Public verification material from the deployment, never from the client.
#[derive(Clone, Deserialize, PartialEq)]
struct Key {
    /// Key selector.
    kid: String,
    /// Key type.
    kty: String,
    /// Signing algorithm.
    alg: Option<String>,
    /// Intended key use.
    #[serde(rename = "use")]
    purpose: Option<String>,
    /// RSA modulus.
    n: String,
    /// RSA exponent.
    e: String,
}

/// Published signing keys for this issuer.
#[derive(Deserialize)]
struct Jwks {
    /// Verification keys.
    keys: Vec<Key>,
}

/// Only a complete, fresh snapshot authorizes a session.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Revocations {
    /// Must match the configured issuer.
    issuer: String,
    /// Fail closed if refresh stops.
    valid_until: u64,
    /// Individual token revocations.
    jtis: HashSet<String>,
    /// Disable all sessions of a principal.
    subjects: HashSet<String>,
}

/// Required signed fields. Serde rejects duplicate recognized keys.
#[derive(Deserialize)]
struct Claims {
    /// Stable subject within the configured issuer.
    sub: String,
    /// Issuer identifier.
    iss: String,
    /// Audience, either a single string or array.
    aud: Audience,
    /// Issued at.
    iat: u64,
    /// Optional start time.
    nbf: Option<u64>,
    /// Exclusive expiry.
    exp: u64,
    /// Unique token ID.
    jti: String,
    /// Required tenancy claims.
    tenant: String,
    /// Project under the tenant.
    project: String,
    /// Roles for this API.
    roles: Vec<String>,
}

/// Supported audience encodings.
#[derive(Deserialize)]
#[serde(untagged)]
enum Audience {
    /// Single audience.
    One(String),
    /// Set of audiences.
    Many(Vec<String>),
}

/// Each file is refreshed independently. A bad refresh never falls back to
/// stale content. The validity deadline is still checked on every request.
#[derive(Default)]
struct TrustCache {
    /// Parsed key set.
    keys: tokio::sync::Mutex<Option<Snapshot<Jwks>>>,
    /// Parsed revocation index.
    deny: tokio::sync::Mutex<Option<Snapshot<Revocations>>>,
}

impl std::fmt::Debug for TrustCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrustCache").finish_non_exhaustive()
    }
}

/// Metadata and contents of the same opened file.
struct Snapshot<T> {
    /// Detect an atomic rename and in-place updates.
    metadata: std::fs::Metadata,
    /// Bound reuse even on filesystems with coarse timestamps.
    loaded: Instant,
    /// Share parsed results across sockets.
    value: Arc<T>,
}

/// Compare the underlying inode as well as its change timestamp.
#[cfg(unix)]
fn unchanged(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    (a.dev(), a.ino(), a.ctime(), a.ctime_nsec(), a.len(), a.mode())
        == (b.dev(), b.ino(), b.ctime(), b.ctime_nsec(), b.len(), b.mode())
}

/// Disable reuse without Unix metadata.
#[cfg(not(unix))]
fn unchanged(_a: &std::fs::Metadata, _b: &std::fs::Metadata) -> bool {
    // Without a portable stable file identity, always reload.
    false
}

/// Bound reads even during rotation. Check metadata on every revalidation,
/// but parse at most once per second per unchanged file on Unix.
async fn snapshot<T: DeserializeOwned + Send + Sync>(
    path: &Path,
    cache: &tokio::sync::Mutex<Option<Snapshot<T>>>,
) -> Result<Arc<T>> {
    let current = tokio::fs::metadata(path).await?;
    let mut entry = cache.lock().await;
    if let Some(previous) = entry.as_ref()
        && previous.loaded.elapsed() < Duration::from_secs(1)
        && unchanged(&previous.metadata, &current)
    {
        return Ok(Arc::clone(&previous.value));
    }
    *entry = None;
    let file = tokio::fs::File::open(path).await?;
    let metadata = file.metadata().await?;
    let mut bytes = Vec::new();
    file.take(1_048_577).read_to_end(&mut bytes).await?;
    ensure!(bytes.len() <= 1_048_576, "oversize issuer data");
    let value = Arc::new(serde_json::from_slice(&bytes)?);
    *entry = Some(Snapshot {
        metadata,
        loaded: Instant::now(),
        value: Arc::clone(&value),
    });
    drop(entry);
    Ok(value)
}

impl Issuer {
    /// Validate trust configuration without reading secrets or opening files.
    pub fn validate(&self) -> Result<()> {
        let uri = self.issuer.parse::<http::Uri>()?;
        ensure!(
            uri.scheme_str() == Some("https")
                && uri.host().is_some()
                && uri.query().is_none()
                && valid(&self.audience)
                && valid(&self.role)
                && self.jwks_file.is_absolute()
                && self.revocations_file.is_absolute()
                && self.jwks_file != self.revocations_file,
            "invalid issuer policy"
        );
        Ok(())
    }

    /// Require a single, matching RSA signing key.
    async fn key(&self, kid: &str) -> Result<Key> {
        let set = snapshot(&self.jwks_file, &self.cache.keys).await?;
        let mut keys = set.keys.iter().filter(|key| key.kid == kid);
        let key = keys.next().context("unknown issuer key")?;
        ensure!(
            keys.next().is_none()
                && key.kty == "RSA"
                && key.alg.as_deref().is_none_or(|v| v == "RS256")
                && key.purpose.as_deref().is_none_or(|v| v == "sig"),
            "invalid issuer key"
        );
        Ok(key.clone())
    }

    /// Authenticate the compact serialization before reading the payload.
    pub async fn verify(&self, token: &str, tenant: &str, project: &str) -> Result<SessionIdentity> {
        let (signed, signature) = token.rsplit_once('.').context("invalid access token")?;
        let (header, body) = signed.split_once('.').context("invalid token")?;
        let header: Header = serde_json::from_slice(&BASE64.decode(header)?)?;
        ensure!(
            header.alg == "RS256" && header.typ.eq_ignore_ascii_case("at+jwt") && valid(&header.kid),
            "invalid header"
        );
        let key = self.key(&header.kid).await?;
        verify_signature(&key, signed, &BASE64.decode(signature)?)?;
        let claims: Claims = serde_json::from_slice(&BASE64.decode(body)?)?;
        self.validate_claims(&claims, tenant, project)?;
        let lease = Lease {
            key,
            expires: claims.exp,
            id: claims.jti,
        };
        self.check(&claims.sub, &lease).await?;
        Ok(SessionIdentity {
            subject: claims.sub,
            #[cfg(feature = "responses-websocket-filter")]
            lease: Some(lease),
        })
    }

    /// Check resource, role, time and scope before binding the session.
    fn validate_claims(&self, claims: &Claims, tenant: &str, project: &str) -> Result<()> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        let audience = match &claims.aud {
            Audience::One(aud) => aud == &self.audience,
            Audience::Many(auds) => auds.contains(&self.audience),
        };
        ensure!(
            claims.iss == self.issuer
                && audience
                && claims.roles.contains(&self.role)
                && claims.tenant == tenant
                && claims.project == project
                && valid(&claims.sub)
                && valid(&claims.jti)
                && claims.iat <= now
                && claims.nbf.is_none_or(|start| start <= now)
                && now < claims.exp,
            "access denied"
        );
        Ok(())
    }

    /// Recheck even while the client is idle or an inference is in flight.
    pub async fn check(&self, subject: &str, lease: &Lease) -> Result<()> {
        let deny = snapshot(&self.revocations_file, &self.cache.deny).await?;
        let key = self.key(&lease.key.kid).await?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        ensure!(
            now < lease.expires
                && key == lease.key
                && deny.issuer == self.issuer
                && now < deny.valid_until
                && !deny.jtis.contains(&lease.id)
                && !deny.subjects.contains(subject),
            "identity no longer valid"
        );
        Ok(())
    }
}

/// Use the existing OpenSSL provider. Never select a verifier from token data.
fn verify_signature(key: &Key, signed: &str, signature: &[u8]) -> Result<()> {
    let modulus = BigNum::from_slice(&BASE64.decode(&key.n)?)?;
    ensure!((2048..=8192).contains(&modulus.num_bits()), "invalid RSA size");
    let rsa = Rsa::from_public_components(modulus, BigNum::from_slice(&BASE64.decode(&key.e)?)?)?;
    let public = PKey::from_rsa(rsa)?;
    let mut verifier = Verifier::new(MessageDigest::sha256(), &public)?;
    verifier.set_rsa_padding(openssl::rsa::Padding::PKCS1)?;
    ensure!(
        verifier.verify_oneshot(signature, signed.as_bytes())?,
        "invalid signature"
    );
    Ok(())
}
