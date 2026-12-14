// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Signed gateway `Mcp-Session-Id` values and ended-session tombstones.
//!
//! With `backend_sessions`, the broker only accepts gateway session ids it
//! issued through `initialize` and that no `DELETE` has ended (#2126). An id
//! is `mcp-<payload>.<tag>`: a 16-byte payload (an 8-byte issue sequence
//! number followed by 8 random bytes) and its HMAC-SHA256 tag, both base64url
//! without padding. Verifying the tag needs no per-session state, so
//! `initialize` cannot be used to grow memory.
//!
//! The signing key is drawn from OpenSSL's private generator when the filter is
//! built and never leaves the process. A config reload or restart therefore
//! invalidates every outstanding id: clients get `404` and send a new
//! `initialize`, as the MCP Streamable HTTP transport requires. Several
//! broker replicas behind one address are not supported until session state
//! is shared (#156).
//!
//! `DELETE` records the id's sequence number in a bounded list. When the list
//! is full, the lowest entry is dropped and every id issued up to it is
//! rejected from then on, live or ended. Forgetting state can therefore only
//! end ids, never revive one; a client whose live id expires this way gets
//! `404` and re-initializes.
//!
//! The opt-in resolve-phase mode also MAC-binds each gateway ID to its
//! namespace and authenticated subject (or anonymous scope). The binding is
//! hashed into the tag input and never appears in the ID.

use std::{
    collections::BTreeSet,
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use praxis_ai_apis::hash::{HmacSha256, SHA256_LEN, Sha256, private_random_bytes, random_bytes};
use zeroize::Zeroizing;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Prefix shared with ids issued without `backend_sessions`.
const PREFIX: &str = "mcp-";

/// Separator between the encoded payload and tag.
const SEPARATOR: char = '.';

/// Issue sequence number length, big-endian at the start of the payload.
const SEQUENCE_LEN: usize = 8;

/// Signed payload: sequence number plus random bytes.
const PAYLOAD_LEN: usize = 16;

/// HMAC key length (the SHA-256 block-size guidance: at least the output).
const KEY_LEN: usize = 32;

/// Most ended ids remembered per filter instance.
const MAX_ENDED: usize = 16_384;

// -----------------------------------------------------------------------------
// Types
// -----------------------------------------------------------------------------

/// Signed part of a gateway session id.
type Payload = [u8; PAYLOAD_LEN];
/// Domain separator for gateway sessions scoped to the resolving subject in the resolve/dispatch split.
const RESOLVE_PHASE_NAMESPACE: &[u8] = b"praxis-ai/mcp-broker/resolve-phase/session/v1";

/// How a gateway session's tag is scoped.
#[derive(Clone, Copy)]
enum SessionBinding<'a> {
    /// Existing unbound session behavior.
    Unbound,
    /// Opt-in session bound to the resolving subject, or anonymous.
    ResolvePhase {
        /// Verified subject, when authentication produced one.
        subject_id: Option<&'a str>,
    },
}

/// Ended-session state.
#[derive(Default)]
struct Ended {
    /// Sequence numbers of ended sessions at or above `floor`.
    ended: BTreeSet<u64>,
    /// Ids with a lower sequence number are rejected.
    floor: u64,
}

/// Issues and verifies gateway session ids for one broker filter instance.
pub(crate) struct GatewaySessions {
    /// Ended sessions.
    ended: Mutex<Ended>,
    /// HMAC key, zeroed on drop.
    key: Zeroizing<[u8; KEY_LEN]>,
    /// Ended-list capacity.
    max_ended: usize,
    /// Next issue sequence number.
    next: AtomicU64,
}

/// Why a gateway session id could not be issued.
#[derive(Debug)]
pub(crate) struct IssueError;

impl std::fmt::Display for IssueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("could not issue a gateway session id")
    }
}

impl std::error::Error for IssueError {}

// -----------------------------------------------------------------------------
// GatewaySessions
// -----------------------------------------------------------------------------

impl GatewaySessions {
    /// Draw a fresh signing key.
    ///
    /// # Errors
    ///
    /// Returns [`IssueError`] if OpenSSL's generator cannot supply the key.
    pub(crate) fn new() -> Result<Self, IssueError> {
        Self::with_capacity(MAX_ENDED)
    }

    /// [`Self::new`] with an explicit ended-list capacity.
    fn with_capacity(max_ended: usize) -> Result<Self, IssueError> {
        let mut key = Zeroizing::new([0; KEY_LEN]);
        private_random_bytes(key.as_mut()).map_err(|_error| IssueError)?;
        Ok(Self {
            ended: Mutex::new(Ended::default()),
            key,
            max_ended,
            next: AtomicU64::new(0),
        })
    }

    /// Issue a new gateway session id with the existing unbound semantics.
    ///
    /// # Errors
    ///
    /// Returns [`IssueError`] if the payload or its tag cannot be produced;
    /// the caller must not hand out an unsigned id.
    pub(crate) fn issue(&self) -> Result<String, IssueError> {
        self.issue_with_binding(SessionBinding::Unbound)
    }

    /// Issue an ID bound to the resolving subject, used by the resolve/dispatch split.
    ///
    /// # Errors
    ///
    /// Returns [`IssueError`] if the payload or its tag cannot be produced;
    /// the caller must not hand out an unsigned id.
    pub(crate) fn issue_scoped(&self, subject_id: Option<&str>) -> Result<String, IssueError> {
        self.issue_with_binding(SessionBinding::ResolvePhase { subject_id })
    }

    /// Issue a gateway ID with the requested scope.
    fn issue_with_binding(&self, binding: SessionBinding<'_>) -> Result<String, IssueError> {
        let mut payload: Payload = [0; PAYLOAD_LEN];
        let (sequence, random) = payload.split_at_mut(SEQUENCE_LEN);
        sequence.copy_from_slice(&self.next.fetch_add(1, Ordering::Relaxed).to_be_bytes());
        random_bytes(random).map_err(|_error| IssueError)?;
        let tag = self.tag(&payload, binding)?;
        let mut id = String::with_capacity(PREFIX.len() + 1 + 22 + 43);
        id.push_str(PREFIX);
        URL_SAFE_NO_PAD.encode_string(payload, &mut id);
        id.push(SEPARATOR);
        URL_SAFE_NO_PAD.encode_string(tag, &mut id);
        Ok(id)
    }

    /// Whether `id` was issued by this instance and has not been ended.
    pub(crate) fn is_live(&self, id: &str) -> bool {
        self.is_live_with_binding(id, SessionBinding::Unbound)
    }

    /// Whether `id` belongs to the bound resolving subject and is live.
    pub(crate) fn is_live_scoped(&self, id: &str, subject_id: Option<&str>) -> bool {
        self.is_live_with_binding(id, SessionBinding::ResolvePhase { subject_id })
    }

    /// Verify the configured binding before consulting ended-session state.
    fn is_live_with_binding(&self, id: &str, binding: SessionBinding<'_>) -> bool {
        self.verified_sequence(id, binding)
            .is_some_and(|sequence| self.lock().is_live(sequence))
    }

    /// End a live session, returning `false` when `id` was never issued or
    /// was already ended.
    pub(crate) fn end(&self, id: &str) -> bool {
        self.end_with_binding(id, SessionBinding::Unbound)
    }

    /// End a resolve-phase session only for its bound subject.
    pub(crate) fn end_scoped(&self, id: &str, subject_id: Option<&str>) -> bool {
        self.end_with_binding(id, SessionBinding::ResolvePhase { subject_id })
    }

    /// Record a tombstone only if the session belongs to this binding.
    fn end_with_binding(&self, id: &str, binding: SessionBinding<'_>) -> bool {
        let Some(sequence) = self.verified_sequence(id, binding) else {
            return false;
        };
        let mut state = self.lock();
        if !state.is_live(sequence) {
            return false;
        }
        state.ended.insert(sequence);
        if state.ended.len() > self.max_ended
            && let Some(lowest) = state.ended.pop_first()
        {
            state.floor = lowest.saturating_add(1);
        }
        true
    }

    /// The sequence number of an id whose tag verifies under this instance's
    /// key and `binding`. Malformed ids, wrong scopes, ids signed by another
    /// key, and MAC failures yield `None`.
    fn verified_sequence(&self, id: &str, binding: SessionBinding<'_>) -> Option<u64> {
        let (payload, tag) = id.strip_prefix(PREFIX)?.split_once(SEPARATOR)?;
        let payload: Payload = decode_exact(payload)?;
        let tag: [u8; SHA256_LEN] = decode_exact(tag)?;
        if !self.verify_tag(&payload, &tag, binding) {
            return None;
        }
        let (sequence, _) = payload.split_first_chunk::<SEQUENCE_LEN>()?;
        Some(u64::from_be_bytes(*sequence))
    }

    /// MAC the payload and the optional, hidden policy-session binding.
    fn tag(&self, payload: &Payload, binding: SessionBinding<'_>) -> Result<[u8; SHA256_LEN], IssueError> {
        match binding {
            SessionBinding::Unbound => HmacSha256::mac(self.key.as_ref(), payload).map_err(|_error| IssueError),
            SessionBinding::ResolvePhase { subject_id } => {
                let input = scoped_payload(payload, subject_id);
                HmacSha256::mac(self.key.as_ref(), &input).map_err(|_error| IssueError)
            },
        }
    }

    /// Verify the MAC for the payload and requested scope.
    fn verify_tag(&self, payload: &Payload, tag: &[u8; SHA256_LEN], binding: SessionBinding<'_>) -> bool {
        match binding {
            SessionBinding::Unbound => HmacSha256::verify(self.key.as_ref(), payload, tag).unwrap_or(false),
            SessionBinding::ResolvePhase { subject_id } => {
                let input = scoped_payload(payload, subject_id);
                HmacSha256::verify(self.key.as_ref(), &input, tag).unwrap_or(false)
            },
        }
    }

    /// Lock the ended state, recovering from a poisoned lock: every update
    /// leaves it consistent.
    fn lock(&self) -> MutexGuard<'_, Ended> {
        self.ended.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Append a big-endian `u64` length followed by the supplied bytes.
fn update_framed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update(&u64::try_from(bytes.len()).unwrap_or(u64::MAX).to_be_bytes());
    hasher.update(bytes);
}

/// Combine the signed payload with a hidden, length-framed subject binding.
fn scoped_payload(payload: &Payload, subject_id: Option<&str>) -> [u8; PAYLOAD_LEN + SHA256_LEN] {
    let mut context = Sha256::new();
    update_framed(&mut context, RESOLVE_PHASE_NAMESPACE);
    match subject_id {
        Some(subject_id) => {
            context.update(&[1]);
            update_framed(&mut context, subject_id.as_bytes());
        },
        None => context.update(&[0]),
    }
    let subject_binding = context.finish();

    let mut input = [0; PAYLOAD_LEN + SHA256_LEN];
    input[..PAYLOAD_LEN].copy_from_slice(payload);
    input[PAYLOAD_LEN..].copy_from_slice(&subject_binding);
    input
}

/// Decode unpadded base64url into exactly `N` bytes on the stack.
fn decode_exact<const N: usize>(encoded: &str) -> Option<[u8; N]> {
    // Unpadded base64 carries 6 bits per character.
    if encoded.len() != (N * 8).div_ceil(6) {
        return None;
    }
    // The decoder reserves room for whole 3-byte groups.
    let mut buf = [0; 48];
    let decoded = buf.get_mut(..N.div_ceil(3) * 3)?;
    let len = URL_SAFE_NO_PAD.decode_slice(encoded, decoded).ok()?;
    decoded.get(..len)?.try_into().ok()
}

impl Ended {
    /// Whether an id with `sequence` is neither below the floor nor ended.
    fn is_live(&self, sequence: u64) -> bool {
        sequence >= self.floor && !self.ended.contains(&sequence)
    }
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    #[test]
    fn issued_ids_are_live_and_well_formed() {
        let sessions = GatewaySessions::new().unwrap();
        let id = sessions.issue().unwrap();

        assert!(sessions.is_live(&id), "an issued id is live");
        assert!(id.starts_with(PREFIX), "ids keep the mcp- prefix");
        assert!(
            id.bytes().all(|b| (0x21..=0x7E).contains(&b)),
            "ids are visible ASCII, as the transport requires"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "the same ID is exercised across verification and teardown"
    )]
    fn resolve_phase_ids_are_bound_to_the_trusted_subject() {
        let sessions = GatewaySessions::new().unwrap();
        let alice = sessions.issue_scoped(Some("alice")).unwrap();

        assert!(
            sessions.is_live_scoped(&alice, Some("alice")),
            "the issuing subject can use its gateway session"
        );
        assert!(
            !sessions.is_live_scoped(&alice, Some("bob")),
            "a different authenticated subject cannot use the session"
        );
        assert!(
            !sessions.is_live_scoped(&alice, None),
            "an anonymous request cannot use an authenticated session"
        );
        assert!(
            !sessions.is_live(&alice),
            "legacy validation cannot accept a scoped session"
        );
        assert!(
            !sessions.end_scoped(&alice, Some("bob")),
            "a different subject cannot end the session"
        );
        assert!(
            sessions.is_live_scoped(&alice, Some("alice")),
            "a failed DELETE leaves the owner's session live"
        );
        assert!(
            sessions.end_scoped(&alice, Some("alice")),
            "the authenticated owner can end the session"
        );
        assert!(
            !sessions.is_live_scoped(&alice, Some("alice")),
            "DELETE ends the scoped session"
        );
    }

    #[test]
    fn resolve_phase_anonymous_sessions_are_distinct_from_authenticated_sessions() {
        let sessions = GatewaySessions::new().unwrap();
        let anonymous = sessions.issue_scoped(None).unwrap();
        let authenticated = sessions.issue_scoped(Some("alice")).unwrap();

        assert!(sessions.is_live_scoped(&anonymous, None));
        assert!(!sessions.is_live_scoped(&anonymous, Some("alice")));
        assert!(sessions.is_live_scoped(&authenticated, Some("alice")));
        assert!(!sessions.is_live_scoped(&authenticated, None));
    }

    #[test]
    fn resolve_phase_ended_session_memory_stays_bounded() {
        let sessions = GatewaySessions::with_capacity(1).unwrap();
        let older_live = sessions.issue_scoped(Some("alice")).unwrap();
        let first = sessions.issue_scoped(Some("alice")).unwrap();
        let second = sessions.issue_scoped(Some("alice")).unwrap();
        let newer_live = sessions.issue_scoped(Some("alice")).unwrap();

        assert!(sessions.end_scoped(&first, Some("alice")));
        assert!(sessions.end_scoped(&second, Some("alice")));

        assert_eq!(sessions.lock().ended.len(), 1, "ended-session memory stays capped");
        assert!(
            !sessions.is_live_scoped(&older_live, Some("alice")),
            "forgetting an old tombstone cannot revive earlier sessions"
        );
        assert!(!sessions.is_live_scoped(&first, Some("alice")));
        assert!(!sessions.is_live_scoped(&second, Some("alice")));
        assert!(sessions.is_live_scoped(&newer_live, Some("alice")));
    }

    #[test]
    fn malformed_and_foreign_ids_are_not_live() {
        let sessions = GatewaySessions::new().unwrap();
        let foreign = GatewaySessions::new().unwrap().issue().unwrap();
        let id = sessions.issue().unwrap();
        let (payload, _) = id.split_once(SEPARATOR).unwrap();

        for candidate in [
            "",
            "mcp-",
            "mcp-abc",
            "mcp-abc.def",
            "other-prefix",
            payload,
            &format!("{payload}."),
            &format!("{id}A"),
            &id.replacen(PREFIX, "", 1),
            &foreign,
        ] {
            assert!(!sessions.is_live(candidate), "{candidate:?} must not be live");
        }
    }

    #[test]
    fn ended_ids_are_not_live_and_end_only_once() {
        let sessions = GatewaySessions::new().unwrap();
        let id = sessions.issue().unwrap();
        let other = sessions.issue().unwrap();

        assert!(sessions.end(&id), "the first end succeeds");
        assert!(!sessions.is_live(&id), "an ended id is not live");
        assert!(!sessions.end(&id), "a second end is refused");
        assert!(sessions.is_live(&other), "other ids stay live");
        assert!(!sessions.end("mcp-forged.x"), "a forged id cannot be ended");
    }

    #[test]
    fn full_ended_list_never_revives_an_ended_id() {
        let sessions = GatewaySessions::with_capacity(2).unwrap();
        let ids: [String; 3] = std::array::from_fn(|_| sessions.issue().unwrap());

        for id in &ids {
            assert!(sessions.end(id), "each id ends once");
        }

        let [oldest, middle, newest] = &ids;
        assert!(!sessions.is_live(oldest), "an evicted entry stays ended");
        assert!(!sessions.end(oldest), "an evicted entry cannot be ended again");
        assert!(!sessions.is_live(middle), "newer entries are kept");
        assert!(!sessions.is_live(newest), "the newest entry is kept");
        assert_eq!(sessions.lock().ended.len(), 2, "the list never exceeds capacity");
    }

    #[test]
    fn full_ended_list_expires_live_ids_issued_before_the_evicted_one() {
        let sessions = GatewaySessions::with_capacity(1).unwrap();
        let older_live = sessions.issue().unwrap();
        let first = sessions.issue().unwrap();
        let second = sessions.issue().unwrap();
        let newer_live = sessions.issue().unwrap();

        assert!(sessions.end(&first), "first end succeeds");
        assert!(sessions.end(&second), "second end evicts the first");

        assert!(!sessions.is_live(&older_live), "ids older than an evicted entry expire");
        assert!(!sessions.is_live(&first), "the evicted entry stays ended");
        assert!(sessions.is_live(&newer_live), "ids issued later stay live");
    }
}
