// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Exercise the owner-bound registry through a real SQLite backend.

#![cfg(feature = "sqlite")]

#[cfg(test)]
mod tests {
    use std::{error::Error, slice::from_ref, sync::Arc};

    use praxis_ai_store::{
        ConversationItemRecord, ConversationRecord, OwnerScopedStore, PendingApprovalRecord, ResponseRecord,
        StateOwner, StoreError, StoreRegistry,
    };
    use praxis_ai_store_backends::SqliteResponseStore;
    use serde_json::json;

    /// One populated conversation for the scoped item and metadata tests.
    const CONVERSATION_ID: &str = "conversation";

    /// Bind distinct subjects in the same tenant to the same SQLite database.
    async fn scoped_stores() -> Result<(OwnerScopedStore, OwnerScopedStore), Box<dyn Error>> {
        let store = SqliteResponseStore::new(
            "sqlite::memory:",
            "scoped_responses",
            "scoped_conversations",
            Some("scoped_items"),
            None,
            None,
        )
        .await?;
        let stores = StoreRegistry::new();
        stores.register(&Arc::from("sqlite"), Arc::new(store))?;
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "owner")?;
        let peer = StateOwner::from_trusted_parts("tenant", "issuer", "peer")?;
        Ok((
            stores.get_scoped("sqlite", &owner).ok_or("missing owner store")?,
            stores.get_scoped("sqlite", &peer).ok_or("missing peer store")?,
        ))
    }

    /// One pending approval capturing the target selected for this response.
    fn approval(id: &str) -> PendingApprovalRecord {
        PendingApprovalRecord {
            approval_id: id.to_owned(),
            server_label: "tools".to_owned(),
            tool_name: "lookup".to_owned(),
            arguments: "{}".to_owned(),
            target_fingerprint: "original-target".to_owned(),
        }
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "one transaction is exercised through both owner handles"
    )]
    async fn scoped_response_insert_preserves_the_first_approval() -> Result<(), Box<dyn Error>> {
        let (owner, peer) = scoped_stores().await?;
        let mut response = ResponseRecord {
            id: "response".to_owned(),
            owner: owner.owner().clone(),
            created_at: 1,
            model: "model".to_owned(),
            response_object: json!({"status": "original"}),
            input: json!([]),
            messages: json!([]),
        };
        let original = approval("original");
        let replacement = approval("replacement");
        assert!(matches!(
            peer.persist_response_with_pending_approvals_if_absent(&response, from_ref(&replacement))
                .await,
            Err(StoreError::InvalidInput(_))
        ));
        assert!(
            owner
                .persist_response_with_pending_approvals_if_absent(&response, from_ref(&original))
                .await?
        );

        response.response_object = json!({"status": "replacement"});
        assert!(
            !owner
                .persist_response_with_pending_approvals_if_absent(&response, from_ref(&replacement))
                .await?
        );
        let stored = owner
            .get_response("response")
            .await?
            .ok_or("missing original response")?;
        assert_eq!(stored.response_object, json!({"status": "original"}));
        assert!(peer.get_response("response").await?.is_none());
        let ids = ["original", "replacement"];
        assert_eq!(owner.get_pending_approvals("response", &ids).await?, [original]);
        assert!(peer.get_pending_approvals("response", &ids).await?.is_empty());
        Ok(())
    }

    /// Build the persisted conversation used by the owner-bound item tests.
    fn conversation(owner: &OwnerScopedStore) -> ConversationRecord {
        ConversationRecord {
            conversation_id: CONVERSATION_ID.to_owned(),
            owner: owner.owner().clone(),
            created_at: 1,
            metadata: json!({}),
            messages: json!([]),
        }
    }

    /// Build one item whose owner is inherited from its conversation.
    fn item(owner: &OwnerScopedStore, id: &str, position: i64) -> ConversationItemRecord {
        ConversationItemRecord {
            item_id: id.to_owned(),
            owner: owner.owner().clone(),
            conversation_id: CONVERSATION_ID.to_owned(),
            item_data: json!({"id": id}),
            created_at: 1,
            position,
        }
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "checks stale and foreign mutations against the same cache"
    )]
    async fn scoped_conversation_cache_updates_require_the_owner_and_current_value() -> Result<(), Box<dyn Error>> {
        let (owner, peer) = scoped_stores().await?;
        owner.create_conversation_with_items(&conversation(&owner), &[]).await?;
        let metadata = json!({"topic": "original"});
        let old_messages = json!([{"id": "original"}]);
        let new_messages = json!([{"id": "updated"}]);
        assert!(owner.update_conversation_metadata(CONVERSATION_ID, &metadata).await?);
        assert!(!peer.update_conversation_metadata(CONVERSATION_ID, &json!({})).await?);
        assert!(
            owner
                .update_conversation_messages(CONVERSATION_ID, &old_messages)
                .await?
        );
        assert!(
            !peer
                .update_conversation_messages(CONVERSATION_ID, &new_messages)
                .await?
        );
        assert!(
            !owner
                .compare_and_swap_conversation_messages(CONVERSATION_ID, &json!([]), &new_messages)
                .await?
        );
        assert!(
            !peer
                .compare_and_swap_conversation_messages(CONVERSATION_ID, &old_messages, &new_messages)
                .await?
        );
        assert!(
            owner
                .compare_and_swap_conversation_messages(CONVERSATION_ID, &old_messages, &new_messages)
                .await?
        );

        let stored = owner
            .get_conversation(CONVERSATION_ID)
            .await?
            .ok_or("missing conversation")?;
        assert_eq!(stored.metadata, metadata);
        assert_eq!(stored.messages, new_messages);
        assert!(peer.get_conversation(CONVERSATION_ID).await?.is_none());
        Ok(())
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "checks reads and deletions against one ordered history"
    )]
    async fn scoped_conversation_items_are_ordered_and_invisible_to_a_peer() -> Result<(), Box<dyn Error>> {
        let (owner, peer) = scoped_stores().await?;
        owner.create_conversation_with_items(&conversation(&owner), &[]).await?;
        let first = item(&owner, "first", 0);
        let second = item(&owner, "second", 1);
        owner.create_conversation_items(from_ref(&first)).await?;
        owner
            .create_items_and_sync_messages(CONVERSATION_ID, from_ref(&second))
            .await?;
        assert!(matches!(
            peer.create_conversation_items(from_ref(&second)).await,
            Err(StoreError::InvalidInput(_))
        ));
        let page = owner
            .list_conversation_items(CONVERSATION_ID, Some("first"), 1, true)
            .await?;
        assert_eq!(page.len(), 1);
        assert_eq!(page.first().ok_or("missing second item")?.item_id, "second");
        assert!(
            peer.list_conversation_items(CONVERSATION_ID, None, 2, true)
                .await?
                .is_empty()
        );
        assert_eq!(
            owner
                .get_existing_conversation_item_ids(CONVERSATION_ID, &["second", "absent"])
                .await?,
            ["second"]
        );
        assert!(
            peer.get_existing_conversation_item_ids(CONVERSATION_ID, &["second"])
                .await?
                .is_empty()
        );
        assert!(peer.get_conversation_item(CONVERSATION_ID, "first").await?.is_none());
        assert_eq!(
            owner.conversation_item_position(CONVERSATION_ID, "second").await?,
            Some(1)
        );
        assert_eq!(owner.max_item_position(CONVERSATION_ID).await?, 1);
        assert_eq!(peer.max_item_position(CONVERSATION_ID).await?, 0);
        assert!(peer.conversation_history(CONVERSATION_ID).await?.is_none());
        assert!(!peer.delete_conversation_item(CONVERSATION_ID, "first").await?);
        assert!(owner.delete_conversation_item(CONVERSATION_ID, "first").await?);
        assert_eq!(
            owner.conversation_history(CONVERSATION_ID).await?,
            Some(vec![second.item_data])
        );
        assert!(owner.delete_item_and_sync_messages(CONVERSATION_ID, "second").await?);
        assert_eq!(owner.conversation_history(CONVERSATION_ID).await?, Some(Vec::new()));
        Ok(())
    }

    #[tokio::test]
    async fn scoped_bounded_append_preserves_legacy_history() -> Result<(), Box<dyn Error>> {
        let (owner, _) = scoped_stores().await?;
        let legacy = json!({"id": "legacy"});
        let mut record = conversation(&owner);
        record.messages = json!([legacy]);
        owner.create_conversation_with_items(&record, &[]).await?;

        let appended = item(&owner, "appended", 1);
        let result = owner
            .create_items_and_sync_messages_bounded(CONVERSATION_ID, from_ref(&appended), 0)
            .await;
        assert!(matches!(result, Err(StoreError::PayloadTooLarge)));
        assert_eq!(
            owner.conversation_history(CONVERSATION_ID).await?,
            Some(vec![legacy.clone()])
        );
        let max_append_charge_bytes = 131_072; // 128 KiB pays for item, prefix, and wrapper nodes.
        owner
            .create_items_and_sync_messages_bounded(CONVERSATION_ID, from_ref(&appended), max_append_charge_bytes)
            .await?;
        assert_eq!(
            owner.conversation_history(CONVERSATION_ID).await?,
            Some(vec![legacy, appended.item_data])
        );
        Ok(())
    }
}
