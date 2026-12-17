# Vector Stores endpoint flows

These diagrams trace the [proposed local service](vector-stores.md). The
[route registry](../../apis/src/openai/vector_stores/routes/mod.rs#L118) marks
these endpoints `Passthrough`. The handler supplies a trusted `StateOwner` and
the SQL catalog scopes access by tenant. See the [error mapping](vector-stores.md#errors)
for HTTP status codes and OpenAI error envelopes.

## Stores

### Create a store

`POST /v1/vector_stores`

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant D as SQL catalog

    C->>H: Create settings, optional file IDs<br/>and initial chunking strategy
    H->>S: create with validated settings and file IDs
    S->>D: create_with_files with resolved chunking<br/>and embedding profile
    D->>D: Begin transaction and lock initial source rows<br/>FOR SHARE in ascending file ID order
    D->>D: Insert store with last_active_at null<br/>and derive any deadline from creation time
    D->>D: Check source readiness, expiry and capacity<br/>for all initial files
    alt An initial file is rejected
        D->>D: Roll back the whole create
        D-->>S: Admission error
        S-->>H: Service error
        H-->>C: OpenAI error, 404 for a missing source
    else Admission succeeds
        D->>D: Insert memberships and pending jobs<br/>with effective inputs, then commit
        D-->>S: Store record with counts and status
        S-->>H: StoreInfo
        H-->>C: 200 vector_store
    end
```

A store with initial files starts `in_progress`. An empty store starts `completed`.
The committed jobs follow the [background ingestion flow](#background-ingestion).

### List stores

`GET /v1/vector_stores`

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant D as SQL catalog

    C->>H: before or after, order, limit
    H->>S: list with page options<br/>default to 20 in descending order
    S->>D: list_stores
    D->>D: Resolve cursor in tenant and read adjacent page<br/>ordered by creation time and ID
    D-->>S: Store records and has_more
    S-->>H: ListPage of StoreInfo
    H-->>C: 200 list with data, first_id, last_id and has_more
```

### Retrieve a store

`GET /v1/vector_stores/{vector_store_id}`

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant D as SQL catalog

    C->>H: Store ID
    H->>S: get by store ID
    S->>D: get_store
    D->>D: Read visible store settings, status<br/>and visible attachment aggregates
    alt Store is visible, including expired stores
        D-->>S: Store record with counts and published usage
        S-->>H: StoreInfo
        H-->>C: 200 vector_store
    else Store is missing or inaccessible
        D-->>S: StoreMissing
        S-->>H: StoreNotFound
        H-->>C: 404 OpenAI error
    end
```

### Modify a store

`POST /v1/vector_stores/{vector_store_id}`

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant D as SQL catalog

    C->>H: Store ID and changes to name,<br/>metadata or expires_after
    H->>S: update with supplied changes<br/>null clears a field
    S->>D: update_store
    D->>D: Lock the store and check its status<br/>and existing deadline against catalog time
    alt Already expired or existing deadline reached
        D->>D: Commit expiry if needed without applying changes
        D-->>S: StoreExpired
        S-->>H: StoreExpired
        H-->>C: 400 OpenAI error
    else Store is live
        D->>D: Apply changes and clear or recalculate<br/>the deadline without recording activity
        opt New deadline is at or before catalog time
            D->>D: Mark expired, remove memberships<br/>and retire generations in the same transaction
        end
        D->>D: Commit
        D-->>S: Updated store record
        S-->>H: StoreInfo
        H-->>C: 200 vector_store with final status
    end
```

At or after the existing deadline, clearing or extending the policy returns
[400](../conformance/specs/openai-openapi.yaml#L26765) even if the sweep has
yet to run. If a new policy immediately expires a live store, the update returns
200 with `status: "expired"`. See [store expiry](vector-stores.md#store-expiry).

### Delete a store

`DELETE /v1/vector_stores/{vector_store_id}`

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant D as SQL catalog
    participant W as Reaper
    participant I as VectorIndex

    C->>H: Store ID
    H->>S: delete by store ID
    S->>D: hide_store
    D->>D: Hide store and all memberships,<br/>retire their generations and commit
    par Return after the visibility commit
        D-->>S: Visibility committed
        S-->>H: Success
        H-->>C: 200 vector_store.deleted<br/>with path ID and deleted true
    and Clean up retired generations independently
        loop Each retired generation
            W->>D: Claim cleanup
            D-->>W: Generation and cleanup lease
            W->>I: discard(generation)
            I-->>W: Generation discarded, future writes and seals fenced
            W->>D: finish_cleanup with lease
            D->>D: Verify lease and acknowledge cleanup
        end
    end
```

### Search a store

`POST /v1/vector_stores/{vector_store_id}/search`

`VectorStoreService` calls `Searcher::search` once per request. `DefaultSearcher`
handles any retry and repeats [candidate retrieval and ranking](#candidate-retrieval-and-ranking)
with the new scope.

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant Q as DefaultSearcher
    participant D as SQL catalog

    C->>H: Store ID, query, filters and search options
    H->>S: search with normalized queries and options
    S->>Q: Searcher::search(owner, store, request)
    loop First attempt and one retry if the revision changes
        Q->>D: prepare_search(owner, store, filter)
        D->>D: Check store deadline and read search revision
        D-->>Q: Scope bound to filter and revision,<br/>plus embedding profile
        Q->>Q: Retrieve and rank candidates in scope
        Q->>D: finish_search with owner, scope, hit generations<br/>and revision policy for this attempt
        D->>D: Check deadline and compare search revisions
        alt Revision changed on the first attempt
            D-->>Q: SearchRevisionChanged<br/>retry with a fresh scope
        else Revision matches or this is the retry
            D->>D: Recheck publication, source visibility and filter<br/>for the candidate generations
            D->>D: Commit last_active_at and recompute deadline<br/>even when zero matches survive
            D-->>Q: Eligible generations with current filenames and attributes
        end
    end
    Q->>Q: Join surviving chunks and scores to file metadata<br/>and apply final result limit
    Q-->>S: SearchPage with queries used and matches
    S-->>H: SearchPage
    H-->>C: 200 vector_store.search_results.page<br/>with search_query, data, has_more false and next_page null
```

An expired store yields a 400 during preparation or finalization. Only a
successful finalization records activity. [Search semantics](vector-stores.md#search)

#### Candidate retrieval and ranking

`DefaultSearcher` uses the original queries unless the request enables rewriting.
The queries it embeds also supply `search_query` in the response.

```mermaid
sequenceDiagram
    participant Q as DefaultSearcher
    participant W as Rewriter
    participant E as Embedder
    participant I as VectorIndex
    participant R as Reranker

    opt rewrite_query is true
        Q->>W: rewrite(queries)
        W-->>Q: Rewritten queries
    end
    Q->>E: embed(profile, queries_used)
    E-->>Q: Query vectors
    loop Each query vector
        Q->>I: nearest(scope, vector, candidate limit)
        I-->>Q: Candidates from eligible published generations
    end
    Q->>Q: Deduplicate by generation and chunk ordinal<br/>and keep the best score
    opt Named ranker or auto with a configured Reranker
        Q->>R: rerank(queries_used, ranker, candidates)
        R-->>Q: Reranked candidates
    end
    Q->>Q: Apply score threshold and order by final score<br/>with a stable tie-breaker
```

## Attached files

### Attach a file

`POST /v1/vector_stores/{vector_store_id}/files`

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant D as SQL catalog

    C->>H: Store ID, file_id, optional attributes and chunking
    H->>S: attach with validated input
    S->>D: attach_pending with resolved chunking
    D->>D: Begin transaction and lock the source FOR SHARE<br/>then lock the store FOR UPDATE
    D->>D: Recheck source readiness and both deadlines<br/>then count memberships and enforce capacity and uniqueness
    D->>D: Commit membership and pending job<br/>with effective chunking and embedding profile
    D-->>S: Pending attachment record
    S-->>H: AttachmentInfo
    H-->>C: 200 vector_store.file with status in_progress
```

An invalid source returns 400 on `file_id`. A missing store returns 404.
[Admission and source deletion](vector-stores.md#admission-and-source-deletion)

#### Background ingestion

Once create or attach commits, `IngestionWorker` can claim the job independently
of the HTTP response. It uses the claim's owner to
[download the source file](vector-stores.md#files-http-download). The published
generation serves parsed content and search.
[Ingestion protocol](vector-stores.md#ingestion-and-content)

```mermaid
sequenceDiagram
    participant D as SQL catalog
    participant F as Files API
    participant A as FilesHttpClient
    participant P as FileParser
    participant W as IngestionWorker
    participant K as Chunker
    participant E as Embedder
    participant I as VectorIndex

    W->>D: claim_ingestion
    D-->>W: Fresh generation, lease and pinned inputs
    Note over D,W: The worker calls renew_ingestion throughout the attempt.
    W->>A: get_content(owner, file_id)
    A->>F: GET /v1/files/{file_id}/content
    break Request fails or status is not 200
        A-->>W: Download error
        W->>D: finish_ingestion with retry or failure
    end
    F-->>A: 200 application/octet-stream
    A-->>W: SourceStream
    W->>P: parse(source)
    P-->>W: Stream of text parts
    Note over F,P: The parser pulls bytes through the client on demand.
    W->>K: new(chunking, profile.tokenizer)
    Note over K: Track ordinal and start_byte across parser parts.
    loop Each text part and one final flush
        alt Next text part
            W->>W: Add UTF-8 byte length to parsed_text_bytes
            W->>K: push(part.text)
            K-->>W: Zero or more chunks
        else Download and parser both ended successfully
            W->>K: finish()
            K-->>W: Any remaining chunks
        end
        W->>W: Add number of returned chunks to chunk_count
        loop Each bounded batch of chunks
            W->>E: embed(profile, texts)
            E-->>W: Vectors in input order
            W->>W: Validate vectors and pair with chunks
            W->>I: put_chunks(generation, embedded chunks)
        end
    end
    opt Download, parsing, chunking, embedding and writes succeeded
        W->>I: seal(generation)
        I-->>W: Indexed usage bytes
        W->>W: Build ContentManifest from chunk_count<br/>and parsed_text_bytes
        W->>W: Build Publish with usage_bytes and manifest
    end
    W->>D: finish_ingestion with outcome
    alt Index sealed and publish accepted
        D->>D: Verify current lease, live membership,<br/>source readiness and store deadline
        D->>D: Atomically publish generation and manifest,<br/>mark completed and update file counts, usage and search revision
    else Retry or terminal failure accepted
        D->>D: Retire generation and schedule retry<br/>or mark failed with last_error
    else Lease lost
        D-->>W: LeaseLost
    end
```

### List attached files

`GET /v1/vector_stores/{vector_store_id}/files`

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant D as SQL catalog

    C->>H: Store ID, before or after, order, limit and filter
    H->>S: list_files with page options and status filter
    S->>D: list_attachments
    D->>D: Resolve cursor in tenant and store<br/>and apply status filter to visible memberships
    D->>D: Read adjacent page ordered by creation time and file ID
    D-->>S: Attachment records and has_more
    S-->>H: ListPage of AttachmentInfo
    H-->>C: 200 list with data, first_id, last_id and has_more
```

### Retrieve an attachment

`GET /v1/vector_stores/{vector_store_id}/files/{file_id}`

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant D as SQL catalog

    C->>H: Store ID and file ID
    H->>S: get_file with attachment key
    S->>D: get_attachment
    D->>D: Read visible membership, attributes, chunking<br/>and ingestion state from the catalog
    D-->>S: Attachment record
    S-->>H: AttachmentInfo
    H-->>C: 200 vector_store.file with status,<br/>usage_bytes and last_error
```

### Replace attachment attributes

`POST /v1/vector_stores/{vector_store_id}/files/{file_id}`

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant D as SQL catalog

    C->>H: Store ID, file ID and attributes field
    alt Attributes field is missing or invalid
        H-->>C: 400 OpenAI validation error
    else Attributes field is valid
        H->>S: replace_attributes with object or null
        S->>D: replace_attributes
        D->>D: Replace the whole map or clear it for null<br/>and advance the search revision on change
        D-->>S: Updated attachment record after commit
        S-->>H: AttachmentInfo
        H-->>C: 200 vector_store.file with current attributes
    end
```

Search reads the new attributes from the catalog using the existing embeddings.

### Detach a file

`DELETE /v1/vector_stores/{vector_store_id}/files/{file_id}`

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant D as SQL catalog

    C->>H: Store ID and file ID
    H->>S: detach with attachment key
    S->>D: hide_attachment
    D->>D: Hide membership and retire its generations,<br/>update visible counts, usage and revision, then commit
    D-->>S: Visibility committed
    S-->>H: Success
    H-->>C: 200 vector_store.file.deleted<br/>with file ID and deleted true
    Note over D: Cleanup discards only this membership's<br/>retired generations from the index.
```

### Retrieve parsed file content

`GET /v1/vector_stores/{vector_store_id}/files/{file_id}/content`

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant D as SQL catalog
    participant I as VectorIndex
    participant A as ContentAssembler

    C->>H: Store ID and file ID
    H->>S: content with attachment key
    S->>D: published_content(owner, key)
    D->>D: Check store deadline before attachment lookup,<br/>then check source visibility and publication
    D-->>S: PublishedContent with generation and manifest<br/>or current error
    opt Published generation found
        loop Open the generation and retry if a replacement is found
            S->>I: open_chunks(generation)
            I-->>S: Ordered chunk stream without embeddings<br/>or missing generation
            opt Generation missing before open
                S->>D: published_content(owner, key)
                D-->>S: Current error, same generation<br/>or replacement with its own manifest
            end
        end
    end
    alt Chunk stream is open
        S->>A: assemble(chunks, manifest)
        A-->>S: Stream of text parts
        S-->>H: ContentPage with streaming parts
        H-->>C: 200 vector_store.file_content.page<br/>with opening of data array
        loop As the handler consumes the stream
            I-->>A: Next ordinal, start_byte and text
            A->>A: Check order and skip bytes already emitted
            opt Chunk contributes new bytes
                A-->>H: TextPart with the unseen suffix
                H-->>C: Stream text item into data array
            end
        end
        opt Index stream ends cleanly
            A->>A: Check expected_ordinal against manifest.chunk_count<br/>and next_byte against manifest.parsed_text_bytes
        end
        alt Stream ends and both counts match
            A-->>H: End of text parts
            H-->>C: Finish JSON with has_more false and next_page null
        else Count mismatch, read error or assembly failure
            A-->>H: Backend error
            H-->>C: Terminate response body without closing JSON
        end
    else Reader unavailable
        S-->>H: Current service error<br/>or backend error if still published
        H-->>C: OpenAI error before response headers
    end
```

After open, concurrent cleanup must preserve the reader's view or cause a read
error. Before headers, a missing store or attachment returns 404, and an expired
store or unready attachment returns 400.
See [streaming parsed content](vector-stores.md#streaming-parsed-content) for
the overlap rules and an example.
