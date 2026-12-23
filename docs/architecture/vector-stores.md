# OpenAI Vector Stores service design

This proposal covers the twelve store, search, and attached-file operations. One
`VectorStoreService` serves the HTTP handlers and delegates search to a `Searcher`.
The Vector Stores SQL catalog owns membership, job claims, and publication.
One catalog commit publishes a generation for both parsed content reads and
search. File batch endpoints are outside this design.

The Files and Vector Stores catalogs are independent. Neither uses the other's
interfaces or tables. The services communicate over HTTP: `VectorStoreService`
retrieves file metadata to verify access before attaching a file, and
`IngestionWorker` streams the contents from the Files API to build the index.
[API reference](https://developers.openai.com/api/reference/resources/vector_stores/index.md), [Route registry](../../apis/src/openai/vector_stores/routes/mod.rs#L118)

See the [endpoint flows](#vector-stores-endpoint-flows) for requests, responses,
and catalog changes, and the [component interfaces](#vector-stores-interfaces-and-dependencies)
for the service and its workers.

## Handler-facing types

The sketches use Rust-like pseudocode. I/O methods are async and shared traits are
`Send + Sync`. `Stream<T, E>` means an owned, backpressured `BoxStream<'static, Result<T, E>>`.
Timestamps are Unix seconds. Every service call takes a trusted `&StateOwner`. The
catalog scopes access by tenant and records the creating owner for audit. Files already
exposes its public IDs as strings. [Files types](../../apis/src/openai/files/model.rs#L11)

```text
opaque VectorStoreId
type FileId = String
struct AttachmentKey { store_id: VectorStoreId, file_id: FileId }

type Metadata = Map<String, String>
type Attributes = Map<String, AttributeValue>
enum AttributeValue { Text(String), Number(JsonNumber), Boolean(bool) }
enum Change<T> { Unchanged, Clear, Set(T) }

struct ExpirationPolicy { days: IntegerIn<1, 365> }
struct ChunkSizes { max_tokens: IntegerIn<100, 4096>, overlap_tokens: UInt }
enum RequestedChunking { Auto, Static(ChunkSizes) }
enum ReportedChunking { Static(ChunkSizes), Other }

struct CreateStore {
    name: Option<String>
    description: Option<String>
    metadata: Option<Metadata>
    expiration: Option<ExpirationPolicy>
    file_ids: List<FileId>
    chunking: RequestedChunking
}
struct UpdateStore {
    name: Change<String>
    metadata: Change<Metadata>
    expiration: Change<ExpirationPolicy>
}
struct AttachFile {
    file_id: FileId
    attributes: Option<Attributes>
    chunking: RequestedChunking
}

enum StoreStatus { InProgress, Completed, Expired }
enum FileStatus { InProgress, Completed, Failed, Cancelled }
struct FileCounts { in_progress: UInt, completed: UInt, failed: UInt, cancelled: UInt, total: UInt }

struct StoreInfo {
    id: VectorStoreId
    name: String
    description: Option<String>
    metadata: Option<Metadata>
    expiration: Option<ExpirationPolicy>
    created_at: Timestamp
    last_active_at: Option<Timestamp>
    expires_at: Option<Timestamp>
    status: StoreStatus
    file_counts: FileCounts
    usage_bytes: UInt64
}
enum AttachmentState {
    InProgress
    Completed { usage_bytes: UInt64 }
    Failed { last_error: IngestionFailure }
    Cancelled
}
struct AttachmentInfo {
    key: AttachmentKey
    created_at: Timestamp
    attributes: Option<Attributes>
    chunking: Option<ReportedChunking>
    state: AttachmentState
}

struct ListOptions<Id> {
    before: Option<Id>
    after: Option<Id>
    order: Ascending | Descending
    limit: IntegerIn<1, 100>
}
struct ListFiles { page: ListOptions<FileId>, status: Option<FileStatus> }
struct ListPage<T> { items: List<T>, has_more: Bool }
```

| Field | Request and response mapping |
| --- | --- |
| Store name and description | An omitted create name and a cleared update name resolve to `""` under this proposal. Every store response has a string name and `object: "vector_store"`. Preserve a supplied description and emit it when present, as the reference examples do. Create accepts description. Update accepts name, metadata, and expiration. [Create store](https://developers.openai.com/api/reference/resources/vector_stores/methods/create.md), [Modify store](https://developers.openai.com/api/reference/resources/vector_stores/methods/update.md) |
| Metadata and attributes | Validate up to 16 keys, 64 characters per key, and 512 characters per string value. Metadata values are strings. Attributes also accept JSON numbers and booleans. On store update, omission preserves a field and explicit `null` clears it. On attachment update, the decoder requires the `attributes` key. `{}` is invalid, `{"attributes":null}` clears the map, and an object replaces the entire map, including an empty object. Replacement is the proposed local policy. [Update file attributes](https://developers.openai.com/api/reference/resources/vector_stores/subresources/files/methods/update.md) |
| Expiration | Decode and emit `expires_after` as `{anchor: "last_active_at", days}`. Omit an absent policy from the store response. Emit `metadata` and `last_active_at` even when null. |
| Chunking | Default to `Auto`. Its current effective `max_chunk_size_tokens` and `chunk_overlap_tokens` are 800 and 400. For explicit static chunking require both sizes and enforce `overlap_tokens <= floor(max_tokens / 2)`. On store creation the strategy applies only to initial files. Each new attachment reports its resolved static sizes. The read model also represents an omitted strategy or the legacy `{"type":"other"}`. |
| Attachment state | Emit `id = key.file_id`, `vector_store_id = key.store_id`, and `object = "vector_store.file"`. Every state emits `status`, `usage_bytes`, and `last_error`. Completed reports published usage. The other states report zero. Failed supplies its error. The other states emit `last_error: null`. |
| Lists | Default to 20 items in descending order. Resolve cursors within the tenant and, for files, the requested store. Map the file-list query parameter `filter` to `ListFiles.status`. Order by `(created_at, id)`. A `before` request returns the adjacent preceding page in the requested order. Emit `object: "list"`, `data`, and `has_more`. Derive `first_id` and `last_id` from the items, using empty strings for an empty page as Files does. [File list contract](https://developers.openai.com/api/reference/resources/vector_stores/subresources/files/methods/list.md), [Files list mapping](../../apis/src/openai/files/contracts.rs#L375) |

## Service and response pages

```text
type ServiceResult<T> = Result<T, ServiceError>
struct TextPart { text: String }
struct ContentPage { parts: Stream<TextPart, ServiceError> }
struct SearchPage { queries_used: NonEmptyList<String>, matches: List<SearchMatch> }

trait VectorStoreService {
    create(owner: &StateOwner, request: CreateStore) -> ServiceResult<StoreInfo>
    get(owner: &StateOwner, id: &VectorStoreId) -> ServiceResult<StoreInfo>
    list(owner: &StateOwner, options: ListOptions<VectorStoreId>) -> ServiceResult<ListPage<StoreInfo>>
    update(owner: &StateOwner, id: &VectorStoreId, changes: UpdateStore) -> ServiceResult<StoreInfo>
    delete(owner: &StateOwner, id: &VectorStoreId) -> ServiceResult<()>

    attach(owner: &StateOwner, store: &VectorStoreId, request: AttachFile) -> ServiceResult<AttachmentInfo>
    get_file(owner: &StateOwner, key: &AttachmentKey) -> ServiceResult<AttachmentInfo>
    list_files(owner: &StateOwner, store: &VectorStoreId, options: ListFiles) -> ServiceResult<ListPage<AttachmentInfo>>
    replace_attributes(owner: &StateOwner, key: &AttachmentKey, value: Option<Attributes>) -> ServiceResult<AttachmentInfo>
    detach(owner: &StateOwner, key: &AttachmentKey) -> ServiceResult<()>
    content(owner: &StateOwner, key: &AttachmentKey) -> ServiceResult<ContentPage>

    search(owner: &StateOwner, store: &VectorStoreId, request: SearchRequest) -> ServiceResult<SearchPage>
}
```

Delete and detach return after the catalog commits the visibility change. The handler
uses the path ID and emits `deleted: true` with `vector_store.deleted` or
`vector_store.file.deleted`. Detaching preserves the source file and its other memberships.
[Deletion schemas](../conformance/specs/openai-openapi.yaml#L51254), [Detach file](https://developers.openai.com/api/reference/resources/vector_stores/subresources/files/methods/delete.md)

Content and search each produce one JSON page. Both endpoints expose page fields and
neither declares a continuation input. Content streams all ordered parts into the JSON
`data` array. Search returns up to the requested number of matches. The handler writes
the following envelopes, including an empty `data` array when appropriate.
[Parsed content](https://developers.openai.com/api/reference/resources/vector_stores/subresources/files/methods/content.md), [Search](https://developers.openai.com/api/reference/resources/vector_stores/methods/search.md)

```text
ContentPage -> { object: "vector_store.file_content.page",
                 data: [{ type: "text", text }, ...], has_more: false, next_page: null }
SearchPage  -> { object: "vector_store.search_results.page", search_query: queries_used,
                 data: [{ file_id, filename, attributes, score, content: [{ type: "text", text }, ...] }, ...],
                 has_more: false, next_page: null }
```

### Files HTTP client

```text
struct SourceFile { id: FileId, filename: String }
enum FileLookupError { NotFound, Backend(DependencyError) }
type SourceStream = Stream<Bytes, DownloadError>
object FilesHttpClient {
    get_file(owner: &StateOwner, file_id: &FileId) -> Result<SourceFile, FileLookupError>
    get_content(owner: &StateOwner, file_id: &FileId) -> Result<SourceStream, DownloadError>
}
```

`FilesHttpClient` uses `FilteredSubrequestExecutor` for both requests. It stages
the configured [Files cluster](outbound-callouts.md#adding-a-callout), encodes the
file ID as [one path segment](../../apis/src/openai/api_client/url.rs#L58) and
never follows redirects.

- `get_file` sends `GET /v1/files/{file_id}` for [admission](#admission-and-source-deletion).
  Only a `200` [file object](../../apis/src/openai/files/contracts.rs#L288) with the
  requested ID and a filename confirms access. [Files](../filters/apis/openai_files.md)
  returns `404` for missing, inaccessible, unready, deleted or expired files.
- `get_content` sends `GET /v1/files/{file_id}/content` in streaming mode for the
  [ingestion download](#files-http-download).

Each call starts with the request's or ingestion claim's trusted `StateOwner` in
a fresh request context. The outbound chain [projects the owner](../filters/core/project_state_owner_headers.md)
into headers for Files. The Files endpoint authenticates the calling service before
[`state_owner`](../filters/core/state_owner.md) accepts those headers and restores
the tenant context. Jobs retain no client headers or credentials.

## SQL catalog and visibility

The `store` crate owns the catalog trait, its records, and shared value types. The SQL
implementation lives in `store-backends`. The API crate owns the service requests,
responses, and HTTP mapping. In the signatures below, `owner` means `&StateOwner`,
`store` means a store ID, and `key` means an attachment key. Catalog records carry the
fields needed to construct `StoreInfo` and `AttachmentInfo`. `SearchFileInfo` is the
catalog's projection of a visible search hit. The mapper converts records to service
types, just as Files does. [Files mapping](../../apis/src/openai/files/mapping.rs#L4)

```text
opaque GenerationKey        // tenant, store, attachment instance, unique attempt
opaque LeaseToken

struct EmbeddingProfile { id: ProfileId, model: ModelId, dimensions: UInt, tokenizer: TokenizerId }
struct NewAttachment { file_id: FileId, filename: String, attributes: Option<Attributes>, chunking: ChunkSizes }
struct IngestionInput { owner: StateOwner, key: AttachmentKey, chunking: ChunkSizes, profile: EmbeddingProfile }
struct IngestionClaim { generation: GenerationKey, lease: LeaseToken, input: IngestionInput }
struct CleanupClaim { generation: GenerationKey, lease: LeaseToken }
struct ContentManifest { chunk_count: UInt, parsed_text_bytes: UInt64 }
enum IngestionOutcome {
    Publish { usage_bytes: UInt64, manifest: ContentManifest }
    RetryAfter(Duration)
    Fail(IngestionFailure)
}
struct PublishedContent { generation: GenerationKey, manifest: ContentManifest }
enum OnRevisionChange { Retry, ReturnCurrentlyEligible }

object GenerationSource {
    open(&self) -> CatalogResult<Stream<GenerationKey, CatalogError>>
}
object PreparedSearch {
    profile: EmbeddingProfile
    generations(&self) -> &GenerationSource
    finish(self, hits: Set<GenerationKey>, on_change: OnRevisionChange)
        -> CatalogResult<Map<GenerationKey, SearchFileInfo>>
}
trait VectorStoreCatalog {
    create_with_files(owner, store, settings: NewStoreSettings, profile: EmbeddingProfile,
                      files: List<NewAttachment>) -> CatalogResult<StoreRecord>
    get_store(owner, store) -> CatalogResult<StoreRecord>
    list_stores(owner, query: StoreListQuery) -> CatalogResult<RecordPage<StoreRecord>>
    update_store(owner, store, changes: StoreChanges) -> CatalogResult<StoreRecord>
    hide_store(owner, store) -> CatalogResult<()>

    attach_pending(owner, store, file: NewAttachment) -> CatalogResult<AttachmentRecord>
    get_attachment(owner, key) -> CatalogResult<AttachmentRecord>
    list_attachments(owner, store, query: AttachmentListQuery) -> CatalogResult<RecordPage<AttachmentRecord>>
    replace_attributes(owner, key, value: Option<Attributes>) -> CatalogResult<AttachmentRecord>
    hide_attachment(owner, key) -> CatalogResult<()>

    claim_ingestion(lease_for: Duration) -> CatalogResult<Option<IngestionClaim>>
    renew_ingestion(claim: &IngestionClaim, lease_for: Duration) -> CatalogResult<()>
    finish_ingestion(claim: &IngestionClaim, outcome: IngestionOutcome) -> CatalogResult<()>
    published_content(owner, key) -> CatalogResult<PublishedContent>

    prepare_search(owner, store, filter: Option<&AttributeFilter>) -> CatalogResult<PreparedSearch>

    expire_due_stores(limit: UInt) -> CatalogResult<UInt>
    sweep_due_attachments(limit: UInt) -> CatalogResult<UInt>
    claim_cleanup(lease_for: Duration) -> CatalogResult<Option<CleanupClaim>>
    finish_cleanup(claim: &CleanupClaim) -> CatalogResult<()>
}
```

**Aggregates.** Counts describe visible attachments in each state. Their sum is
`total`. Store usage is the sum of their published bytes. A live store with pending
files is `in_progress`. All other live stores are `completed`, including empty stores.
Failed files count toward `file_counts.failed` and store capacity until detached.

### Admission and source deletion

To attach a file, `VectorStoreService` first calls
[`FilesHttpClient::get_file`](#files-http-client) with the caller's trusted
`StateOwner` and `file_id`. Store creation accepts up to
[500 initial file IDs](../conformance/specs/openai-openapi.yaml#L50776) and
requires the same check for each ID. An empty list skips both the lookups and
their timeout.

**Lookup timeout.** For create and attach, the service starts one five-second
timeout when it begins checking files. All metadata lookups share it, including
time spent in the queue. It does not cover request validation or the catalog
transaction, which uses its normal database timeout. The caller's deadline
applies throughout the request.

On the first observed [lookup error](#errors), timeout or client cancellation,
the service stops dispatching, cancels outstanding lookups and skips the catalog
write. A lookup timeout is a backend error.

**Bulk creation.** The service pairs each ID with its original zero-based index
`i` and keeps at most 16 lookups in flight per create request. As each lookup
succeeds, the service saves the result at index `i` and starts the next queued
lookup. It reports the first error without waiting for earlier IDs. A Files 404
sets `error.param` to `file_ids[i]` using the original index, never the
completion order.

The service builds each `NewAttachment` from the returned ID and filename, the
requested attributes and the effective chunk sizes. Only after all lookups
succeed does it call `create_with_files` or `attach_pending`. Each runs one
Vector Stores transaction (on PostgreSQL, [READ COMMITTED](https://www.postgresql.org/docs/current/transaction-iso.html#XACT-READ-COMMITTED)):

1. Insert the new store or lock the tenant's existing store `FOR UPDATE`.
2. In a new statement after locking the store, verify that the store is live at
   [`statement_timestamp()`](https://www.postgresql.org/docs/current/functions-datetime.html#FUNCTIONS-DATETIME-CURRENT)
   and count memberships. Enforce capacity for the whole request and one live
   membership per `(tenant, store, file)`.
3. Insert each membership, including the filename for search, and its pending
   job with the effective chunk sizes and store embedding profile. A rejected
   initial attachment rolls back the whole create.

The lookup verifies access only at that moment. On source deletion or expiry,
we assume Files uses the Vector Stores HTTP API to [detach](#detach-a-file)
existing memberships. Until detach commits, source deletion or expiry alone
does not hide an attachment or its indexed content.

If Files finishes cleanup between lookup and admission, it misses the new
membership. A subsequent download 404 fails ingestion without retry. The
[attachment sweep](#ingestion-deadlines-and-failure-retention) eventually
frees the slot without another call from Files, even if ingestion never starts.

Detach hides one membership, cancels pending ingestion, revokes its lease and
retires its generations. Deleting a store hides it and all its memberships.
Neither operation deletes the source file.

**Tests.** Use a stub Files API to verify the caller's tenant on each lookup and
that a failed lookup leaves no partial create or attachment. After download,
verify that publication, parsed content reads and search make no further Files
requests and that search returns the saved filename.

With 500 IDs, block the first 16 lookups and verify no more start. Return a
404 for index 3 first. Expect `error.param: "file_ids[3]"`, cancellation of
the other 15 requests and no further lookups or catalog call. Repeat with
successes out of order, then stall the remaining requests. Five seconds after
checks began, expect cancellation, a backend error and no catalog call. Verify
the same behavior for a stalled single-file attach. With an earlier caller
deadline, verify that cancellation happens at that deadline.

With a longer caller deadline, finish the lookups just before the timeout and
let the catalog commit after the five-second mark. Verify the write succeeds.
Create an empty store and verify no Files request or lookup timer starts.

Two files competing for the last slot must yield exactly one membership and one
job. Race detach against publication: a revoked lease cannot publish, and a
generation published first must be hidden when detach commits.

### Ingestion deadlines and failure retention

The catalog uses its own clock and two configurable, finite, positive durations:

- **Pending.** At admission, `create_with_files` and `attach_pending` set each
  attachment's `ingestion_deadline = created_at + max_ingestion_lifetime`.
  Queue time, retries and backoff all count. The catalog caps leases and renewals
  at this deadline. At or after it, no new claim, retry or publication is allowed,
  even before the next sweep. The sweep fails overdue jobs with `server_error`
  and the message `Ingestion timed out.`
- **Failed.** On any terminal failure, including a timeout, the catalog marks the
  attachment `failed`, records `last_error` and sets `detach_at` to the time of
  failure plus `failed_attachment_retention`. In the same transaction it ends the
  job, revokes its lease, retires any in-flight generation and updates file counts.
  Clients can inspect `last_error` via `get_file` or `list_files` until detach.
  At or after `detach_at`, the sweep applies the [normal detach transaction](#detach-a-file),
  releasing the slot.

`sweep_due_attachments(limit)` processes due attachments in earliest-deadline
order and returns the number of transitions, up to `limit`. After locking the
store, the catalog rechecks that the store is live and the same attachment
instance is still in the expected state and due. Repeated sweeps cannot reset
retention, fail a completed job or detach a replacement membership.

**Tests.** Delete the source and finish Files cleanup between lookup and commit.
After the download 404, verify that `last_error` is readable and the slot stays
occupied through a sweep just before `detach_at`. Sweep at `detach_at` and verify
that `get_file` returns 404, failed and total counts drop, and the slot is reusable.

Leave one job unclaimed and keep renewing another's lease. At the ingestion
deadline, verify that publication is rejected even before the sweep. Run the
sweep late and verify both attachments become `failed` and receive the full
retention period starting at the sweep.

### Store expiry

The catalog clock supplies `created_at` and `last_active_at`. The catalog adds
the policy's days to `last_active_at` to compute `expires_at`, using `created_at`
while `last_active_at` is null. Without a policy there is no deadline.
[Expiration policies](https://developers.openai.com/api/docs/guides/retrieval#expiration-policies)

Expiry is irreversible. A store is expired if its status is `expired` or it has
a deadline with `expires_at <= now` on the catalog clock. Even before the next
sweep, store reads and lists show `expired` with zero file counts and usage.
The catalog checks expiry before looking up attachments or publishing generations.

The catalog serializes these operations per store. Each checks the current
status and deadline after locking the store, in the same transaction as its writes.

- `update_store` checks expiry before applying any changes. If the store has
  expired, the catalog commits the expiry if needed and returns `StoreExpired`.
  It applies none of the requested changes, including clearing or extending the
  policy. On a live store, clearing the policy removes the deadline. Setting a
  policy uses the existing activity anchor. If the new deadline is already due,
  the catalog commits the changes and expiry together and returns the updated
  `expired` store.
- `PreparedSearch::finish` rejects an expired store. Only a successful search updates
  `last_active_at` and recomputes the deadline, even with zero matches.
- `expire_due_stores(limit)` rechecks each candidate, skips stores already
  marked `expired` or no longer due, and returns the number newly expired, up
  to `limit`. The [`Reaper`](#reaper) schedules this sweep.

The expiry transaction marks the store `expired`, removes its memberships,
cancels pending ingestion and invalidates ingestion leases. It retires published
and in-flight generations for cleanup and advances the search revision once.
The store remains readable and deletable. Source files and their memberships
in other stores are unaffected.

## Ingestion and content

`IngestionWorker` shares `FilesHttpClient`, `FileParser`, and `Embedder` across jobs.
It creates one `Chunker` per claim so chunks can span text part boundaries.

```text
struct Chunk { ordinal: UInt, start_byte: UInt64, text: String }
struct EmbeddedChunk { chunk: Chunk, vector: EmbeddingVector }

struct IngestionWorker {
    catalog: Shared<VectorStoreCatalog>
    files: Shared<FilesHttpClient>
    parser: Shared<FileParser>
    embedder: Shared<Embedder>
    index: Shared<VectorIndex>
}
trait FileParser { parse(source: SourceStream) -> ParseResult<Stream<TextPart, ParseError>> }
object Chunker {
    new(sizes: ChunkSizes, tokenizer: TokenizerId) -> Chunker
    push(text: &str) -> ChunkResult<List<Chunk>>
    finish() -> ChunkResult<List<Chunk>>
}
trait Embedder {
    embed(profile: &EmbeddingProfile, texts: &[&str]) -> EmbeddingResult<List<EmbeddingVector>>
}
trait VectorIndex {
    put_chunks(generation: &GenerationKey, chunks: List<EmbeddedChunk>) -> IndexResult<()>
    seal(generation: &GenerationKey) -> IndexResult<IndexedUsage>
    open_chunks(generation: &GenerationKey) -> IndexResult<Stream<Chunk, IndexError>>
    nearest(source: &GenerationSource, query: &EmbeddingVector, limit: UInt) -> IndexResult<List<Candidate>>
    discard(generation: &GenerationKey) -> IndexResult<()>
}
struct IndexedUsage { bytes: UInt64 }

object ContentAssembler {
    assemble(chunks: Stream<Chunk, IndexError>, manifest: ContentManifest) -> Stream<TextPart, ServiceError>
}
```

The parsed text is the concatenation of `TextPart.text` in parser order, including
whitespace, with no added separators. `Chunker` assigns consecutive ordinals from
zero. Each `Chunk.text` is an exact UTF-8 slice of the parsed text. `start_byte`
is its zero-based byte offset in that text, independent of source file offsets,
token counts, and part boundaries. Chunks start in nondecreasing order and cover
the entire text without gaps. Overlapping ranges contain identical bytes.

1. **Claim a generation.** The catalog durably reserves a fresh generation and lease.
   Reclaiming an expired lease retires its generation in the same transaction. The worker
   renews the lease throughout ingestion. Renewal and the first application of any
   outcome require the current, unexpired lease.
2. **Stream the file.** The worker calls [`FilesHttpClient::get_content`](#files-http-download)
   with the claim's owner and file ID and passes the byte stream to `FileParser::parse`.
   It initializes `Chunker` with the claim's chunk sizes and profile tokenizer.
   For each text part, it adds the UTF-8 byte length to `parsed_text_bytes`
   before calling `push`. Each source token counts once, before chunk overlap,
   against the 5,000,000-token limit.
   [Retrieval limits](https://developers.openai.com/api/docs/guides/retrieval#limits)
3. **Embed and index as chunks arrive.** As `push` returns chunks, the worker sends
   bounded batches of their text to `Embedder::embed` with the claim's profile. It checks for
   one finite vector of the configured dimensions per input, pairs vectors with
   chunks in input order, and calls `VectorIndex::put_chunks` under the same generation.
   Once both the download and parser streams end successfully, the worker calls
   `Chunker::finish` and handles any remaining chunks the same way. The worker
   increments `chunk_count` once per chunk returned by `push` or `finish`.
   Retrying a write leaves the count unchanged.
4. **Seal the index.** After all writes succeed, including the final batch, the worker
   calls `VectorIndex::seal`. A repeated write at the same ordinal must match the
   original offset, text, and vector. The sealed generation is durable, immutable,
   and ready for both ordered reads and similarity search. Sealing returns usage
   for indexed chunk text and embeddings. Repeating a seal returns the same result.
   [Vector store storage](https://developers.openai.com/api/docs/guides/retrieval#pricing)
5. **Publish once.** After sealing, the worker submits both counts in a
   `ContentManifest` alongside the indexed usage. `finish_ingestion(Publish)` checks
   the current lease, live attachment instance, store deadline and
   [ingestion deadline](#ingestion-deadlines-and-failure-retention). It does
   not recheck source visibility.
   One catalog transaction records the outcome, publishes the generation and its
   manifest, updates file counts and indexed usage, and advances the search revision.
   An exact replay of an accepted outcome returns success, even after the lease
   was released. A conflicting replay preserves the recorded outcome. If the commit
   reply is lost, retry the same claim and outcome. A stale claim with no accepted
   outcome returns `LeaseLost`.
   This also fences an old worker after a detach and reattach of the same file.
6. **Retire and clean up.** Retry retires the attempt and schedules a new claim. Terminal
   failure stores `last_error` and retires the attempt. Cleanup acts only on catalog-issued
   claims for retired generations. `VectorIndex::discard` removes the generation and
   fences future writes and seals, even if discard arrived before the first write.
   The reaper acknowledges the discard with `finish_cleanup`, which verifies the
   cleanup lease token. If the reaper stops, its successor can safely repeat the discard.
   An ambiguous publication response alone never authorizes cleanup.

### Files HTTP download

The worker calls [`get_content`](#files-http-client) directly, without repeating
the metadata lookup. If the source disappears before download, the worker handles
the [download failure](#errors) for any still-live attachment.

[Files](../filters/apis/openai_files.md#configuration) enforces the configured
file size limit at upload. Vector Stores applies no separate byte limit to a
ready file. Size the HTTP response limits on both sides of the callout to
accommodate the largest file the worker needs to ingest.

Only a `200` response supplies parser input. The client streams the raw body on
demand, even without `Content-Length`. A parser may finish extracting text before
the source stream ends. Before reporting success, it must consume the source
through clean EOF and propagate any download error. If the [download fails](#errors),
the worker skips sealing and the catalog retires the generation for cleanup.

### Streaming parsed content

`VectorStoreService::content` calls `published_content(owner, key)` to read the
generation and its manifest together from the catalog. It calls
`VectorIndex::open_chunks` before returning `ContentPage`. The index streams every
chunk of that sealed generation once in ascending ordinal order. It reads only
`ordinal`, `start_byte`, and `text` without loading embeddings.

If cleanup wins before open, the service checks the attachment again in the
Vector Stores catalog without calling Files. It returns the current missing,
expired, or unready error, or opens the replacement generation and uses its
manifest. A missing generation that is still published is a backend error.

Once the reader opens, the index must preserve the reader's view of that generation
across concurrent `discard` or report a read error. Cleanup must never cause a
premature clean EOF.

The service passes the chunk stream and the opened generation's manifest to
`ContentAssembler::assemble` to produce `ContentPage.parts`. All index backends
share this adapter. It consumes chunks on demand and retains no prior text.
Concatenating the returned parts reproduces the parsed text exactly, even
when part boundaries differ from the parser's original boundaries.

Each stream starts with `expected_ordinal = 0` and `next_byte = 0`. For every
chunk, the assembler checks and advances the expected ordinal, then computes
`end = start_byte + text.len()` in bytes with checked arithmetic. `next_byte`
tracks the number of bytes emitted.

- If `start_byte > next_byte`, the text has a gap. Fail the stream.
- If `end <= next_byte`, the entire chunk is already covered. Emit nothing.
- Otherwise emit `text[next_byte - start_byte..]` as one `TextPart` and set
  `next_byte = end`.

At EOF, the assembler requires `expected_ordinal == manifest.chunk_count` and
`next_byte == manifest.parsed_text_bytes`. An empty sealed generation opens
successfully. An empty stream yields an empty `data` array only when both
manifest counts are zero.

For example, `"café"` at byte 0 advances `next_byte` to 5. The next chunk
`"é noir"` at byte 3 contributes only `" noir"`. For a generation published
with two chunks and 10 parsed bytes, ending after `"café"` fails both checks.
Returning `"é noi"` as the second chunk passes the chunk count check but
fails the byte count check.

An unexpected ordinal, offset overflow, invalid UTF-8 slice boundary, gap,
count mismatch, or index read failure is a backend error. After HTTP headers
have been sent, the handler terminates the body on error without closing the
JSON page.

## Search

`VectorStoreService::search` passes the trusted owner, store ID, and normalized
request to `Searcher::search` and returns its `SearchPage`. The default implementation,
[`DefaultSearcher`](#defaultsearcher), coordinates the
catalog, embedder, and vector index. Deployments can configure query rewriting and
reranking independently.

```text
enum AttributeFilter {
    Compare { key: String, op: Eq | Ne | Gt | Gte | Lt | Lte, value: AttributeValue }
    Membership { key: String, op: In | Nin, values: List<String | JsonNumber> }
    And(List<AttributeFilter>)
    Or(List<AttributeFilter>)
}
type Score = FiniteNumberInRange<0, 1>
enum Ranker { None, Auto, Default2024_11_15 }
struct SearchRequest {
    queries: NonEmptyList<String>
    filter: Option<AttributeFilter>
    rewrite_query: Bool
    ranker: Ranker
    score_threshold: Score
    max_results: IntegerIn<1, 50>
}
struct Candidate { generation: GenerationKey, chunk: Chunk, score: Score }
struct SearchFileInfo { file_id: FileId, filename: String, attributes: Option<Attributes> }
struct SearchMatch { file: SearchFileInfo, score: Score, content: List<TextPart> }

trait Searcher {
    search(owner: &StateOwner, store: &VectorStoreId, request: SearchRequest) -> ServiceResult<SearchPage>
}
struct DefaultSearcher {
    catalog: Shared<VectorStoreCatalog>
    rewriter: Option<Shared<Rewriter>>
    embedder: Shared<Embedder>
    index: Shared<VectorIndex>
    reranker: Option<Shared<Reranker>>
    limits: SearchLimits
}
trait Rewriter {
    rewrite(queries: &NonEmptyList<String>) -> RewriteResult<NonEmptyList<String>>
}
trait Reranker {
    rerank(queries: &NonEmptyList<String>, ranker: Ranker, candidates: &[Candidate])
        -> RerankResult<List<Score>>
}
```

Decode the wire `query` as one string or an array of strings and normalize it to
`queries`. This proposal treats an empty array as invalid search input. Decode `filters`
into the recursive filter and `max_num_results` into `max_results`. Defaults are 10 results,
`rewrite_query: false`, `ranking_options.ranker: "auto"`, and `ranking_options.score_threshold: 0`.
[Search contract](https://developers.openai.com/api/reference/resources/vector_stores/methods/search.md)

| Request option | `DefaultSearcher` behavior |
| --- | --- |
| `rewrite_query: false` | Use the original queries. |
| `rewrite_query: true` | Call `Rewriter`. If none is configured, return `UnsupportedOption` on `rewrite_query`. |
| `ranker: "none"` | Keep the index scores. |
| `ranker: "auto"` | Use the configured `Reranker` if available. Otherwise keep the index scores. |
| `ranker: "default-2024-11-15"` | Call `Reranker` with the named ranker. If unavailable, return `UnsupportedOption` on `ranking_options.ranker`. |

A deployment that rejects a documented option provides partial search compatibility.

`DefaultSearcher.limits` defaults to 64 queries, 1,024 candidate retrievals per
attempt, and a 2× overfetch multiplier. Each index lookup requests `max_results`
chunks, multiplied by `overfetch_multiplier` only when a reranker will run.
Before preparation and again after rewriting, reject the request if the query
count exceeds `max_queries` or the count times the per-query limit exceeds
`max_candidate_retrievals`. Count duplicates against the budget. A revision
retry reuses the same limits and queries.

1. **Prepare the search.** `DefaultSearcher` calls `VectorStoreCatalog::prepare_search`
   with the owner, store ID, and filter. The catalog returns a request-local
   `PreparedSearch` with the store's embedding profile. It binds the trusted
   tenant, store, filter, and revision privately to the handle without enumerating
   files, recording activity, or holding a transaction open across queries.
2. **Retrieve candidates.** If `rewrite_query` is true, use `Rewriter::rewrite` to
   produce `queries_used`. Otherwise use the original queries. Call `Embedder::embed`
   with the store's profile and those queries, then pass `prepared.generations()`
   to `VectorIndex::nearest` for each vector. The index gets only a read-only
   `GenerationSource`. Each `open()` streams matching published generations from
   a fresh snapshot. The merged candidate count can exceed the final result limit. [Query rewriting and filters](https://developers.openai.com/api/docs/guides/retrieval#query-rewriting)
3. **Rank candidates.** Merge duplicates by `(generation, chunk.ordinal)`, retaining
   the best score. When reranking is enabled, pass `queries_used`, the selected ranker,
   and a read-only slice of the merged candidates to `Reranker::rerank`. It must
   return one score per candidate in input order. A count mismatch fails the search
   before finalization. Apply the threshold to final scores and order by descending
   score with a stable tie-breaker.
4. **Finalize the search.** `DefaultSearcher` consumes the handle with
   `prepared.finish(hit_ids, on_change)`. The catalog uses the original tenant and
   store to recheck the deadline, membership, publication and filter. It returns
   the filename saved at attachment and the current attributes. Neither search
   preparation nor finalization calls Files to recheck source visibility.
   Changes to membership, publication, or filterable attributes advance the revision.
   Updating activity does not advance it. If `finish` reports `SearchRevisionChanged`
   in `Retry` mode, the searcher prepares a new handle and repeats retrieval and
   ranking once. On that attempt `ReturnCurrentlyEligible` returns only hits still
   published and matching the filter, even if the revision changes again. A busy
   store can return fewer hits. The catalog records activity only in the successful
   finish transaction. Attribute changes take effect without re-embedding a file.
5. **Build the page.** `DefaultSearcher` joins the surviving candidates to the
   attachment metadata, applies `max_results`, and returns the matches and `queries_used`
   in `SearchPage`. Each match retains its full chunk text, including any overlap
   with other hits. The handler maps `queries_used` to `search_query`.

### pgvector index

[`PgVectorIndex`](../../store-backends/src/pgvector/mod.rs) uses its own PostgreSQL
pool, TLS settings and versioned tables. Construct it with
`PgVectorIndex::new(index_url, table, tls, pool_config)`. The index borrows a
`GenerationSource` per query, not a catalog or a connection to the catalog database.
The catalog must never reuse generation keys, even after cleanup. Only the index
needs pgvector (with `l2_normalize`); provision the `vector` extension in advance
or allow the index to create it at initialization.

The generation row serializes writes, seals and discards. A seal records the sum of
UTF-8 chunk bytes (including overlap) and four bytes per embedding component. Discard
deletes the chunks and keeps a write fence. An open reader uses a repeatable-read
cursor so that subsequent cleanup cannot truncate its stream.

Each `nearest` call starts with `source.open()`. The catalog checks store liveness
and applies tenant, publication and attribute predicates **before** ranking. The
index checks each batch of generation keys in the same snapshot it uses for ranking.
A missing or not-yet-sealed generation fails the search. Empty seals and concurrent
discards contribute no hits. The index ranks only sealed chunks and merges the exact
top results of bounded batches, breaking ties by generation key and ordinal. The
score is `1 - cosine_distance / 2` (zero for a zero-norm vector). Neither side needs
to buffer the entire set of eligible generations. If the stream fails, the index
returns an error instead of partial results. The two databases need no shared
transaction: sealing precedes publication, and `PreparedSearch::finish` checks
the revision and current eligibility before recording activity.

## Errors

```text
enum ServiceError {
    InvalidField { field: FieldPath, problem: ValidationProblem }
    UnsupportedOption { field: FieldPath }
    StoreNotFound
    AttachmentNotFound
    SourceFileNotFound { field: FieldPath }
    InvalidCursor { side: Before | After }
    StoreExpired
    ContentNotReady { status: FileStatus }
    LimitExceeded { resource: LimitKind }
    Conflict { retry_after: Option<PositiveSeconds> }
    Unavailable
    Backend { operation: Operation, cause: DependencyError }
}
enum CatalogError {
    StoreMissing, AttachmentMissing, InvalidCursor(Before | After)
    StoreExpired, ContentNotReady(FileStatus), LimitExceeded(LimitKind)
    Conflict { retry_after: Option<PositiveSeconds> }
    SearchRevisionChanged, LeaseLost, Backend(DependencyError)
}
enum IngestionFailureCode { UnsupportedFile, InvalidFile, ServerError }
struct IngestionFailure { code: IngestionFailureCode, message: SafeClientMessage }
```

The handler uses the OpenAI error envelope. It puts the wire field path in `error.param`
for validation and unsupported options, for example `file_ids[3]` or `ranking_options.ranker`.
Backend failures use a controlled client message. The persisted attachment `last_error`
has its own code and message. [Files error rendering](../../apis/src/openai/files/handlers.rs#L84)

| Outcome | Public behavior |
| --- | --- |
| Missing store or attachment | Return 404 for a missing or inaccessible store or attachment. |
| Files metadata lookup | Map a Files 404 to `SourceFileNotFound` (404 on `file_ids[i]`) for create or `InvalidField` (400 on `file_id`) for attach. Treat deadline expiry during lookup, transport errors, unexpected statuses and malformed or mismatched responses as backend failures. Discard HTTP error bodies. [Create-store errors](../conformance/specs/openai-openapi.yaml#L26598), [Attach errors](../conformance/specs/openai-openapi.yaml#L27614) |
| Invalid request | Return 400 for invalid fields, attach capacity limits, or an unready attachment on content retrieval. The proposed cursor policy returns 400 naming `before` or `after`. |
| `StoreExpired` | Return 400 for [store updates](../conformance/specs/openai-openapi.yaml#L26765), [attach](../conformance/specs/openai-openapi.yaml#L27614), [detach](../conformance/specs/openai-openapi.yaml#L27816), [attribute updates](../conformance/specs/openai-openapi.yaml#L27926), [content retrieval](../conformance/specs/openai-openapi.yaml#L28017), and [search](../conformance/specs/openai-openapi.yaml#L28083). |
| Access, rate, conflict, or availability | The authorization layer owns the store-update 403. The rate limiter owns 429 and its computed retry delay. For operations with a documented 409, propagate `Retry-After` in positive seconds when a migration supplies a delay. A temporarily unavailable store list returns 503. Backend causes stay internal. [Update authorization](../conformance/specs/openai-openapi.yaml#L26772), [Conflict header](../conformance/specs/openai-openapi.yaml#L27627), [Rate-limit response](../conformance/specs/openai-openapi.yaml#L124652) |
| Files download failure | Retry timeouts, interrupted streams, 429 and 5xx responses within the job budget. Each new claim starts the download from the beginning. Other non-200 responses, including 404 for a missing or inaccessible file, end the job without retry. Permanent or exhausted download failures map to `server_error` for a still-live attachment. Discard HTTP error bodies. |
| Worker failure | An unsupported format maps to `unsupported_file`. Malformed content or a document exceeding the token limit maps to `invalid_file`. Retry transient parser, embedding, or index failures within the job budget. An exhausted dependency failure maps to `server_error`. Persist only controlled messages. Lease loss ends that worker attempt. [File failure codes](../conformance/specs/openai-openapi.yaml#L81653) |

# Vector Stores interfaces and dependencies

Each diagram shows the operations its caller uses. See the
[service design](#openai-vector-stores-service-design) for the full trait signatures.

## VectorStoreService

HTTP handlers pass a trusted `StateOwner`. For [admission](#admission-and-source-deletion),
the service uses `FilesHttpClient` to verify file access before passing the
file ID and filename to `create_with_files` or `attach_pending`.

For [parsed content](#streaming-parsed-content),
the catalog returns the published generation and its `ContentManifest`.
The service opens an ordered stream of chunks without embeddings. The shared
`ContentAssembler` emits non-overlapping text parts and checks the chunk count
and parsed byte length against the manifest at EOF.
The service delegates search to `Searcher` with the same owner, store ID, and
request. [Service and response pages](#service-and-response-pages)

```mermaid
classDiagram
    direction LR

    class HttpHandlers["HTTP handlers"]

    class VectorStoreService {
        <<interface>>
        +create()
        +get()
        +list()
        +update()
        +delete()
        +attach()
        +get_file()
        +list_files()
        +replace_attributes()
        +detach()
        +content()
        +search()
    }

    class FilesHttpClient {
        +get_file(owner, file_id) SourceFile
    }

    class FilesApi["Files API"]

    class VectorStoreCatalog {
        <<interface>>
        +create_with_files()
        +get_store()
        +list_stores()
        +update_store()
        +hide_store()
        +attach_pending()
        +get_attachment()
        +list_attachments()
        +replace_attributes()
        +hide_attachment()
        +published_content(owner, key) PublishedContent
    }

    class VectorIndex {
        <<interface>>
        +open_chunks(generation)
    }

    class ContentAssembler {
        +assemble(chunks, manifest)
    }

    class Searcher {
        <<interface>>
        +search(owner, store, request)
    }

    HttpHandlers ..> VectorStoreService
    VectorStoreService ..> FilesHttpClient : verify access on create and attach
    FilesHttpClient ..> FilesApi : GET /v1/files/{file_id}
    VectorStoreService ..> VectorStoreCatalog
    VectorStoreService ..> VectorIndex : ordered chunks
    VectorStoreService ..> ContentAssembler : stream text parts
    VectorStoreService ..> Searcher : search
```

## DefaultSearcher

`DefaultSearcher` implements `Searcher`. It prepares and finalizes each attempt
through the catalog, embeds the queries, and retrieves candidates from the
vector index. A deployment can supply a `Rewriter`, a `Reranker`, both, or
neither. [Search protocol](#search)

```mermaid
classDiagram
    direction LR

    class Searcher {
        <<interface>>
        +search(owner, store, request)
    }

    class DefaultSearcher

    class VectorStoreCatalog {
        <<interface>>
        +prepare_search(owner, store, filter)
    }

    class PreparedSearch {
        +profile
        +generations()
        +finish(hits, on_change)
    }

    class GenerationSource {
        +open()
    }

    class Rewriter {
        <<interface>>
        +rewrite(queries)
    }

    class Embedder {
        <<interface>>
        +embed(profile, texts)
    }

    class VectorIndex {
        <<interface>>
        +nearest(source, query, limit)
    }

    class Reranker {
        <<interface>>
        +rerank(queries, ranker, candidates)
    }

    Searcher <|.. DefaultSearcher
    VectorStoreCatalog ..> PreparedSearch : creates
    PreparedSearch *-- GenerationSource
    VectorIndex <|.. PgVectorIndex
    PgVectorIndex ..> GenerationSource : opens per query
    DefaultSearcher ..> VectorStoreCatalog : prepare attempt
    DefaultSearcher ..> PreparedSearch : finish once
    DefaultSearcher ..> Rewriter : optional query rewriting
    DefaultSearcher ..> Embedder : query embeddings
    DefaultSearcher ..> VectorIndex : eligible candidates
    DefaultSearcher ..> Reranker : optional reranking
```

## IngestionWorker

The worker calls [`FilesHttpClient`](#files-http-download) with
the claim's owner and file ID, then passes the response byte stream to `FileParser`.
One `Chunker` assigns each chunk an ordinal and `start_byte` across successive
text parts. The worker counts parsed bytes and chunks as it processes the file,
including chunks returned by `finish()`. It embeds and indexes bounded batches.
The worker groups both counts in a `ContentManifest`. After sealing the index,
it submits the manifest and indexed usage to the catalog for publication.
[Ingestion protocol](#ingestion-and-content)

```mermaid
classDiagram
    direction TB

    class IngestionWorker

    class VectorStoreCatalog {
        <<interface>>
        +claim_ingestion()
        +renew_ingestion()
        +finish_ingestion(claim, outcome)
    }

    class FilesHttpClient {
        +get_content(owner, file_id) SourceStream
    }

    class FilesApi["Files API"]

    class FileParser {
        <<interface>>
        +parse(source)
    }

    class Chunker {
        +new(sizes, tokenizer)
        +push(text)
        +finish()
    }

    class Embedder {
        <<interface>>
        +embed(profile, texts)
    }

    class VectorIndex {
        <<interface>>
        +put_chunks(generation, chunks)
        +seal(generation)
    }

    IngestionWorker ..> VectorStoreCatalog : ingestion lease and outcome
    IngestionWorker ..> FilesHttpClient : source byte stream
    FilesHttpClient ..> FilesApi : GET /v1/files/{file_id}/content
    IngestionWorker ..> FileParser : text parts
    IngestionWorker ..> Chunker : one per claim
    IngestionWorker ..> Embedder : chunk embeddings
    IngestionWorker ..> VectorIndex : embedded chunks
```

## Reaper

On each scheduled tick, `Reaper` calls `expire_due_stores(limit)` and
`sweep_due_attachments(limit)` even when no cleanup claims are pending. The
catalog applies [store expiry](#store-expiry), then enforces [ingestion deadlines
and failure retention](#ingestion-deadlines-and-failure-retention).

`Reaper` claims retired generations separately. Each claim carries the generation
key and a cleanup lease token. The worker acknowledges the claim after the
index discards the generation and fences future writes and seals.
During discard, the index must preserve each [open reader's view](#streaming-parsed-content)
or report a read error.
[Retirement and cleanup](#ingestion-and-content)

```mermaid
classDiagram
    direction TB

    class Reaper

    class VectorStoreCatalog {
        <<interface>>
        +expire_due_stores(limit)
        +sweep_due_attachments(limit)
        +claim_cleanup(lease_for)
        +finish_cleanup(claim)
    }

    class VectorIndex {
        <<interface>>
        +discard(generation)
    }

    Reaper ..> VectorStoreCatalog : scheduled expiry and cleanup claims
    Reaper ..> VectorIndex : discard indexed chunks
```

# Vector Stores endpoint flows

These diagrams trace the [proposed local service](#openai-vector-stores-service-design). The
[route registry](../../apis/src/openai/vector_stores/routes/mod.rs#L118) marks
these endpoints `Passthrough`. The handler supplies a trusted `StateOwner` and
the SQL catalog scopes access by tenant. See the [error mapping](#errors)
for HTTP status codes and OpenAI error envelopes.

## Stores

### Create a store

`POST /v1/vector_stores`

The service [checks access](#admission-and-source-deletion) to all initial files
before opening the catalog transaction.

```mermaid
sequenceDiagram
    actor C as Client
    participant H as HTTP handler
    participant S as VectorStoreService
    participant A as FilesHttpClient
    participant F as Files API
    participant D as SQL catalog

    C->>H: Create settings, optional file IDs<br/>and initial chunking strategy
    H->>S: create with validated settings and file IDs
    opt Initial file IDs supplied
        S->>S: Start one five-second timeout for all lookups<br/>subject to the caller's earlier deadline
    end
    loop While initial files remain unverified
        S-)A: Fill free slots (up to 16 in flight)<br/>get_file(owner, file_ids[i])
        A-)F: GET /v1/files/{file_id}
        opt A lookup finishes before the deadline
            F-->>A: File metadata or error
            A-->>S: Next result for original index i
        end
        break First lookup error or timeout
            S->>S: Stop dispatching lookups
            S->>A: Cancel outstanding HTTP lookups for this create
            S-->>H: SourceFileNotFound on file_ids[i] or backend error
            H-->>C: OpenAI error, 404 for a missing initial file
        end
        S->>S: Save verified file at index i
    end
    S->>D: create_with_files with verified IDs and filenames,<br/>resolved chunking and embedding profile
    D->>D: Begin transaction and insert store with last_active_at null<br/>Derive any deadline from creation time
    D->>D: Check capacity and uniqueness for all initial files
    alt An initial attachment is rejected
        D->>D: Roll back the whole create
        D-->>S: Admission error
        S-->>H: Service error
        H-->>C: OpenAI error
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
200 with `status: "expired"`. See [store expiry](#store-expiry).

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
with a new `PreparedSearch`.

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
        D-->>Q: PreparedSearch with profile, generation source and finalizer
        Q->>Q: Retrieve and rank using prepared.generations()
        Q->>D: prepared.finish(hit_ids, on_change)
        D->>D: Check deadline and compare search revisions
        alt Revision changed on the first attempt
            D-->>Q: SearchRevisionChanged<br/>prepare a new handle
        else Revision matches or this is the retry
            D->>D: Recheck membership, publication and filter<br/>for the candidate generations
            D->>D: Commit last_active_at and recompute deadline<br/>even when zero matches survive
            D-->>Q: Eligible generations with saved filenames and current attributes
        end
    end
    Q->>Q: Join surviving chunks and scores to file metadata<br/>and apply final result limit
    Q-->>S: SearchPage with queries used and matches
    S-->>H: SearchPage
    H-->>C: 200 vector_store.search_results.page<br/>with search_query, data, has_more false and next_page null
```

An expired store yields a 400 at preparation, stream open, or finalization.
Only successful finalization records activity. [Search semantics](#search)

#### Candidate retrieval and ranking

`DefaultSearcher` uses the original queries unless the request enables rewriting.
The queries it embeds also supply `search_query` in the response.

```mermaid
sequenceDiagram
    participant Q as DefaultSearcher
    participant W as Rewriter
    participant E as Embedder
    participant I as VectorIndex
    participant G as GenerationSource
    participant R as Reranker

    Q->>Q: Select reranker and check query count and retrieval budget
    opt rewrite_query is true
        Q->>W: rewrite(queries)
        W-->>Q: Rewritten queries
        Q->>Q: Recheck both limits
    end
    Q->>E: embed(profile, queries_used)
    E-->>Q: Query vectors
    loop Each query vector
        Q->>I: nearest(prepared.generations(), vector, candidate limit)
        I->>G: open()
        G-->>I: Eligible generations from a fresh snapshot
        I-->>Q: Candidates from eligible published generations
    end
    Q->>Q: Deduplicate by generation and chunk ordinal<br/>and keep the best score
    opt Named ranker or auto with a configured Reranker
        Q->>R: rerank(queries_used, ranker, candidates)
        R-->>Q: One score per candidate in input order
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
    participant A as FilesHttpClient
    participant F as Files API
    participant D as SQL catalog

    C->>H: Store ID, file_id, optional attributes and chunking
    H->>S: attach with validated input
    S->>S: Start a five-second lookup timeout<br/>subject to the caller's earlier deadline
    S->>A: get_file(owner, file_id)
    A->>F: GET /v1/files/{file_id}
    alt Lookup deadline reached
        S->>A: Cancel the lookup
    else Files responds
        F-->>A: File metadata or error
        A-->>S: SourceFile or lookup error
    end
    break Lookup failed or timed out
        S-->>H: InvalidField or backend error
        H-->>C: OpenAI error, 400 on file_id for a missing file
    end
    S->>D: attach_pending with verified ID and filename,<br/>attributes and resolved chunking
    D->>D: Begin transaction and lock the store FOR UPDATE
    D->>D: Check store deadline, capacity and uniqueness
    D->>D: Commit membership with filename and pending job<br/>with effective chunking and embedding profile
    D-->>S: Pending attachment record
    S-->>H: AttachmentInfo
    H-->>C: 200 vector_store.file with status in_progress
```

An invalid source returns 400 on `file_id`. A missing store returns 404.
[Admission and source deletion](#admission-and-source-deletion)

#### Background ingestion

Once create or attach commits, `IngestionWorker` can claim the job independently
of the HTTP response. It uses the claim's owner to
[download the source file](#files-http-download). The published
generation serves parsed content and search.
[Ingestion protocol](#ingestion-and-content)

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
        D->>D: Verify current lease, live membership,<br/>store deadline and ingestion deadline
        D->>D: Atomically publish generation and manifest,<br/>mark completed and update file counts, usage and search revision
    else Retry or terminal failure accepted
        D->>D: Retire generation and schedule retry<br/>or mark failed with last_error and detach_at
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
    D->>D: Hide membership, cancel pending job and revoke lease
    D->>D: Retire generations, update counts, usage and revision, then commit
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
    D->>D: Check store deadline before attachment lookup,<br/>then check live membership and publication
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
See [streaming parsed content](#streaming-parsed-content) for
the overlap rules and an example.
