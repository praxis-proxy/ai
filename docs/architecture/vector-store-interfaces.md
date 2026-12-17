# Vector Stores interfaces and dependencies

Each diagram shows the operations its caller uses. See the
[service design](vector-stores.md) for the full trait signatures.

## VectorStoreService

HTTP handlers pass a trusted `StateOwner`. The catalog coordinates
`create_with_files` and `attach_pending` with `FileCatalog::mark_for_deletion`
and `FileCatalog::mark_expired_for_deletion` through
[locks on the same source rows](vector-stores.md#admission-and-source-deletion).

For [parsed content](vector-stores.md#streaming-parsed-content),
the catalog returns the published generation and its `ContentManifest`.
The service opens an ordered stream of chunks without embeddings. The shared
`ContentAssembler` emits non-overlapping text parts and checks the chunk count
and parsed byte length against the manifest at EOF.
The service delegates search to `Searcher` with the same owner, store ID, and
request. [Service and response pages](vector-stores.md#service-and-response-pages)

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
    VectorStoreService ..> VectorStoreCatalog
    VectorStoreService ..> VectorIndex : ordered chunks
    VectorStoreService ..> ContentAssembler : stream text parts
    VectorStoreService ..> Searcher : search
```

## DefaultSearcher

`DefaultSearcher` implements `Searcher`. It prepares and finalizes each attempt
through the catalog, embeds the queries, and retrieves candidates from the
vector index. A deployment can supply a `Rewriter`, a `Reranker`, both, or
neither. [Search protocol](vector-stores.md#search)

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
        +finish_search(owner, scope, hits, on_change)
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
        +nearest(scope, query, limit)
    }

    class Reranker {
        <<interface>>
        +rerank(queries, ranker, candidates)
    }

    Searcher <|.. DefaultSearcher
    DefaultSearcher ..> VectorStoreCatalog : scope and eligibility
    DefaultSearcher ..> Rewriter : optional query rewriting
    DefaultSearcher ..> Embedder : query embeddings
    DefaultSearcher ..> VectorIndex : scoped candidates
    DefaultSearcher ..> Reranker : optional reranking
```

## IngestionWorker

The worker calls [`FilesHttpClient`](vector-stores.md#files-http-download) with
the claim's owner and file ID, then passes the response byte stream to `FileParser`.
One `Chunker` assigns each chunk an ordinal and `start_byte` across successive
text parts. The worker counts parsed bytes and chunks as it processes the file,
including chunks returned by `finish()`. It embeds and indexes bounded batches.
The worker groups both counts in a `ContentManifest`. After sealing the index,
it submits the manifest and indexed usage to the catalog for publication.
[Ingestion protocol](vector-stores.md#ingestion-and-content)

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

On each scheduled tick, `Reaper` calls `expire_due_stores(limit)` even when no
cleanup claims are pending. The catalog applies the same [store expiry](vector-stores.md#store-expiry)
transition as `update_store`.

`Reaper` claims retired generations separately. Each claim carries the generation
key and a cleanup lease token. The worker acknowledges the claim after the
index discards the generation and fences future writes and seals.
During discard, the index must preserve each [open reader's view](vector-stores.md#streaming-parsed-content)
or report a read error.
[Retirement and cleanup](vector-stores.md#ingestion-and-content)

```mermaid
classDiagram
    direction TB

    class Reaper

    class VectorStoreCatalog {
        <<interface>>
        +expire_due_stores(limit)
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
