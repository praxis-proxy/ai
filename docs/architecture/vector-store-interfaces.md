# Vector Stores interfaces and dependencies

The diagrams include the proposed option to configure parsed-content storage
per deployment. The full trait signatures are in the [service design](vector-stores.md).

## VectorStoreService

HTTP handlers pass a trusted `StateOwner`. The service uses the catalog for
store and attachment operations, including resolving published content. It
delegates search to `Searcher` with the same owner, store ID, and request.
[Service and response pages](vector-stores.md#service-and-response-pages)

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
        +published_content()
    }

    class ParsedContentStore {
        <<interface>>
        +open()
    }

    class Searcher {
        <<interface>>
        +search(owner, store, request)
    }

    HttpHandlers ..> VectorStoreService
    VectorStoreService ..> VectorStoreCatalog
    VectorStoreService ..> ParsedContentStore : content when configured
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

For each leased generation, the worker opens the source through `FileService`
and passes it to `FileParser`. It feeds successive text parts to one `Chunker`
and calls `Embedder` on bounded batches of chunk text, including any chunks
returned by `finish()`. The worker submits a publish outcome to the catalog
once it has sealed the index and, when configured, the parsed content.
[Ingestion protocol](vector-stores.md#ingestion-and-content)

```mermaid
classDiagram
    direction TB

    class IngestionWorker

    class VectorStoreCatalog {
        <<interface>>
        +claim_ingestion()
        +renew_ingestion()
        +finish_ingestion()
    }

    class FileService {
        <<interface>>
        +content(owner, file_id)
    }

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

    class ParsedContentStore {
        <<interface>>
        +put_part(generation, ordinal, part)
        +seal(generation)
    }

    IngestionWorker ..> VectorStoreCatalog : ingestion lease and outcome
    IngestionWorker ..> FileService : source stream
    IngestionWorker ..> FileParser : text parts
    IngestionWorker ..> Chunker : one per claim
    IngestionWorker ..> Embedder : chunk embeddings
    IngestionWorker ..> VectorIndex : embedded chunks
    IngestionWorker ..> ParsedContentStore : parsed text when configured
```

## Reaper

The reaper claims retired generations from the catalog. Each claim carries the
generation key and a cleanup lease token. The reaper acknowledges the claim
after every applicable backend has discarded its output and fenced future
writes. [Retirement and cleanup](vector-stores.md#ingestion-and-content)

```mermaid
classDiagram
    direction TB

    class Reaper

    class VectorStoreCatalog {
        <<interface>>
        +claim_cleanup(lease_for)
        +finish_cleanup(claim)
    }

    class VectorIndex {
        <<interface>>
        +discard(generation)
    }

    class ParsedContentStore {
        <<interface>>
        +discard(generation)
    }

    Reaper ..> VectorStoreCatalog : claims and acknowledgments
    Reaper ..> VectorIndex : discard indexed chunks
    Reaper ..> ParsedContentStore : generations with parsed content enabled
```
