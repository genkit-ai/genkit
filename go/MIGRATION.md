# Migrating to Genkit Go v2

This guide lists the breaking changes in Genkit Go v2 and how to update your
code for each one.

## Retrievers, indexers, and rerankers are removed

Genkit Go no longer has retriever, indexer, or reranker primitives. Call your
vector store's own client from a flow or a tool, and give the results to the
model as context documents.

Removed from `ai`:

- `Retriever`, `RetrieverAction`, `RetrieverFunc`, `RetrieverActionFunc`,
  `RetrieverArg`, `RetrieverRef`, `RetrieverOptions`, `RetrieverSupports`,
  `RetrieverOption`
- `NewRetriever`, `NewRetrieverAction`, `NewRetrieverRef`, `LookupRetriever`,
  `Retrieve`, `WithRetriever`, `WithRetrieverName`
- `RetrieverRequest`, `RetrieverResponse`, `RerankerRequest`,
  `RerankerResponse`, `RankedDocumentData`, `RankedDocumentMetadata`

Removed from `genkit`: `Retrieve`, `DefineRetriever`, `DefineRetrieverAction`,
and `LookupRetriever`.

Removed from `core/api`: `ActionTypeRetriever` and `ActionTypeIndexer`.

Removed plugins: `alloydb`, `localvec`, `pinecone`, `weaviate`, and
`vertexai/vectorsearch`.

Changed plugins:

- `firebase`: `DefineRetriever` and `RetrieverOptions` are removed. Use the
  client from `(*firebase.Firebase).Firestore` and its `FindNearest` query.
- `postgresql`: the plugin keeps `PostgresEngine`, its options, and the
  session store in `postgresql/exp`. `Config`, `DefineRetriever`, `Retriever`,
  `DocStore`, `InitVectorstoreTable`, the vector index methods on `Postgres`,
  and the distance strategies are removed. For AlloyDB, connect with
  `postgresql.WithPool`.

`ai.Document`, `genkit.Embed`, `ai.WithDocs`, `ai.WithTextDocs`, and
`ai.WithDocsFn` stay. To ground a prompt in your own search, fetch the
documents in `WithDocsFn`:

```go
genkit.DefinePrompt(g, "answer",
	ai.WithDocsFn(func(ctx context.Context, in Question) ([]*ai.Document, error) {
		return myStore.Search(ctx, in.Text, 5)
	}),
	// ...
)
```
