# PostgreSQL plugin

The PostgreSQL plugin connects Genkit to PostgreSQL, including Cloud SQL for PostgreSQL. Its `exp` package (`postgresqlx`) stores agent sessions in the database.

> **Building with a coding agent? Install the Genkit Go skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-go
> ```
>
> It teaches your agent the current Genkit Go APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

## Configuration

To use this plugin, first create a `PostgresEngine` instance:

```go
// Create PostgresEngine instance
// with basic authentication
pEngine, err := NewPostgresEngine(ctx,
		WithUser('user'),
		WithPassword('password'),
		WithCloudSQLInstance('my-project', 'us-central1', 'my-instance'),
		WithDatabase('my-database')

// with email authentication
pEngine, err := NewPostgresEngine(ctx,
    WithCloudSQLInstance('my-project', 'us-central1', 'my-instance'),
    WithDatabase('my-database'),
    WithIAMAccountEmail('mail@company.com'))

// with custom pool
pool, err := pgxpool.New(ctx, "add_your_connection_string")
if err != nil {
  return err
}

pEngine, err := NewPostgresEngine(ctx,
    WithDatabase("db_test"),
    WithPool(pool))
```

Then register the plugin when you initialize Genkit:

```go
g, err := genkit.Init(ctx, genkit.WithPlugins(&postgresql.Postgres{Engine: pEngine}))
if err != nil {
    log.Fatal(err)
}
```

## Session store

`postgresqlx.NewPostgresSessionStore` persists agent session snapshots in PostgreSQL through the pool of the plugin registered with `genkit.Init`. It creates its table when the table does not exist, and it delivers status changes over LISTEN/NOTIFY, so background runs and their abort work across instances.

```go
import postgresqlx "github.com/genkit-ai/genkit-go/plugins/postgresql/exp"

engine, err := postgresql.NewPostgresEngine(ctx, postgresql.WithPool(pool))
g, err := genkit.Init(ctx,
	genkit.WithExperimental(),
	genkit.WithPlugins(&postgresql.Postgres{Engine: engine}))
if err != nil {
    log.Fatal(err)
}

store, err := postgresqlx.NewPostgresSessionStore[ChatState](ctx, g)
chatAgent := genkitx.DefineAgent(g, "chat",
	genkitx.InlinePrompt{genkit.WithModelName("googleai/gemini-flash-latest")},
	genkitx.WithSessionStore(store),
)
```

`WithTableName`, `WithSchemaName`, `WithCheckpointInterval`, `WithSnapshotPathPrefix` (per-tenant isolation), and `WithPollInterval` configure it. Connect directly or through a session-mode pooler: a transaction-mode pooler cannot deliver notifications, and subscriptions then rely on the poll. Each store holds one connection for LISTEN while runs are subscribed to it, so share one store among the agents with the same `State` type.
