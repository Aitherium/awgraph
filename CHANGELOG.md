# Changelog — awgraph

All notable changes to awgraph are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- An embedding pass records the space it ran in beside the vector cache
  (`codegraph_embeddings.pkl.space.json`: model, width, query-prefix scheme, lane),
  stamped with the cache's mtime and size. `awgraph stats` prints
  `embedding space: index = ... | active = ... | match: yes|NO|unknown`
  (`embedding_space` in `--json`).
- `AITHER_EMBED_SPACE` (`nomic` | `aither-code-embed`, the platform's switch) is
  honoured: the model asked of a host engine and the code-service lane's model
  follow it, and a nomic model id in the code-embed space is treated as retired
  config. Unset, every default is unchanged. An unknown value raises.

### Changed
- A search across embedding spaces is REFUSED with `EmbeddingSpaceMismatch`
  (`awgraph query` exits 2) instead of answered: the index's recorded model differs
  from the active one, the query vector is not as wide as the index's vectors, or
  the index holds vectors of two widths. The message names both spaces and the
  rebuild (`embed_chunks(force=True)`). Before, a same-width foreign model was
  scored as if comparable, a different width raised numpy's shape error (or,
  without numpy, was scored on a truncated vector).
- An incremental `embed_chunks` refuses to add vectors to an index recorded in
  another space, and never stores a vector whose width differs from the index's.
- An index with no record (written before this release, or by another tool) loads
  as "unknown space": searched as before, checked on vector width only, one warning.

### Fixed
- A query that could not be embedded (lane unreachable, timeout) answered
  keyword-only with nothing logged above debug; it now warns, at most once a
  minute per cause. A detected vLLM counted as "can embed" while no lane embeds
  through one, so every text came back empty without a line; that is logged too.
- `embed_chunks` stats reported the `model` hint (`nomic-embed-text`) even when
  the code-service lane embedded with another model; it reports the lane's model
  and the measured `dim`.

## [1.4.22] - 2026-12-05

### Fixed
- The Qdrant fold converts and upserts in bounded slices (2,000 chunks;
  `AITHER_CODEGRAPH_QDRANT_SLICE` overrides) instead of a whole scope at once.
  A 75,596-chunk index held ~1.9 GB of boxed float lists at the fold's peak.
- `embed_chunks` saves the embedding cache to disk BEFORE the Qdrant fold, so a
  process killed inside the fold keeps the run's vectors and the next pass resumes.

## [1.4.21] - 2026-11-23

### Fixed
- The Qdrant fold no longer runs its CPU-bound `float()` conversion of every
  embedding row on the event loop, and the persist is bounded. The conversion
  now runs through the host offload door (`EventLoopMonitor.offload`), and a
  Qdrant upsert slower than `AITHER_CODEGRAPH_QDRANT_TIMEOUT` (default 20 s) is
  SKIPPED with a counted, throttled warning instead of blocking the caller.
  Before, a dead or slow embedder left the loop sampled inside
  `_persist_to_qdrant` for ~46 minutes, failing every healthcheck on the process.

## [1.4.20] - 2026-11-08

### Added
- `.awgraphignore` at the indexed root (gitignore syntax: `!`, a trailing `/`, a
  leading `/` anchors, `**`) keeps trees out of the code graph that `.gitignore`
  cannot: scratch dirs, backups, vendored mirrors. On the host repo 35,545 chunks.
- Host-wide admission: when a `host_budget.py` gate is found (`AWGRAPH_HOST_BUDGET`,
  or beside the package in a monorepo checkout), `awgraph index` and a query
  worker's load take a ticket from it (declared 4 GB / 3.5 GB) instead of awgraph's
  own commit check, so the host keeps ONE admission ledger; the gate's watchdog may
  shed them at its kill line. Without a gate the 1.4.19 commit check still applies.

### Changed
- `CodeChunk` is slotted: every field lived in an instance dict, ~1.5 KB per chunk
  (~680 MB on 533k chunks). Extra attributes still work (a lazy `__dict__`); the
  chunk cache stores plain rows, so caches load across the change.
- Embedding vectors get a float32 `.npy` sidecar read with mmap
  (`codegraph_embeddings.pkl.<n>.npy` + `.ids.json`, stamped with the pickle's mtime
  and size). The first hydrate of an older cache reads the pickle once and writes
  the sidecar; every later one maps it (on the test root: +233 MB -> +2 MB).

## [1.4.19] - 2026-11-08

### Fixed
- Host memory: a 10.8 GB query worker and a 3.4 GB reindex of the same root ran at
  once with the host at 93-96% commit. `awgraph index` now defers (exit 0, a line
  starting `awgraph index: skipped:`) while the host's commit charge is at or above
  `AWGRAPH_ADMIT_COMMIT_PCT` (default 85; 0 disables) or while another full load of
  the same root holds its lock (`awgraph._admit.FullLoadLock`, an OS file lock beside
  the root's cache that dies with its holder).
- `awgraph query` no longer hydrates embedding vectors when no query lane exists:
  the answer is keyword-only either way, and the vector cache (boxed floats) cost
  ~9 GB transient on the host repo.
- The CLI caps OpenBLAS at 2 threads unless the caller set `OPENBLAS_NUM_THREADS`:
  at its default 24, `import numpy` alone committed 760 MB per process.
- The chunk-cache load frees each serialized row as it builds the chunk and interns
  repeated strings (paths, call targets, imports).
- Generated files are not indexed: lockfiles, `*.min.*`, data files
  (`.json/.jsonl/.csv/...`) over `AWGRAPH_MAX_DATA_BYTES` (1 MiB of characters), and
  `.js/.cjs/.mjs/.css` bundles with a line over `AWGRAPH_MAX_LINE_CHARS` (5000). 32,736 of 532,965 chunks
  (6.1%) on the host repo, most of them in TRACKED files `.gitignore` cannot drop.

 ## [1.4.18] - 2026-11-08
 
## [1.4.18] - 2026-11-08

### Added
- `awgraph query` and the MCP `code_search` tool ask a host-shared graph server
  first (`awgraph.shared`: `GET /v1/codegraph/info`, `POST /v1/codegraph/query`,
  default `http://127.0.0.1:9001`). When a long-running agent daemon already holds a
  warm graph for the same root, the query is answered without loading the index in
  the calling process. Any failure, a different root, or no server falls back to the
  local load. `--local` or `AWGRAPH_SHARED=0` opts out.
- A server that DEFERS its graph load (host memory pressure, another full load of the
  root) answers `503 {"deferred": true, "reason"}`; `query` then exits 2 with the
  reason and `code_search` says the search is deferred. Neither loads the index
  locally in that case: that is the load the server just refused. A server still
  warming past `AWGRAPH_SHARED_WAIT_S` is treated the same way.

## [1.4.17] - 2026-11-07

### Fixed

- Container-detection test docstring no longer names an internal service, so the sdist passes the publish-time moat guard.

## [1.4.16] - 2026-10-31

### Fixed

- **The process guard can no longer be blocked by its own message.** When the caller died
  and left its stderr pipe full and unread, the guard's report blocked on that pipe and the
  process never exited: a `query` held 9.7 GB for 45 minutes past every limit. The guard now
  writes its reason from a side thread, waits at most 0.5 s for it, and exits regardless.

## [1.4.14] - 2026-09-29

### Fixed

- **A full index no longer blocks the event loop.** `index_codebase` ran
  `_backfill_called_by` and `_compute_centrality` synchronously inside the
  coroutine; on a ~28K-chunk graph under a standard GIL interpreter that held
  the loop for >240 s and gunicorn SIGABRTed the genesis worker mid-index. Both
  now run via `asyncio.to_thread`, as the incremental path already did.

## [1.4.12] - 2026-09-23

### Fixed

- **One over-long chunk no longer drops a whole embed batch.** A served embedder
  refuses a request whose longest input overflows its per-slot context, and it
  refuses the whole batch, so every other text in it went unembedded. The
  code-service lane now bisects a batch refused with 400/413/422 and retries a
  lone over-long text truncated to `AITHER_CODEGRAPH_EMBED_RETRY_CHARS`
  (default 400). Transport errors and 5xx are not retried.

## [1.4.11] - 2026-09-21

### Added

- **Call edges for the JavaScript/TypeScript family** (`awgraph/jscalls.py`).
  `.js/.jsx/.mjs/.cjs/.ts/.tsx/.mts/.cts` bodies are scanned for calls after
  comments, string literals and regex literals are blanked out; `${ ... }`
  substitutions inside template literals are treated as code, because they are.
  A definition is never reported as its own caller, and a name that is only
  *mentioned* — in a comment, a message, a regex — never becomes an edge.
  Resolution binds same-file always, and cross-file only when the name is at
  least 3 characters and answers to no more than 12 definitions; anything else
  is reported as an unresolved call rather than guessed at.

  Before this, `callers` on a TypeScript symbol returned a confident negative
  on an index that held both the symbol and every one of its call sites.

- **A symbol/edge sidecar store** (`awgraph/symbols.py`), written beside the
  chunk cache by `index` and rebuilt automatically whenever the cache it was
  derived from changes. `callers` and `calls` answer from it and touch no
  vectors at all. Measured on a 387,098-chunk index: **28–48 s → 0.9–1.2 s**.
  Edge lists are capped per symbol, and a capped answer SAYS it was capped —
  the true count is stored beside the list.

### Changed

- `callers`/`calls` no longer hydrate the embedding cache. On the index above
  that step alone was 34.7 s, in front of a 0.2 s symbol lookup, and no part of
  an edge question reads a vector. `query` and `stats` still hydrate.
- Call edges no longer resolve across language families. A Python function
  calling `render()` used to attach itself as a caller of every `.ts` component
  and every documentation section titled `render`.
- `hybrid_query` collapses results with byte-identical bodies, **before**
  taking the top N, so a file that exists in four copies frees three slots for
  different answers instead of spending four of ten saying one thing. Measured
  on the same index: 71,257 chunks (18%) sit in 29,168 identical-body groups.
- The MCP tools `code_callers`/`code_calls` now share one implementation with
  the CLI (`mcp_server.resolve_edges`), so an agent and a terminal cannot get
  different answers to the same question.

## [1.4.8] - 2026-09-11

### Fixed

- The embed text window now reaches the END of a long preview: head 180 + "..." +
  tail 110 for previews over 600 chars, unchanged below that. Measured on the
  llama-server entrypoint chunk (2,361-char preview): head-only text put the gold
  file at cosine **rank 11** for the question it answers; head+tail put it at
  **rank 4** (+0.021, against a 0.0007 slot margin in that field). An entrypoint's
  discriminating line is its `exec`, and that is at the end. Only long-preview
  chunks change text, so the re-embed is bounded. The window shape lives in
  `_embed_text_for_chunk`, pinned by `tests/test_embed_text_window.py` (the long
  case fails against the old builder by construction; the short case asserts
  byte-identical output so the change cannot quietly re-embed the whole index).

## [1.4.7] - 2026-09-11

### Fixed

- A module-level DATA TABLE now gets its own chunk. `_extract_module` carries every
  top-level constant, but each value is `ast.unparse`d and truncated to 120 chars —
  right for `PORT = 8194`, useless for a registry. Measured on the host index:
  `volunteer_batch_embed` lives at `EarnLedger.py:132` inside `EARN_SOURCES` (a
  ~101-line dict), appeared in NO chunk's text, and the question about it returned ten
  confident wrong results at every fusion weight and in every rerank mode — the answer
  was unindexed, not mis-ranked. Values whose rendered form exceeds
  `_MODULE_TABLE_MIN_CHARS` (600) now become their own `CodeChunk` (preview budget
  4000), named after the assignment target; scalars and dunders are unchanged, so the
  thousands of `X = 1` constants still add nothing.
- A table chunk carries its KEYS first, in the signature and at the head of the
  preview. `embed_chunks` builds its input from `signature + body_preview[:300]`, so a
  2,000-char rendered dict contributes nothing searchable to the vector: the first cut
  of the table chunk (content only) still ranked outside the semantic top-30 for the
  question it answers. Keys are identifier-shaped string literals (`volunteer_batch_embed`,
  `sprite_care` — not prose titles), up to 16, in walk order. Predicted against the live
  386k-chunk matrix: the same question's rank for the chunk goes from outside the top-30
  to **rank 8**.
  Guarded by `tests/test_module_tables.py`, which pins all of it: the old module
  preview does NOT carry the tail; the table chunk does; and the registry key lands
  inside the 300-char window the embedder actually reads (with a fixture shaped like
  `EARN_SOURCES`, key placed past that window, so the test fails if the keys line is
  removed).

## [1.4.6] - 2026-09-10

### Fixed

- Discovery now passes `--hidden` / `--hidden` (fd) so files under dot-directories
  (`.DEPLOYMENT/`, `.github/`, `.claude/`, …) are indexed. Ripgrep and fd both skip
  dot-directories by default, so on the host repo discovery returned 21,510 files and
  ZERO under any dot-directory: a question whose answer is a deploy script could never
  hit, whatever the embedder scored. The exclude list still drops `.git`, `.venv`,
  `.worktrees` and friends. Measured on the host repo: 21,510 → 27,757 discovered files.
  Guarded by `tests/test_discovery.py::test_files_under_dot_directories_are_discovered`.

## [1.4.5] - 2026-09-07

### Fixed

- Publish repair: the v1.4.4 release was refused by the sdist moat guard (a test
  comment named an internal checker rule id), so 1.4.4 never reached PyPI. 1.4.5
  ships the same code with that comment reworded.

## [1.4.4] - 2026-09-07

### Fixed

- Read commands (`query`, `callers`, `calls`, `stats`) now hydrate the persisted
  embedding cache on open. `embed_chunks()` writes vectors to a package-keyed
  `codegraph_embeddings.pkl`, and nothing on the read path opened it: after a
  successful embedding pass `awgraph stats` still reported 0% and `query` ran
  keyword-only forever. Hydration is HMAC-checked, ~3 s for 300k chunks, and a
  missing or tampered cache is logged rather than fatal.

## [1.3.1] - 2026-08-19

### Fixed

- Release repair: the develop merge left 1.3.0 unreleasable; 1.3.1 ships the
  same feature set as a clean release, and the `__version__` literal now agrees
  with pyproject.

## [1.3.0] - 2026-08-19

### Added

- **Multi-language and document indexing** via the new `multilang` extra
  (`pip install awgraph[multilang]`). awgraph was Python-only: it parsed with
  CPython's `ast` and discovered files with `rglob("*.py")`, so every `.ts`,
  `.go`, `.rs`, `.cs` file — and every `.md` — was absent from the index. On a
  mixed repository that is most of the repository, and the failure was SILENT:
  the index built, queries returned, and the answers came from whatever fraction
  of the tree happened to be Python.

  Symbol-bearing languages are chunked by SYMBOL through
  [repowise](https://pypi.org/project/repowise/) (75 extensions, 42 languages),
  whose ids survive a symbol MOVING — which is why the id, not a body hash, is
  what a chunk's identity is derived from. Symbol-less files (markdown,
  asciidoc, json, yaml, toml, ini, csv, html, css, xml, sql) are chunked by
  SECTION: prose by heading, everything else by an overlapping line window.

  Verified end to end rather than asserted — indexing a mixed tree and querying
  it returns `Rollback timeout@RUNBOOK.md`, `validateToken@auth.ts` and
  `StartServer@server.go`.

  The extra is optional and absence is not an error: parsing falls back to
  Python and records `multi-language indexing unavailable` in `parse_errors`,
  so "why is my .ts file missing" has an answer instead of an empty graph.

- **`discover_files(root, extensions=..., exclude_dirs=...)`** — the discovery
  policy is now a parameter. `extensions` defaults to exactly what the parser
  can handle, so discovery and parsing cannot drift into indexing files nothing
  can read. `exclude_dirs=[]` relies on `.gitignore` alone.

### Fixed

- **`.gitignore` was never honoured.** An *include* glob switches ripgrep's
  ignore-file handling OFF, and discovery passed `-g "*.py"` — so every ignored
  build artifact and vendored tree was indexed as source, invisibly, because
  those files genuinely exist. Extensions are now filtered in Python and only
  NEGATED globs are passed.

- **The exclude list excluded nothing** whenever the indexer ran from a
  directory other than the tree being indexed — the normal case for a library.
  ripgrep anchors a glob at the CURRENT WORKING DIRECTORY, not the search root,
  so `!node_modules/**` matched nothing. Now anchored with `**/`.

- **Symbol names carried the indexing machine's directory layout.** repowise
  derives `qualified_name` from the file path, so an absolute path produced
  `C.Users.me.tmp.probe.alpha` instead of `probe.alpha` — unfindable by its own
  name, and a local-path leak into an index that may be shared.

- `code_index` reported "awgraph parses Python only" for every empty result. It
  now distinguishes an empty tree from a missing `multilang` extra, which are
  different problems that previously read identically.

## [1.2.1] - 2026-08-18

### Fixed

- **`awgraph mcp` was broken on every clean install of 1.2.0.** The module was
  written against the `mcp` 1.x server API (`Server` with `@list_tools()` /
  `@call_tool()` decorators), which **2.0 removed** — so `build_server()` raised
  `AttributeError: 'Server' object has no attribute 'list_tools'`. It passed its
  tests locally, where 1.x happened to be installed, and failed for anyone whose
  pip resolved `mcp>=1.0` to 2.0, which by then was everyone.

  Rewritten for the 2.x `MCPServer` API and the dependency **pinned to `mcp>=2.0`**
  so the tested version and the shipped version are the same one. The tests now
  drive the server's own `list_tools()` / `call_tool()` rather than reaching into
  its internal handler registry, which is what coupled them to one SDK generation
  and let a broken build look green.

  Caught by installing the built wheel into a clean venv and running it — the
  check that a source-tree test structurally cannot perform.

## [1.2.0] - 2026-08-18

### Added

- **An MCP server: `awgraph mcp`.** One line of config and any MCP coding agent
  (Claude Code, Cursor, Windsurf, Zed) gains structural code search — symbols,
  signatures, callers and callees — instead of pasting grep output into its own
  context:

      pip install "awgraph[mcp]"
      {"mcpServers": {"awgraph": {"command": "awgraph", "args": ["mcp"]}}}

  Five tools: `code_index`, `code_search`, `code_callers`, `code_calls`,
  `code_stats`. Every design choice fights one failure — an agent that cannot
  tell "nothing matched" from "nothing is indexed" concludes the repository does
  not contain what it is looking for and stops. So an unindexed search names
  `code_index`, an unknown symbol says so, a tree with no Python says so, and
  `code_stats` always reports embedding coverage, saying "keyword-only" at 0%.
  Indexing is never implicit: auto-indexing would turn a missing index into a
  multi-minute pause that reads as a hung tool call.
- **`awgraph.plugins` — the host integration points this package has advertised
  since 1.0.0 while the module did not exist** and `plugins/` was an empty
  directory. `configure(logger_factory=..., async_client=..., embedding_engine=...,
  degradation_registry=...)` lets a host inject its own implementations instead
  of forking the engine. An unknown hook name RAISES rather than being ignored: a
  typo'd `embeddings_engine=` that silently did nothing would look exactly like a
  host that never configured one.

### Changed

- **`import awgraph` is now lazy** (PEP 562). This is not tidiness — it is what
  makes the hooks work at all. The engine snapshots its hooks at import time, and
  the previous eager `from awgraph.graph import ...` in `__init__` meant
  `import awgraph.plugins` loaded the engine BEFORE `configure()` could run.
  Measured: `configure()` returned cleanly and `active_hooks()` reported all four
  installed while the engine was still on httpx with embeddings off. It also
  makes importing the package cheap for anything that only wants the version or
  the plugin surface.

## [1.1.0] - 2026-08-18

### Added

- **A command line interface.** `pip install awgraph` now puts an `awgraph`
  command on PATH: `index`, `query`, `callers`, `calls`, `stats`, `selftest`.
  Until now the only way to use the package was to write async Python, which is
  a higher bar than the tool deserves.
- `awgraph selftest` indexes a throwaway package, retrieves from it, and asserts
  a **control query** (about something absent from the corpus) does not match as
  widely as the real one. Without that control the test passes on a retriever
  that returns everything, which is the failure mode a naive smoke test cannot
  see.
- `--json` on every read command, and meaningful exit codes: 0 success, 1 a real
  negative answer, 2 could not run. A caller can distinguish "nothing matched"
  from "there is no index".
- `awgraph stats` reports embedding coverage unconditionally, including 0%.

### Fixed

- **The index cache no longer writes into the repository being indexed.** It
  previously fell back to `<repo>/Library/Data/codegraph`, which pollutes a
  stranger's checkout and simply fails on a read-only or CI tree. Caches now go
  to `AWGRAPH_CACHE_DIR`, else the platform user-cache directory, keyed by a
  digest of the absolute repo path so two checkouts never share an index.

## [1.0.0] — 2026-08-18

### Added

- **Initial public release** of awgraph as a standalone package
- **CodeGraph engine**: Real AST parsing of Python code into semantic chunks
- **Call graphs**: Automatic extraction of call relationships (what calls what)
- **Hybrid search**: Full-text search (FTS5) + semantic search support (embeddings optional)
- **SQLite backend**: Durable storage with WAL mode for concurrent read access
- **CodeGraphRegistry**: Multi-root indexing with tenant isolation
- **Memory optimization**: Float32 vectors (array('f')) instead of Python lists
- **Optional NumPy support**: Accelerated vector operations when available
- **No external hard dependencies**: httpx only; numpy is optional

### Changed

- **Extracted from AitherOS**: Originally part of AitherOS's CodeGraph faculty
- **Removed AitherOS dependencies**: Dropped internal imports from lib.*, lib.core.*, lib.agents.*
- **Stubbed optional features**: Strata persistence, TLS with internal CA, internal embeddings engine

### Known limitations

- Registry is in-memory only (no Strata persistence)
- Embeddings must be provided externally or via plugin hooks
- No vLLM reranking (disabled in public version)
- No AitherOS infrastructure assumptions (paths, config files, etc.)

### Under the hood

- **4850 lines of core indexing logic** extracted and vetted for public use
- **Minimal base class** (`BaseFacultyGraph`) provides plugin architecture
- **Standard Python logging** instead of internal AitherChronicle
- **Plain httpx** instead of internal AsyncClient (with AitherNet CA)

## Benchmarks (measured 2026-07)

On a ~2,400-chunk internal package (200 commits, 15 sampled, 800 embedded):

| Retriever | Recall@10 | Avg tokens | Notes |
|-----------|-----------|-----------|-------|
| Grep | 0.933 | 350k | Module-level code, comments, strings |
| Graph (semantic) | 0.867 | ~1.5k | Function/method/class bodies only |
| UNION (graph + grep) | 1.000 | ~50k | Graph-first, grep fallback |

Graph and grep are **complementary**, not rivals. Graph excels on intent queries; grep handles structural searches.

## Roadmap (future versions)

- Plugin architecture for custom embeddings (awgraph.plugins)
- Optional Strata persistence for AitherOS deployments
- Support for other languages via parser plugins (Java, Go, Rust, etc.)
- Streaming API for large codebases (100M+ lines)
- GraphQL query interface (optional)

---

For the full history before public release, see TECH_DEBT.md in the AitherOS monorepo.
