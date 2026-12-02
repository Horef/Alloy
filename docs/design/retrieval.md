# 8. Retrieval (`retrieval.py`)
Status: current (verified 2026-12-02)

Part of the Alloy design reference; index and invariants in [../ARCHITECTURE.md](../ARCHITECTURE.md). Citations such as [R1] are listed in [references.md](references.md).

Retrieval is used wherever evidence must be found *for a specific question* rather than for a topic:
the completeness check, corpus-wide boundary checks, reground, broad-question support checks, and
reviewer source hints.

- **Lexical:** Okapi BM25 [R9] (k1 = 1.5, b = 0.75) over tokens produced by the same Hebrew
  normalization as the graph. Attached prefixes are tolerated only against an attested bare word: a
  document indexes each prefixed token's candidate stems as marked terms, and a query adds its own
  stems plus a marked copy of each token. So `לעובד` matches `עובד` in either direction, while `הורה`
  and `מורה`, which only share the remainder `ורה`, do not match. IDF keeps frequent function words
  from dominating.
- **Dense (optional):** when `embedding_model` is set, chunks and queries are embedded and ranked by
  cosine similarity [R26]. Vectors default to 768 dimensions; Gemini embedding models are trained so
  truncated vectors keep most of their quality (Matryoshka representations [R11]), which keeps the
  cache and similarity checks light. Vectors are scaled to length 1 once and held as float32
  `array('f')`, so each similarity is a plain dot product (equal to the cosine); the on-disk cache
  keeps the raw rounded vectors.
- **Fusion:** reciprocal rank fusion, `score = Σ 1 / (60 + rank)`, with k = 60 as in the original
  paper [R10]. RRF needs no score calibration between BM25 and cosine, which is why it is the standard
  way to combine them.
- **Failure mode:** an embedding call is retried (3 attempts, growing pause) before it counts as a
  failure; a persistent one logs a warning and falls back to lexical ranking (and lexical-only
  duplicate checks) for the rest of the run, and never fails generation. Because the fallback changes
  results, `generation_diagnostics.json` records it under `degraded` (`dense_retrieval_disabled`,
  `semantic_dedup_disabled`, each with the error type), and so does the run manifest.

Embeddings are cached in `<cache>/embeddings/<identity>.jsonl`, keyed by the SHA-256 of the text, in
a file whose name encodes model, dimensions, transport, and endpoint.

The same normalization powers near-duplicate detection: `token_similarity` equates a prefixed token
with a bare token present in either question (`השכר` with `שכר`), and two questions are duplicates
when that token Jaccard is ≥ 0.78 (lexical) or, with
embeddings, cosine ≥ `semantic_duplicate_threshold` (0.92). Jaccard over token sets is the classic
resemblance measure [R27]; removing near-duplicates matters because a benchmark that repeats one
question in five wordings over-weights that fact [R17].

## 8.2 Hebrew text rules (`hebrew_text.py`)

One leaf module (it imports nothing else from `chatbot_eval`; a test enforces that) owns every rule
about what "the same Hebrew word" means, so retrieval, the graph, generation, rule checks and the
evaluator cannot drift apart:

- **Canonical forms:** `normalize_entity` (NFKC, niqqud and gershayim removed, case-folded,
  punctuation to spaces) is the token form for matching and BM25; `quote_normalized` also strips
  Markdown, bidi marks and typographic quote variants and is the form quote provenance is checked in;
  `normalize_text` only folds case and whitespace; `word_set`, `long_words`, `quote_words` and
  `digit_groups` are the tokenizers.
- **Prefix tolerance:** `prefix_stems` (candidate stems, trusted only against an attested bare word),
  `dedup_tokens` and `token_similarity` (the duplicate measure above).
- **Word stems** for the profile-rule checks: `prefix_forms`, `same_stem`, `rough_stem`.
- **Number words:** `find_numbers`, `parse_number_word`, `tokenize` (digits and Hebrew number words
  with token positions; see section 22.4).

A rule change here changes every cache whose fingerprint covers it (`closure_fingerprint`, D21), so
extractions and checks that depend on it are redone once.
