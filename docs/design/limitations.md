# 19. Known limitations
Status: current (verified 2026-12-05)

Part of the Alloy design reference; index and invariants in [../ARCHITECTURE.md](../ARCHITECTURE.md). Citations such as [R1] are listed in [references.md](references.md).

These are inherent tradeoffs worth knowing when interpreting results, with the settings that
mitigate them.

1. **The judge is only partly calibrated.** D18 (2026-11-09) fixed one measured failure: unsupported
   true additions and general advice were labelled hallucination. A hand audit of 29 hallucination
   rows found 9 real, and the gate now requires a quoted contradiction. It is still not a kappa
   against a reviewed sample unless `calibration-export` and `calibration-merge` (section 23, D40) have
   been run on one; no live review has gone through them yet. LLM judges have length, style, and model-family biases
   [R28], and even strong judges diverge from humans [R31]. Before using a metric as a release gate,
   double-review a sample by hand and measure agreement (Cohen's kappa rather than percent agreement,
   as [R31] recommends). Without `--documents` the judge sees only 500-character source excerpts and
   will treat true detail beyond them as unsupported; `requires_verification` lists such values for
   a reviewer. A quoted contradiction is checked in code to occur in the evidence and re-read by a
   second model call (D19), but that call is the same model family on the same evidence.
2. **Boundary questions are only as unanswerable as the evidence checked.** Without
   `verify_unanswerable`, absence is established against one window; with it, against a retrieval
   sample from the whole corpus. Neither is exhaustive, which is one more reason boundary questions
   are reviewed by a person. `reground --boundary` (D121) re-checks a finished set; it finds only what the
   question's own retrieval reaches (4 of 34 corpus D cases did not reach the answering document).
3. **Retrieval can miss.** Completeness verification and reground depend on BM25 (plus optional
   embeddings) surfacing the right chunk. Enabling `embedding_model` helps with paraphrased
   evidence; a reviewer's `source_hint` helps reground directly.
4. **Topics follow the corpus.** A pinned theme vocabulary (section 7.5) keeps theme names stable, but
   editing a document still relabels topics and can move its chunks to another theme, so a plan made
   before the edit has to be re-made (with `plan --themes-from`).
5. **Code fingerprints are per Python version.** Caches built under one Python minor version are
   rebuilt once under another.
6. **PDF conversion is heuristic.** The local backend recognizes only ruled tables (borderless
   tables come out as text lines), decides direction per line, and infers headings from font size
   and weight. OCR needs Tesseract installed. Use the `gemini` backend for complex layouts and scans;
   its pages are verified against the text layer, but pages without one cannot be verified.
7. **Generated system prompts are starting points** that a manager must review; they are not a
   security control.
8. **`reground` rewrites a team answer only as far as the documents support it.** Before the 2026-12-02
   change, `reground_one` returned no grounding when any point of a team-written reference was not
   in the evidence (extra details, wording or number mismatches, a link or figure the KB lacks) or
   when the model re-typed the answer differently (`model_altered_expected_answer`, seen on long
   answers). The model no longer re-types the answer, and an answer that cannot be grounded as
   written is rewritten from question-targeted evidence (`reference_rewritten`, team answer kept in
   the notes, row `pending`). It is still refused when retrieval misses the evidence or the
   documents support nothing, and a rewrite can drop a point the team knows is right (the
   reviewer sees both answers). Verified offline with fake LLMs only, not live. History: on the 2026-11-01 team
   review, 40 of 89 refused rows were in fact answerable from the KB; retrieval was not the cause
   (evidence limit 30 or question-only ranking regrounded 0-3 of 89). The rows that failed were then
   turned into abstention questions, which made the chatbot look as if it hallucinated (corpus B:
   10.9% before the 2026-11-06 relabel, 4.9% after). Check each still-refused row against the documents
   before relabelling it as an abstention.
9. **Incremental regeneration is partial (D50, section 11.12).** `generate --merge-into SET --incremental`
   marks questions whose quote no longer occurs `needs_reground` and generates only from new chunks,
   but it does not re-check boundary questions (a new document can make an abstain question
   answerable; review them against the new documents). Broad questions: with `generation.incremental_refresh` (D99,
   on by default) one is written per topic that received new chunks and appended (the old one stays; the
   corpus- and population-level ones are not redone, so they do not mention the new documents). Topic names:
   kept questions keep their names; a new topic about files the set already cites takes the set's name for them
   (the most common one; a tie keeps the graph's), but a theme whose new topic shares no file with the old
   questions can still appear under two names (limitation 4). Before D99 an incremental run with broad questions on
   asked for the whole corpus's broad questions again (corpus, population and every topic) and appended whatever was
   not lexically a duplicate. A new
   chunk whose generation fell short is recorded as seen in `chunk_fingerprints.json`, so a later
   incremental run will not retry it. Chunk newness is by text hash, so an edit that shifts chunk
   boundaries in a long file marks the later chunks new too (over-generation, never under-detection).
10. **`unsupported_answer` is a count, not a finding of invention (D45).** A row with nothing correct, no
   contradicted claim and at least one unsupported claim is `unsupported_answer`, outside the
   misinformation rate. One incidental unsupported detail in an otherwise empty reply gives the same
   outcome as a wholly invented answer, and an invented answer the evidence cannot contradict is never
   misinformation by D18's rule. Treat `unsupported_answer_rate` as a review queue, not a verdict; the
   share on a live run is not measured. Records from before D45 hold these rows as `unrelated_answer`.
11. **Personal questions: the delivery and the wrong-persona flag are unverified live (D44).** Which
   `--persona-delivery` the real platform consumes is open (D17), the `prompt_prefix` wording is a guess
   that changes the question, `answered_for_wrong_persona` is an LLM judgment given a code-decided verdict,
   and the paired comparison with the `none` run uses the paired test of D41. Verified offline with fake LLMs.
12. **Rule conditions are a conjunction of alternatives (D63, D62).** `any_of` groups hold alternatives of
   single predicates, ANDed with `when`; an alternative that is itself a conjunction ("A, or B together
   with C") has no form, and band-edge avoidance (D57, D72) and band merging (D62) read `when` only. Band-edge avoidance also treats two
   rules about unrelated rights that share an edge and that one persona meets as neighbours; it drops that persona,
   not the question, unless every value that meets the rule is such an edge. Gap detection (D74) finds only a
   one-value gap between two touching bands; a wider hole (up to 34, from 37) is not flagged, because the
   extractor may have missed a band in it. Numeric
   bands from two files merge on text similarity (threshold chosen on one replay), so a pair of different
   rights can still be merged, or a duplicate kept apart. A band restated within one file merges only when its
   numbers nest and agree (D77); a restatement that shares no number and no quote with its other copy, or a
   different right that repeats its numbers closely, is decided by thresholds chosen on three replays. Two copies
   from different files are kept apart when only one has an unexpressed condition the other passage does not state
   (D84, `CONDITION_STATED` chosen on three pairs of two corpora): the unconditioned copy is then asked as a rule of
   its own, and if the extractor merely failed to express the other file's condition the same right is asked twice.
   Inside one file a copy that lacks a condition its twin lists still merges with it and the rule is skipped (corpus
   A's two 32-month bonus rows: their 4 + 4 questions of round 6b stay lost, the condition being real in the file).
13. **`absent_means = "none"` is a claim about the platform (D66).** It is set per field from the database
   description ("empty means no valid certificate"); if the platform can also leave such a date empty for "not
   sent", a does-not-apply answer for that user is wrong and no clarify persona tests the case. Dates whose
   absence is undocumented stay `unknown`. An absent date also cannot say "the certificate expired": that is a
   present, lapsed date. No clarification asks for such a field (D75), so a rule whose every decisive field is
   a no-record field has no clarify question.
14. **The judge samples vote on claims only (E2, D67).** Extra samples of an uncertain row contribute contradicted
   claims; the row's counts, reference-claim marks, scope and `requires_verification` stay the first judge's. The
   run-to-run noise in those (the `partial_*` family, where most of the superseded D20 vote's disagreements were) is no longer
   sampled, so a headline rate for them carries the single judge's variance. The union takes any claim a sample
   proposes and the check confirms, so a second sample that proposes a claim the first missed raises the
   misinformation rate (the upper end of `misinformation_band`); the same model reads the same evidence in every
   sample and in the check, so a gap in the knowledge base is not found by sampling. Rows no trigger selects are
   judged once, and a hallucination the first judge omitted on such a row (no flagged value, no number the evidence
   lacks) is not found. The quote-span merge counts two contradictions of one passage in different samples as one
   claim. The default of two samples and the cost per selected row are estimates from the v5 numbers and were not
   measured live.
15. **The quote check is a floor with known false rejections (D70, D71).** It still rejects a correct condition
   that the quote words with a synonym the schema does not list, a calendar ordinal ("שנת הקבע השנייה" for 12 months or
   more), a fraction ("שנה וחצי"), a sum of units other than year plus months or week plus days, a bare "שנה" that
   stands more than three words from a word of the field, and a plural noun that says "more than one" ("ילדים" for
   `numberOfChildren gte 2`). Time units convert only for derived fields (their unit is the derivation), and a
   calendar month or year converted to days covers a range (28 to 31, 365 to 366). `positive_aliases` and `aliases`
   are a word list in the schema: "הורה" matches "הורים" by stem too, so a quote about someone's parents passes for
   `numberOfChildren gte 1`. The check is the only guard against that; read the rules that use such a field.
16. **Alternatives are checked by their words only (D73).** An `any_of` alternative passes when its words are in the
   quote, so a quote that lists benefits and names a service type in a parenthesis ("המרות שירות (חובה בתנאי קבע)")
   still gives the alternative "service type is that value": a lexical check cannot tell a converted service from a
   service type, and the alternatives of a bulleted list are not told from a condition. Only alternatives whose enum
   values the quote does not name are rejected. Rules with an `any_of` and an unexpressed condition give no questions,
   so such a rule is a wrong entry in `rules.jsonl`, not a wrong question.
17. **Persona constraints are declared by hand and need the owner's confirmation (D53, D76).** Which relations hold
   between dates (a conscript has not finished, release is not before the end of compulsory service, service ends at
   19 or later) comes from the field descriptions and the shortest service in the documents, not from data; a wrong
   declaration forbids a combination that exists or allows one that does not. A combination the constraints forbid
   is not generated, so pair coverage drops (corpus A: 98.0% to 94.8%) and a rule that needs it gets a persona that
   lacks the dependent field. Settling a chain of dates from the pinned one outward is a heuristic, not a solver: three
   or more constraints that each want a different date can still leave a combination unsettled after four passes.
18. **Display words come from the schema author (D78).** `value_labels` is hand-written (the platform's code table has
   English descriptions only) and only reaches text built in code and the drafting prompt's condition line; a draft
   that quotes an English value from the evidence, or a value outside the listed ones, can still reach an answer.
19. **Label warnings are advice read from the schema (D85).** `profile-check` flags a name that lists values in
   parentheses and a field without a `user_label` whose database label starts with the word that other fields of
   the same kind of value start with ("אינדיקציה ל..."). It cannot judge Hebrew: a database word that only one field of
   its kind uses, or a name that is stilted for another reason ("table - column" labels such as "ילדים - סטטוס ילד"
   when the field has no `user_label`), passes, and a `user_label` is never second-guessed.
20. **The profile line is the platform's, in the platform's words (D86).** `user_info` (the Excel column `פרטי משתמש`)
   shows English enum descriptions and `true`/`false`, as the platform would; a reviewer who reads Hebrew sees `דת: Jewish`
   there next to a Hebrew question. There is no Hebrew reading aid for the line, because rendering it in Hebrew would
   deliver text the chatbot never receives. If the platform renders descriptions in Hebrew or booleans another way, recheck
   section 22.1 and `render_user_info`.
21. **The text-layer score is tuned on one corpus (D100, D101).** `conversion.trust = auto` keeps a model page over a
   text layer that scores 0.3 or more, from eight signals whose ramps and weights were set on synthetic Hebrew pages
   and checked against the pages of one real corpus (D101: 53 of its 171 fallback pages switch at 0.3, every page of the
   band between 0.3 and 0.5 read: 14 rightly, 3 harmlessly). Another corpus may break layers in ways none of the signals measures (reversed line order, lost letters
   alone, tables with dropped glyphs: about one in ten of the pages the score leaves on the layer), or show a signal on
   a sound layer. A model omission on a page whose layer is judged
   broken passes unchecked (it stays `verified: false`, listed under `model_kept_despite_disagreement`). Read the
   `layer_score` and `reason` of the disagreeing pages of the first real conversion and move
   `conversion.layer_distrust_threshold`, or use `trust = text_layer` for the strict rule.
22. **Twin rules are found by file, field set and question text (D103).** A repeat is skipped only when the model worded
   the two questions identically; twins whose questions differ by a word still ask twice (the review's 4 groups were
   identical), and two different rights of one file worded the same way would share one clarification.
23. **A flag's wording is one sentence for all flags (D105).** "יש לך <label>" reads right for a status ("מעמד אסיר")
   and oddly for a label that is not a noun phrase; `wording.flag_yes` and `wording.flag_no` change it for all flags at
   once, a `unit` is one text per field, and a unit's grammar (plural, a space) is not handled.
24. **The absent-context check is a heuristic on words (D106).** It compares word stems, so a synonym of a word the rule
   states ("המחלה" for "מחלת") or an ordinary word that is rare in a small corpus is flagged (about one rule in ten of
   corpus B's drafts), costing one redraft call; a borrowed detail that the rule or the schema also happens to contain, or
   that is common in the corpus, passes. It looks at the question only, not at the replies.
25. **The document-level population is the model's reading (D107).** Whether a file is "for" a population is judged from
   its name, title and headings in one chunk's call: a document whose purpose is stated only in a chunk the model does not
   see for a rule, or a subject mistaken for a population, gives a wrong skip or a miss. Skipped rules are counted
   in `rules_with_unexpressed_conditions` like any other; nothing says which were skipped for the document's population
   rather than the passage's.
   D108 makes the model look for a deciding field first; a population that only suggests a field (a place name for a
   region) may be put in `when` from the file name with nothing in the text to confirm it.
26. **The clarification copy check is a floor (D110).** It drops a decision phrase that copies nine or more consecutive words
   of the rule's outcome; a shorter copy, or the outcome restated in other words, still reaches the clarification. The
   fallback sentence is generic.
