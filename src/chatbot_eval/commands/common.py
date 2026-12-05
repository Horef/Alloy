"""Setup shared by every command module: the command record, model stack, caches and the graph bundle.

`Command` is the dispatch-table entry `cli.main` looks up by subcommand name. `open_llm` builds the
model client (plus the seeded call cache) for commands that call a model; `make_workflow_cache`,
`make_analysis_cache`, `make_call_cache` and `make_embedder` build the corpus and call caches from the
CLI arguments and settings, and `build_graph_bundle` builds or loads the corpus graph.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..cache import CorpusAnalysisCache
from ..config import Settings
from ..graph import GraphBundle, derive_theme_clusters, derive_topic_clusters
from ..graph_build import (
    GraphBuilder, graph_build_fingerprint, group_chunks_by_document, signals_fingerprint,
    theme_tagging_fingerprint, theme_vocabulary_fingerprint,
)
from ..llm import CachedStructuredLLM, StructuredLLM
from ..llm_providers import build_llm
from ..models import ThemeVocabulary
from ..retrieval import CachedEmbedder, ModelEmbedder
from ..contracts import cache_identity, model_endpoint


logger = logging.getLogger(__name__)


def never(args: argparse.Namespace) -> bool:
    return False


def always(args: argparse.Namespace) -> bool:
    return True


@dataclass(frozen=True)
class Command:
    """One subcommand: `run(args, settings)` returns the exit code.

    `needs_settings` is False for commands that run before any config is read (`profile-check`,
    `personas`; `run` then gets `settings=None`). `requires_api_key(args)` is False for commands that
    never call a model, so a missing key does not stop them.
    """

    run: Callable[[argparse.Namespace, Settings | None], int]
    needs_settings: bool = True
    requires_api_key: Callable[[argparse.Namespace], bool] = always


def progress_on(args: argparse.Namespace, settings: Settings) -> bool:
    return settings.progress_enabled and not args.no_progress


def open_llm(args: argparse.Namespace, settings: Settings) -> tuple[StructuredLLM, CachedStructuredLLM | None]:
    """The model client for a command, wrapped by the call cache when one is enabled, and that cache."""
    llm = build_llm(settings)
    call_cache = make_call_cache(args, settings, llm)
    if call_cache is not None:
        llm = call_cache
    return llm, call_cache


def make_workflow_cache(args, settings, corpus_root: Path | None = None) -> CorpusAnalysisCache:
    if getattr(args, "cache_dir", None) is not None:
        directory = args.cache_dir
    else:
        configured = Path(settings.cache_directory)
        directory = configured if configured.is_absolute() else args.config.resolve().parent / configured
    enabled = settings.cache_enabled and not getattr(args, "no_cache", False)
    if enabled and corpus_root is not None and directory.resolve().is_relative_to(corpus_root.resolve()):
        raise ValueError("The cache directory must be outside --documents so cache files cannot become corpus inputs")
    return CorpusAnalysisCache(
        directory,
        enabled=enabled,
        refresh=getattr(args, "refresh_cache", False),
        prune=not getattr(args, "keep_stale_cache", False),
        model_identity=cache_identity(settings),
    )


def make_call_cache(args, settings, llm) -> CachedStructuredLLM | None:
    """Persistent response cache for seeded calls; unseeded sampling is never served from cache."""
    if settings.seed is None:
        return None
    cache = make_workflow_cache(args, settings)
    if not cache.enabled:
        return None
    identity = hashlib.sha256(json.dumps(cache_identity(settings), sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return CachedStructuredLLM(llm, cache.directory / "llm_calls" / f"{identity}.jsonl", read=not cache.refresh)


def make_embedder(settings, llm, cache: CorpusAnalysisCache, concurrency: int = 4) -> CachedEmbedder | None:
    """Optional embedding model for hybrid retrieval and semantic dedup, with a persistent store."""
    if not settings.embedding_model:
        return None
    path = None
    if cache.enabled:
        identity = hashlib.sha256(json.dumps({
            "model": settings.embedding_model, "dimensions": settings.embedding_dimensions,
            "transport": settings.gemini_transport,
            "endpoint": model_endpoint(settings, direct=""),
        }, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        path = cache.directory / "embeddings" / f"{identity}.jsonl"
    return CachedEmbedder(ModelEmbedder(
        llm, settings.embedding_model, concurrency=concurrency, dimensions=settings.embedding_dimensions or None,
    ), path)


def make_analysis_cache(args, settings) -> CorpusAnalysisCache:
    if getattr(args, "output", None) and args.output.resolve().is_relative_to(args.documents.resolve()):
        raise ValueError("The output directory must be outside --documents")
    return make_workflow_cache(args, settings, args.documents)


def build_graph_bundle(
    chunks, cache, settings, llm, progress_enabled, *, max_concurrency: int = 1,
    theme_vocabulary: ThemeVocabulary | None = None,
) -> GraphBundle:
    """Build (or reuse) the corpus knowledge graph and its labeled topics.

    Node signals are extracted incrementally per document (unchanged documents reuse cached
    signals); the assembled graph and its topic labels are then cached as a unit. This is the
    single entry point both ``generate`` and ``generate-prompt`` use so they share one graph.
    Per-document signal extraction is the parallelizable step: with ``max_concurrency > 1`` the
    cache extracts cache-missed documents in a thread pool. A supplied ``theme_vocabulary`` (pinned
    by a plan) is used instead of deriving one from the current corpus.
    """
    builder = GraphBuilder(llm, settings.generation_target, progress_enabled, wording=settings.wording)
    chunks_by_document = group_chunks_by_document(chunks)

    # Theme layer: theme mode implies theme extraction. Build the controlled theme vocabulary once
    # from per-chunk summaries, then tag each chunk with one theme in a cheap follow-up pass.
    theme_mode = settings.topic_mode == "theme"
    want_themes = theme_mode or settings.extract_themes
    base_signals = cache.load_node_signals(
        chunks_by_document,
        model=settings.generation_target, transport=settings.gemini_transport,
        batch_chunks=settings.graph_extraction_batch_chunks,
        implementation_sha256=signals_fingerprint(settings.wording.entity_hint),
        extract=lambda document, doc_chunks: builder.extract_document_signals(
            document, doc_chunks, settings.graph_extraction_batch_chunks,
        ),
        max_concurrency=max_concurrency,
    )
    signals = base_signals
    if want_themes:
        summaries = [base_signals[c.id].summary for c in chunks if c.id in base_signals]
        if theme_vocabulary is None or not theme_vocabulary.themes:
            theme_vocabulary = cache.load_theme_vocabulary(
                chunks, model=settings.generation_target, transport=settings.gemini_transport,
                max_themes=settings.max_theme_vocabulary, implementation_sha256=theme_vocabulary_fingerprint(),
                build=lambda: builder.build_theme_vocabulary(chunks, summaries, settings.max_theme_vocabulary),
            )
        else:
            logger.info("theme_vocabulary_pinned themes=%d", len(theme_vocabulary.themes))
        if not theme_vocabulary.themes:
            logger.warning("theme_vocabulary_empty; topics fall back to entity clustering")
        else:
            # Keying each document on its base signals means re-extracted signals are re-tagged.
            base_keys = {
                document: hashlib.sha256(json.dumps(
                    [base_signals[c.id].model_dump(mode="json") for c in doc_chunks if c.id in base_signals],
                    ensure_ascii=False, sort_keys=True,
                ).encode("utf-8")).hexdigest()
                for document, doc_chunks in chunks_by_document.items()
            }
            signals = cache.load_node_signals(
                chunks_by_document,
                model=settings.generation_target, transport=settings.gemini_transport,
                batch_chunks=settings.graph_extraction_batch_chunks,
                implementation_sha256=theme_tagging_fingerprint(),
                extract=lambda document, doc_chunks: builder.assign_document_themes(
                    document, doc_chunks, base_signals, theme_vocabulary,
                    settings.graph_extraction_batch_chunks * 3,
                ),
                max_concurrency=max_concurrency,
                theme_signature="|".join(sorted(t.name for t in theme_vocabulary.themes)),
                document_key_extra=base_keys,
            )

    def build() -> GraphBundle:
        graph = builder.assemble_graph(
            chunks, signals, keyphrase_overlap_threshold=settings.keyphrase_overlap_threshold,
            max_hub_share=settings.max_hub_share,
        )
        if theme_mode:
            clusters = derive_theme_clusters(
                graph, max_topics=settings.max_graph_topics,
                max_cluster_size=settings.max_cluster_size,
                min_cluster_edge_weight=settings.min_cluster_edge_weight,
            )
        else:
            clusters = derive_topic_clusters(
                graph, min_cluster_nodes=settings.min_cluster_nodes, max_topics=settings.max_graph_topics,
                min_cluster_edge_weight=settings.min_cluster_edge_weight,
                max_cluster_size=settings.max_cluster_size,
            )
        topics = builder.label_topics(graph, clusters)
        return GraphBundle(graph, topics)

    bundle = cache.load_graph(
        chunks, signals,
        model=settings.generation_target, transport=settings.gemini_transport,
        keyphrase_overlap_threshold=settings.keyphrase_overlap_threshold,
        max_hub_share=settings.max_hub_share,
        max_topics=settings.max_graph_topics, min_cluster_nodes=settings.min_cluster_nodes,
        clustering_params={
            "min_cluster_edge_weight": settings.min_cluster_edge_weight,
            "max_cluster_size": settings.max_cluster_size,
            "topic_mode": settings.topic_mode,
        },
        implementation_sha256=graph_build_fingerprint(),
        build=build,
    )
    if want_themes and theme_vocabulary is not None:
        bundle.theme_vocabulary = [theme.model_dump(mode="json") for theme in theme_vocabulary.themes]
    return bundle
