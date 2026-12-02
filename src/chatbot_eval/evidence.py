"""Evidence selection for generation: relevant chunks, document map, graph evidence windows.

Turns a corpus (chunks and the graph) into the bounded evidence text a generation prompt receives:
`relevant_chunks`, `hinted_chunks`, `document_map`, `render_chunks` and the node windows that split a
topic into calls (`evidence_windows`, `window_goals`, `window_evidence`).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from urllib.parse import unquote

from .documents import Chunk
from .graph import (
    GraphBundle,
    KnowledgeGraph,
    cluster_evidence_ids,
    entity_match_keys,
)
from .hebrew_text import normalize_entity, quote_normalized, word_set
from .models import (
    TopicCandidate,
)
from .retrieval import ChunkRetriever

_PROMPT_TRUNCATION_LOCATION = "; prompt excerpt truncated from "
_PROMPT_TRUNCATION_MARKER = "[PROMPT_EXCERPT_TRUNCATED]"


_FRONT_MATTER = {
    name: re.compile(rf'^\s*{name}:\s*"?(.*?)"?\s*$', re.MULTILINE) for name in ("id", "title", "subtitle", "category")
}


def _front_matter(text: str, name: str) -> str:
    match = _FRONT_MATTER[name].search(text)
    return match.group(1).replace('\\"', '"').strip() if match else ""


def hinted_chunks(hint: str, chunks: list[Chunk], retriever: ChunkRetriever, query: str, per_document: int = 4) -> list[Chunk]:
    """Chunks a reviewer's hint points to: passages it quotes, then the best chunks of documents it
    names by file name, link, front-matter id, or title."""
    text = quote_normalized(unquote(hint))
    passages = [
        normalized for line in re.split(r"\n+|[“”\"]", hint)
        if len(normalized := quote_normalized(line)) >= 20
    ]
    found = [chunk for chunk in chunks if any(passage in quote_normalized(chunk.text) for passage in passages)]
    first_chunk: dict[str, Chunk] = {}
    for chunk in chunks:
        first_chunk.setdefault(chunk.file, chunk)
    named: set[str] = set()
    for file, head in first_chunk.items():
        stem = Path(file).stem
        names = {stem, stem.replace("-", " "), _front_matter(head.text, "id"), _front_matter(head.text, "title")}
        if any(len(name) >= 4 and quote_normalized(name) in text for name in names if name):
            named.add(file)
    ranked = retriever.rank(f"{query}\n{hint}", len(chunks))
    for file in sorted(named):
        found.extend([chunk for chunk in ranked if chunk.file == file][:per_document])
    return list(dict.fromkeys(found))


def document_map(chunks: list[Chunk], bundle: GraphBundle, files: set[str] | None = None, *, summaries: int = 0) -> tuple[str, dict[str, str]]:
    """Render documents as D01.. with title/subtitle/topics (and chunk summaries); returns map and id->file."""
    by_file: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        if files is None or chunk.file in files:
            by_file.setdefault(chunk.file, []).append(chunk)
    summary_by_id = {node.chunk_id: node.summary for node in bundle.graph.nodes}
    topics_by_chunk: dict[str, list[str]] = {}
    for topic in bundle.topics:
        for node_id in topic.node_ids:
            topics_by_chunk.setdefault(node_id, []).append(topic.name)
    lines: list[str] = []
    ids: dict[str, str] = {}
    for index, file in enumerate(sorted(by_file), 1):
        document_id = f"D{index:02d}"
        ids[document_id] = file
        head = by_file[file][0].text
        fields = {name: _front_matter(head, name) for name in ("title", "subtitle", "category")}
        title = fields["title"] or Path(file).stem.replace("-", " ")
        topics = sorted({name for chunk in by_file[file] for name in topics_by_chunk.get(chunk.id, [])})
        lines.append(f"[{document_id}] {title}" + (f" -- {fields['subtitle']}" if fields["subtitle"] else ""))
        if fields["category"] or topics:
            lines.append(f"    category: {fields['category']}; topics: {', '.join(topics)}")
        for chunk in by_file[file][:summaries] if summaries else []:
            if summary_by_id.get(chunk.id):
                lines.append(f"    - {summary_by_id[chunk.id]}")
    return "\n".join(lines), ids


def _render_chunk(chunk: Chunk) -> str:
    marker = f"\n{_PROMPT_TRUNCATION_MARKER}" if _PROMPT_TRUNCATION_LOCATION in chunk.location else ""
    return f"\n[SOURCE_ID: {chunk.id}]\n{chunk.text}{marker}\n"


def renderable_chunks(chunks: list[Chunk], max_chars: int = 90000) -> list[Chunk]:
    """Select prompt evidence without ever exceeding ``max_chars`` when rendered.

    If the next whole chunk cannot fit, retain a bounded prefix when there is
    room for its source ID and an explicit truncation marker. The returned
    clone records the original character count in ``location``; its ``text``
    contains only evidence actually shown to the model, so later quote
    validation cannot accept text from the hidden suffix.
    """
    if max_chars <= 0:
        return []
    selected: list[Chunk] = []
    used = 0
    for chunk in chunks:
        rendered = _render_chunk(chunk)
        if used + len(rendered) <= max_chars:
            selected.append(chunk)
            used += len(rendered)
            continue

        location = f"{chunk.location}{_PROMPT_TRUNCATION_LOCATION}{len(chunk.text)} chars"
        empty_excerpt = Chunk(chunk.id, chunk.file, location, "")
        available_text = max_chars - used - len(_render_chunk(empty_excerpt))
        if available_text <= 0:
            break
        selected.append(Chunk(chunk.id, chunk.file, location, chunk.text[:available_text]))
        break
    return selected


def render_chunks(chunks: list[Chunk], max_chars: int = 90000) -> str:
    return "".join(_render_chunk(chunk) for chunk in renderable_chunks(chunks, max_chars))


def relevant_chunks(
    topic: TopicCandidate, chunks: list[Chunk], limit: int = 10, retriever: ChunkRetriever | None = None,
) -> list[Chunk]:
    """Explicitly cited chunks first, then the best retrieval matches for the topic text."""
    by_id = {chunk.id: chunk for chunk in chunks}
    explicit = [by_id[source_id] for source_id in topic.source_ids if source_id in by_id]
    retriever = retriever or ChunkRetriever(chunks)
    ranked = retriever.rank(f"{topic.name}\n{topic.description}", limit)
    result: list[Chunk] = []
    for chunk in explicit + ranked:
        if chunk not in result:
            result.append(chunk)
        if len(result) >= limit:
            break
    return result


def nodes_matching_topic(graph: GraphBundle | KnowledgeGraph, topic_term: str, limit: int = 12) -> list[str]:
    """Rank graph nodes by relevance to a free-text topic term, for a user-requested topic.

    When ``generate --topic`` names a theme that is not already a discovered graph topic (e.g. a
    concept spread thinly across documents), seed evidence from the nodes whose signals and text
    most overlap the requested term, so the focused batch is genuinely about that theme rather than
    an arbitrary slice of the corpus. Uses the same tolerant Hebrew normalization as edge matching.
    """
    kg = graph.graph if isinstance(graph, GraphBundle) else graph
    term_keys = entity_match_keys(topic_term) | set(word_set(topic_term))
    if not term_keys:
        return []
    scored: list[tuple[int, str]] = []
    for node in kg.nodes:
        haystack = " ".join(node.entities + node.keyphrases + [node.summary, node.text])
        node_keys = set(word_set(haystack)) | node.entity_keys
        overlap = len(term_keys & node_keys)
        # Also count a raw substring hit so multi-word or unsplit terms still match.
        normalized_term = normalize_entity(topic_term)
        if normalized_term and normalized_term in normalize_entity(haystack):
            overlap += 1
        if overlap > 0:
            scored.append((overlap, node.chunk_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [chunk_id for _, chunk_id in scored[:limit]]


def evidence_windows(node_ids: list[str], max_nodes: int, wanted: int, per_call: int = 8) -> list[list[str]]:
    """Split a topic's nodes into contiguous, balanced focus windows of at most ``max_nodes`` each.

    There are enough windows to show every node and to keep each window's question goal near
    ``per_call``, so a large quota on a small topic becomes several focused calls instead of one
    oversized request. Contiguous windows keep chunks of a document together.
    """
    if not node_ids:
        return [[]]
    count = max(1, math.ceil(len(node_ids) / max(1, max_nodes)), math.ceil(max(0, wanted) / max(1, per_call)))
    count = min(count, len(node_ids))
    base, extra = divmod(len(node_ids), count)
    windows, start = [], 0
    for index in range(count):
        size = base + (1 if index < extra else 0)
        windows.append(node_ids[start : start + size])
        start += size
    return windows


def window_goals(windows: list[list[str]], wanted: int, weights: dict[str, float] | None = None) -> list[int]:
    """Distribute ``wanted`` over windows in proportion to their information weight (largest remainder)."""
    sizes = [sum((weights or {}).get(node_id, 1.0) for node_id in window) for window in windows]
    total = sum(sizes)
    if total <= 0 or wanted <= 0:
        return [0] * len(windows)
    raw = [wanted * size / total for size in sizes]
    goals = [math.floor(value) for value in raw]
    for index in sorted(range(len(windows)), key=lambda i: (goals[i] - raw[i], i))[: wanted - sum(goals)]:
        goals[index] += 1
    return goals


def window_evidence(
    window: list[str], graph: KnowledgeGraph, chunk_by_id: dict[str, Chunk], context_nodes: int,
) -> tuple[list[Chunk], list[str]]:
    """Rendered evidence for a focus window: its nodes first, then up to ``context_nodes`` strongest neighbors."""
    evidence_ids = cluster_evidence_ids(graph, window, max_nodes=len(window) + max(0, context_nodes))
    relevant = renderable_chunks([chunk_by_id[node_id] for node_id in evidence_ids if node_id in chunk_by_id])
    rendered = {chunk.id for chunk in relevant}
    return relevant, [node_id for node_id in window if node_id in rendered]
