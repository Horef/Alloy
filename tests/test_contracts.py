"""Tests for contracts.code_fingerprint (comments, docstrings and layout do not change it) and the import closure."""
from pathlib import Path

from chatbot_eval import contracts
from chatbot_eval.contracts import closure_fingerprint, code_fingerprint, import_closure


def test_code_fingerprint_ignores_comments_docstrings_and_layout(tmp_path):
    module = tmp_path / "stage.py"

    def fingerprint(source):
        module.write_text(source, encoding="utf-8")
        return code_fingerprint(module)

    base = fingerprint('PROMPT = "extract"\n\ndef run(x):\n    return x + 1\n')
    assert fingerprint(
        '"""Module docs."""\n# a comment\nPROMPT = "extract"\n\n\ndef run(x):\n    """Docs."""\n    return x + 1  # why\n'
    ) == base
    # Behavior and prompt text are part of the identity.
    assert fingerprint('PROMPT = "extract"\n\ndef run(x):\n    return x + 2\n') != base
    assert fingerprint('PROMPT = "extract all"\n\ndef run(x):\n    return x + 1\n') != base


def _package(tmp_path, **modules):
    root = tmp_path / "pkg"
    root.mkdir()
    for name, source in modules.items():
        (root / f"{name}.py").write_text(source, encoding="utf-8")
    return root


def test_import_closure_follows_nested_and_absolute_imports_and_skips_excluded(tmp_path):
    root = _package(
        tmp_path,
        entry="from .middle import x\nfrom .llm import client\n",
        middle="def f():\n    from . import leaf\n",
        leaf="import pkg.deep\n",
        deep="import os\n",
        llm="VALUE = 1\n",
        other="VALUE = 1\n",
    )
    assert import_closure("entry.py", root=root, exclude=frozenset({"llm.py"})) == [
        "deep.py", "entry.py", "leaf.py", "middle.py",
    ]


def test_closure_fingerprint_changes_with_a_callee_but_not_an_excluded_module(tmp_path):
    root = _package(
        tmp_path, entry="def f():\n    from . import callee\n", callee="from .llm import Y\nX = 1\n", llm="Y = 1\n",
        unrelated="Z = 1\n",
    )
    exclude = frozenset({"llm.py"})

    def fingerprint():
        return closure_fingerprint("entry.py", root=root, exclude=exclude)

    base = fingerprint()
    (root / "unrelated.py").write_text("Z = 2\n", encoding="utf-8")
    (root / "llm.py").write_text("Y = 2\n", encoding="utf-8")
    assert fingerprint() == base
    (root / "callee.py").write_text("from .llm import Y\nX = 2\n", encoding="utf-8")
    assert fingerprint() != base


def test_every_stage_fingerprint_covers_the_closure_of_its_entry_modules(monkeypatch, tmp_path):
    from chatbot_eval import cache, contracts, evaluator, generator, graph_build, insights, prompt_generator, topics

    covered = []
    monkeypatch.setattr(contracts, "code_fingerprint", lambda *paths: covered.append([p.name for p in paths]) or "x")
    stages = {
        generator.reground_fingerprint: ("generator.py",),
        generator.generation_fingerprint: ("generator.py", "graph_build.py"),
        evaluator.judge_contract_fingerprint: ("evaluator.py",),
        graph_build.graph_build_fingerprint: ("graph_build.py", "graph.py"),
        insights.insights_fingerprint: ("insights.py",),
        topics.topic_inference_fingerprint: ("topics.py",),
        prompt_generator.prompt_generation_fingerprint: ("prompt_generator.py", "prompt_policy.py"),
    }
    for fingerprint, entries in stages.items():
        covered.clear()
        fingerprint()
        assert covered == [import_closure(*entries)], fingerprint.__qualname__
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("text", encoding="utf-8")
    covered.clear()
    cache.CorpusAnalysisCache(tmp_path / "cache").load_chunks(docs, 200, 20)
    assert covered == [import_closure("documents.py", "pdf_markdown.py")]
    covered.clear()
    contracts.model_identity(type("S", (), {})())
    assert covered == [import_closure("models.py", "validation.py", "response_errors.py")]
    # The callees the hand-written lists used to miss.
    assert "retrieval.py" in import_closure("generator.py")
    assert "documents.py" in import_closure("evaluator.py")
    assert {"models.py", "metrics.py"} <= set(import_closure("insights.py"))
    assert "models.py" in import_closure("topics.py")
    assert "pdf_markdown.py" in import_closure("documents.py", "pdf_markdown.py")


def test_stage_code_goes_through_the_import_closure():
    """Only contracts.py may hash modules by name; a hand-written list misses callees."""
    root = Path(contracts.__file__).parent
    offenders = [
        path.name for path in root.glob("*.py")
        if path.name != "contracts.py" and "code_fingerprint(" in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], "use contracts.closure_fingerprint(<entry modules>) instead of code_fingerprint"
