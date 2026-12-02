"""Small nonsecret identities for model-derived artifacts and evaluation records."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

_ROOT = Path(__file__).parent


def code_fingerprint(*names: str | Path) -> str:
    """Identity of the code in the named package modules, ignoring comments, docstrings, and layout.

    Cache keys and resume signatures must change when behavior changes, but a comment or docstring
    edit must not force paid re-extraction or break resume. Hashing the parsed syntax tree (without
    docstrings or positions) gives exactly that. The tree format belongs to the Python minor version,
    so these fingerprints, and the cache entries keyed on them, are not shared across versions.
    """
    digest = hashlib.sha256()
    for name in names:
        path = name if isinstance(name, Path) else _ROOT / name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if (
                isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]
        digest.update(path.name.encode("utf-8"))
        digest.update(ast.dump(tree, include_attributes=False).encode("utf-8"))
    return digest.hexdigest()


# Modules that cannot change what a stage computes, so the closure does not enter them: the model
# client (versioned by llm.STRUCTURED_CALL_CONTRACT), settings (their values are in every key),
# progress display, file writing, the chatbot adapters (the judged answer is in the judge's prompt),
# the fingerprint mechanism itself, and the CLI (nothing imports it).
NON_RESULT_MODULES = frozenset({
    "adapters.py", "artifacts.py", "cli.py", "config.py", "contracts.py", "llm.py", "llm_providers.py",
    "logging_utils.py", "progress.py",
})


def _imported_modules(path: Path, package: str, root: Path) -> set[str]:
    """File names of the package modules a file imports, including imports inside functions."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            names = [node.module.split(".")[0]] if node.module else [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            parts = node.module.split(".")
            if parts[0] != package:
                continue
            names = [parts[1]] if len(parts) > 1 else [alias.name for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [a.name.split(".")[1] for a in node.names if a.name.startswith(package + ".")]
        else:
            continue
        found.update(f"{name}.py" for name in names if (root / f"{name}.py").is_file())
    return found


def import_closure(*entries: str, root: Path = _ROOT, exclude: frozenset[str] = NON_RESULT_MODULES) -> list[str]:
    """Sorted file names of the entry modules and every package module they import, transitively.

    Entry modules are always included; ``exclude`` modules are neither included nor entered.
    """
    package = root.name
    seen: set[str] = set()
    pending = list(entries)
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        pending.extend(sorted(_imported_modules(root / name, package, root) - exclude - seen))
    return sorted(seen)


def closure_fingerprint(*entries: str, root: Path = _ROOT, exclude: frozenset[str] = NON_RESULT_MODULES) -> str:
    """:func:`code_fingerprint` of the import closure of the entry modules, so a callee cannot be forgotten."""
    return code_fingerprint(*(root / name for name in import_closure(*entries, root=root, exclude=exclude)))


def records_hash(records) -> str:
    return hashlib.sha256(json.dumps([r.model_dump(mode="json") for r in records],
                                    ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def model_endpoint(settings, direct: str = "direct") -> str:
    """The model endpoint a transport talks to, so a different gateway, server or region gets its own caches."""
    transport = getattr(settings, "gemini_transport", "direct")
    if transport == "apigee":
        return getattr(settings, "apigee_base_url", "").rstrip("/")
    if transport == "openai":
        return getattr(settings, "openai_base_url", "").rstrip("/")
    if transport == "bedrock":
        return f"bedrock:{getattr(settings, 'bedrock_region', '')}:{getattr(settings, 'bedrock_profile', '')}"
    return direct


def model_identity(settings) -> dict:
    from .llm import STRUCTURED_CALL_CONTRACT

    transport = getattr(settings, "gemini_transport", "direct")
    endpoint = model_endpoint(settings)
    # Schemas, input normalization, and error categories decide what a judged record means; the call
    # mechanics in llm.py are versioned by STRUCTURED_CALL_CONTRACT instead of by their source.
    return {"contract_version": 3, "transport": transport,
            "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest(),
            "structured_call_contract": STRUCTURED_CALL_CONTRACT,
            "supporting_implementation_sha256": closure_fingerprint("models.py", "validation.py", "response_errors.py")}


def cache_identity(settings) -> dict:
    """Model-route identity for corpus caches, whose stage keys already fingerprint prompts and schemas.

    Unlike :func:`model_identity` it does not hash whole modules, so a logging or retry edit in
    ``llm.py`` does not force re-extracting every document.
    """
    from .llm import STRUCTURED_CALL_CONTRACT

    transport = getattr(settings, "gemini_transport", "direct")
    endpoint = model_endpoint(settings)
    return {"contract_version": 3, "transport": transport,
            "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest(),
            "structured_call_contract": STRUCTURED_CALL_CONTRACT,
            "seed": getattr(settings, "seed", None)}
