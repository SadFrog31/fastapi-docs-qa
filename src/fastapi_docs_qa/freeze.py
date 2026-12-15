"""Design freeze: a SHA-256 manifest of everything the held-out run depends on.

`qa freeze write` records the manifest once, after the owner signs off the
protocol. `qa freeze check` reports any change, addition or removal of a frozen
file and any change of a pinned value. Documentation is not frozen.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .evaluation import ROOT

PATTERNS = (
    "src/**/*.py",
    "src/fastapi_docs_qa/webui/*",
    "scripts/*.py",
)
FILES = (
    "pyproject.toml",
    "uv.lock",
    "Dockerfile",
    "compose.yaml",
    "compose.dense.yaml",
    "package.json",
    "package-lock.json",
    "data/sources.json",
    "data/dev.jsonl",
)
MANIFEST = ROOT / "docs" / "freeze-manifest.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect(root):
    root = Path(root)
    paths = {p for pattern in PATTERNS for p in root.glob(pattern) if p.is_file()}
    paths |= {root / f for f in FILES if (root / f).is_file()}
    return {
        p.relative_to(root).as_posix(): sha256(p)
        for p in sorted(paths)
        if "__pycache__" not in p.parts
    }


def pins():
    from . import nomic, ollama
    from .answer import CONTEXT_K
    from .verify import VERSION

    return {
        "qwen_model": ollama.MODEL,
        "qwen_digest": ollama.DIGEST,
        "nomic_sha256": nomic.SHA256,
        "verifier": VERSION,
        "context_k": CONTEXT_K,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def write_manifest(root, path, commit):
    data = {"commit": commit, "pins": pins(), "files": collect(root)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(data, indent=2) + "\n")
    return data


def check(root, path):
    frozen = json.loads(Path(path).read_text())
    now = collect(root)
    before = frozen["files"]
    problems = [f"added: {p}" for p in now if p not in before]
    problems += [f"changed: {p}" for p in now if p in before and now[p] != before[p]]
    problems += [f"removed: {p}" for p in before if p not in now]
    current = pins()
    problems += [f"pin: {k}" for k, v in frozen["pins"].items() if current.get(k) != v]
    return sorted(problems)


def require_frozen(root=ROOT, path=MANIFEST):
    if not Path(path).exists():
        raise ValueError(f"No freeze manifest at {path}")
    problems = check(root, path)
    if problems:
        raise ValueError("Design changed since the freeze: " + "; ".join(problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["write", "check"])
    args = parser.parse_args()
    try:
        if args.command == "write":
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            data = write_manifest(ROOT, MANIFEST, commit)
            print(f"Froze {len(data['files'])} files at {commit[:12]} in {MANIFEST}")
        else:
            require_frozen()
            print("Design matches the freeze manifest.")
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from None
