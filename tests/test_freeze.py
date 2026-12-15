import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi_docs_qa import freeze


def tree(root):
    files = {
        "src/fastapi_docs_qa/a.py": "A = 1\n",
        "src/fastapi_docs_qa/webui/app.js": "let x = 1;\n",
        "scripts/replay.py": "print(1)\n",
        "pyproject.toml": "[project]\n",
        "uv.lock": "lock\n",
        "data/dev.jsonl": "{}\n",
        "data/sources.json": "{}\n",
        "docs/protocol.md": "notes\n",  # documentation stays editable
        "README.md": "readme\n",
        "src/fastapi_docs_qa/__pycache__/a.cpython-312.pyc": "bytecode",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


class FreezeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        tree(self.root)
        self.manifest = self.root / "docs" / "freeze-manifest.json"

    def write(self):
        return freeze.write_manifest(self.root, self.manifest, commit="abc123")

    def test_manifest_covers_code_config_and_data_but_not_docs(self):
        data = self.write()
        self.assertEqual(
            sorted(data["files"]),
            [
                "data/dev.jsonl",
                "data/sources.json",
                "pyproject.toml",
                "scripts/replay.py",
                "src/fastapi_docs_qa/a.py",
                "src/fastapi_docs_qa/webui/app.js",
                "uv.lock",
            ],
        )
        self.assertEqual(data["commit"], "abc123")
        for pin in ("qwen_model", "qwen_digest", "nomic_sha256", "verifier",
                    "context_k", "python"):  # fmt: skip
            self.assertIn(pin, data["pins"])
        self.assertEqual(json.loads(self.manifest.read_text()), data)

    def test_unchanged_tree_and_doc_edits_pass(self):
        self.write()
        (self.root / "docs" / "protocol.md").write_text("signed\n")
        (self.root / "README.md").write_text("new\n")
        self.assertEqual(freeze.check(self.root, self.manifest), [])
        freeze.require_frozen(self.root, self.manifest)

    def test_one_byte_change_added_and_removed_files_fail(self):
        self.write()
        (self.root / "src/fastapi_docs_qa/a.py").write_text("A = 2\n")
        (self.root / "scripts/new.py").write_text("")
        (self.root / "uv.lock").unlink()
        self.assertEqual(
            freeze.check(self.root, self.manifest),
            [
                "added: scripts/new.py",
                "changed: src/fastapi_docs_qa/a.py",
                "removed: uv.lock",
            ],
        )
        with self.assertRaisesRegex(ValueError, "changed: src/fastapi_docs_qa/a.py"):
            freeze.require_frozen(self.root, self.manifest)

    def test_changed_pin_fails(self):
        self.write()
        pins = {**freeze.pins(), "context_k": 10}
        with patch.object(freeze, "pins", return_value=pins):
            self.assertEqual(freeze.check(self.root, self.manifest), ["pin: context_k"])

    def test_manifest_is_written_once_and_required(self):
        self.write()
        with self.assertRaises(FileExistsError):
            self.write()
        with self.assertRaisesRegex(ValueError, "No freeze manifest"):
            freeze.require_frozen(self.root, self.root / "missing.json")


if __name__ == "__main__":
    unittest.main()
