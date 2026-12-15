import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from fastapi_docs_qa import answer, cli


class CliTests(unittest.TestCase):
    def test_help_lists_commands(self):
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["--help"]), 0)
        for name in cli.COMMANDS:
            self.assertIn(name, out.getvalue())

    def test_unknown_command_fails(self):
        with redirect_stderr(StringIO()):
            self.assertEqual(cli.main(["nope"]), 2)

    def test_dispatch_keeps_module_arguments(self):
        with patch("fastapi_docs_qa.feedback.main") as run:
            self.assertEqual(cli.main(["feedback"]), 0)
        run.assert_called_once_with()


class ReportPathTests(unittest.TestCase):
    def test_archived_rerank_reports_are_found(self):
        with tempfile.TemporaryDirectory() as work:
            data = Path(work) / "data"
            (Path(work) / "results").mkdir()
            legacy = Path(work) / "results" / "dev-rerank-semantic-baseline.json"
            legacy.write_text("{}")
            with patch.object(answer, "DATA", data):
                found = answer.existing_report("clause-fusion", "semantic-baseline")
                self.assertEqual(found, legacy)
                current = answer.report_path("clause-fusion", "semantic-baseline")
                self.assertEqual(
                    current.name, "dev-clause-fusion-semantic-baseline.json"
                )
                current.write_text("{}")
                self.assertEqual(
                    answer.existing_report("clause-fusion", "semantic-baseline"),
                    current,
                )
