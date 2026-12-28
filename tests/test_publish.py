"""Local temporary repository only. No network access or production branch."""

import subprocess
import unittest
from pathlib import Path
import tempfile

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "publish-reports.sh"


class Publish(unittest.TestCase):
    def scenario(self, change):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)

            def git(wd, *args):
                return subprocess.run(
                    ["git", *args], cwd=wd, capture_output=True, text=True, check=True
                ).stdout.strip()

            git(t, "init", "--bare", "-b", "main", "remote.git")
            url = (t / "remote.git").as_uri()

            def clone(name):
                git(t, "clone", "--depth", "1", url, name)
                d = t / name
                git(d, "config", "user.name", "test")
                git(d, "config", "user.email", "unit@localhost")
                return d

            first = clone("first")
            (first / "report.json").write_text('{"x":0}')
            git(first, "add", ".")
            git(first, "commit", "-m", "initial")
            git(first, "push", "origin", "main")
            job = clone("runner")
            (job / "report.json").write_text('{"x":1}')
            git(job, "add", "report.json")
            if change:
                (first / change).write_text("changed")
                git(first, "add", change)
                git(first, "commit", "-m", "concurrent commit")
                git(first, "push", "origin", "main")
            result = subprocess.run(
                ["bash", str(SCRIPT), "generated"],
                cwd=job,
                capture_output=True,
                text=True,
            )
            read = clone("result")
            if change:
                self.assertEqual((read / change).read_text(), "changed")
            return result.returncode, (read / "report.json").read_text()

    def test_no_race(self):
        self.assertEqual(self.scenario(None), (0, '{"x":1}'))

    def test_rebase_only_if_docs_changed(self):
        self.assertEqual(self.scenario("README.md"), (0, '{"x":1}'))

    def test_report_race(self):
        self.assertEqual(self.scenario("report.json"), (1, "changed"))

    def test_code_race(self):
        self.assertEqual(self.scenario("model.py"), (1, '{"x":0}'))

    def test_ledger_overwrite_removal_and_rename_are_rejected_before_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)

            def git(*args):
                return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()

            git("init", "-b", "main")
            git("config", "user.email", "local@example.test")
            git("config", "user.name", "local test")
            for name in ("feedback_v1/market-2026-12-25.json.gz", "research_v1/dataset/a.jsonl.gz",
                         "horizon_shadow_v1/week/2027-01-04/decision.json.gz",
                         "horizon_shadow_v1/month/2027-01-04/learning.json.gz"):
                path = cwd / "output/xtony" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"original")
                git("add", ".")
                git("commit", "-m", "archive")
                head = git("rev-parse", "HEAD")
                for mode in ("replace", "delete", "rename"):
                    if mode == "replace":
                        path.write_bytes(b"changed")
                    elif mode == "delete":
                        path.unlink()
                    else:
                        path.rename(path.with_suffix(".other"))
                    git("add", "-A")
                    result = subprocess.run(
                        ["bash", str(SCRIPT), "test"], cwd=cwd, capture_output=True, text=True
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Append-only", result.stdout)
                    self.assertEqual(git("rev-parse", "HEAD"), head)
                    git("restore", "--source=HEAD", "--staged", "--worktree", ".")
