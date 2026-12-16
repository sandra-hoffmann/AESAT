"""Tests for the workspace functions in code_terms.py: the run's own copy of
heureka, its git history and its build.

Run in the AESAT folder in the dev container:
    python3 -m unittest test_code_terms -v
or in PyCharm: right-click this file -> Run 'Unittests in test_code_terms'.

The heureka source is read from HEUREKA_SOURCE if that is set, otherwise from
/work/heureka, the path in the container.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from code_terms import build, changed_files, commit, copy_source, init_repo, reset

SOURCE = Path(os.environ.get("HEUREKA_SOURCE", "/work/heureka"))


def git(folder: Path, *args: str) -> str:
    """The output of a git command in `folder`, for checks the module itself
    does not offer."""
    result = subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True,
                            check=True)
    return result.stdout.strip()


class Workspace(unittest.TestCase):
    """The fast tests: copying, git history, changes and undoing them. None of
    them builds heureka."""

    def setUp(self):
        # a fresh temp folder per test, so no test depends on another
        self.tmp = Path(tempfile.mkdtemp())
        self.copy = self.tmp / "heureka"
        copy_source(SOURCE, self.copy)
        init_repo(self.copy)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_copy_has_its_own_history(self):
        # the fork's .git is left out, so the copy has only the baseline commit
        self.assertEqual(git(self.copy, "rev-list", "--count", "HEAD"), "1")
        self.assertEqual(git(self.copy, "log", "-1", "--format=%s"), "baseline")

    def test_copy_leaves_out_build_and_editor_files(self):
        for name in ("heureka", ".idea", ".DS_Store", "cmake-build-debug"):
            with self.subTest(name=name):
                self.assertFalse((self.copy / name).exists())

    def test_copy_replaces_an_old_copy(self):
        (self.copy / "leftover.txt").write_text("from an earlier run")
        copy_source(SOURCE, self.copy)
        self.assertFalse((self.copy / "leftover.txt").exists())

    def test_no_changes_after_init(self):
        self.assertEqual(changed_files(self.copy), [])

    def test_changed_files(self):
        with (self.copy / "heuristic.cpp").open("a") as fh:
            fh.write("// changed\n")
        (self.copy / "notes.txt").write_text("new")
        (self.copy / "terms").mkdir()
        (self.copy / "terms" / "new.cpp").write_text("// new folder")
        self.assertEqual(sorted(changed_files(self.copy)),
                         ["heuristic.cpp", "notes.txt", "terms/new.cpp"])

    def test_reset(self):
        original = (self.copy / "heuristic.cpp").read_text()
        with (self.copy / "heuristic.cpp").open("a") as fh:
            fh.write("// changed\n")
        (self.copy / "notes.txt").write_text("new")
        (self.copy / "terms").mkdir()
        (self.copy / "terms" / "new.cpp").write_text("// new folder")

        reset(self.copy)

        self.assertEqual(changed_files(self.copy), [])
        self.assertEqual((self.copy / "heuristic.cpp").read_text(), original)
        self.assertFalse((self.copy / "notes.txt").exists())
        self.assertFalse((self.copy / "terms").exists())

    def test_commit_survives_reset(self):
        with (self.copy / "heuristic.cpp").open("a") as fh:
            fh.write("// accepted\n")
        commit(self.copy, "test term")
        with (self.copy / "heuristic.cpp").open("a") as fh:
            fh.write("// rejected\n")

        reset(self.copy)

        text = (self.copy / "heuristic.cpp").read_text()
        self.assertIn("// accepted", text)
        self.assertNotIn("// rejected", text)
        self.assertEqual(git(self.copy, "rev-list", "--count", "HEAD"), "2")
        self.assertEqual(git(self.copy, "log", "-1", "--format=%s"), "test term")

    def test_init_repo_fails_loudly(self):
        # a second baseline commit has nothing to commit; check=True must turn
        # that into an exception instead of a silent failure
        with self.assertRaises(subprocess.CalledProcessError):
            init_repo(self.copy)


class Build(unittest.TestCase):
    """The slow tests: each one compiles heureka, which takes about a minute."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.copy = self.tmp / "heureka"
        copy_source(SOURCE, self.copy)
        init_repo(self.copy)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_build(self):
        self.assertIsNone(build(self.copy))
        self.assertTrue((self.copy / "heureka").exists())
        # the built program is in .gitignore, so it does not count as a change
        self.assertEqual(changed_files(self.copy), [])

    def test_build_error(self):
        with (self.copy / "heuristic.cpp").open("a") as fh:
            fh.write("this is not C++\n")
        error = build(self.copy)
        self.assertIsNotNone(error)
        self.assertIn("error", error)
        self.assertIn("heuristic.cpp", error)


if __name__ == "__main__":
    unittest.main()
