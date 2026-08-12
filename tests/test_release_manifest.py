from __future__ import annotations

import importlib.util
import re
import tempfile
import unittest
from pathlib import Path

import green_path_dpp


class ReleaseManifestTests(unittest.TestCase):
    def test_linked_worktree_git_file_is_excluded(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "build_release_manifest.py"
        spec = importlib.util.spec_from_file_location("build_release_manifest", script)
        if spec is None or spec.loader is None:
            self.fail("could not load release-manifest builder")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / ".git").write_text("gitdir: /tmp/example\n", encoding="utf-8")
            (root / "tracked.txt").write_text("payload\n", encoding="utf-8")
            worktree = root / ".worktrees" / "other"
            worktree.mkdir(parents=True)
            (worktree / "private.txt").write_text("not a release file\n", encoding="utf-8")
            files = tuple(path.relative_to(root).as_posix() for path in module.release_files(root))
        self.assertEqual(files, ("tracked.txt",))

    def test_development_version_metadata_agrees(self) -> None:
        root = Path(__file__).resolve().parents[1]
        project = (root / "pyproject.toml").read_text(encoding="utf-8")
        citation = (root / "CITATION.cff").read_text(encoding="utf-8")
        project_match = re.search(r'^version = "([^"]+)"$', project, flags=re.MULTILINE)
        citation_match = re.search(r'^version: "([^"]+)"$', citation, flags=re.MULTILINE)
        self.assertIsNotNone(project_match)
        self.assertIsNotNone(citation_match)
        self.assertEqual(project_match.group(1), green_path_dpp.__version__)
        self.assertEqual(citation_match.group(1), green_path_dpp.__version__)


if __name__ == "__main__":
    unittest.main()
