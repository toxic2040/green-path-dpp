from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


class ReleaseManifestTests(unittest.TestCase):
    def test_linked_worktree_metadata_is_excluded(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
