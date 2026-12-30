"""Dependency-free repository integrity checks used by GitHub Actions."""
import ast
import json
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".ipynb_checkpoints", "node_modules"}
def project_files(suffix):
    for path in ROOT.rglob(f"*{suffix}"):
        if not any(part in SKIP_DIRS for part in path.parts):
            yield path
class ProjectIntegrityTests(unittest.TestCase):
    def test_python_files_parse(self):
        files = list(project_files(".py"))
        for path in files:
            with self.subTest(path=path.relative_to(ROOT)):
                ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        self.assertTrue(files, "No Python source files were found.")
    def test_notebooks_are_valid_json(self):
        for path in project_files(".ipynb"):
            with self.subTest(path=path.relative_to(ROOT)):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                self.assertIsInstance(notebook.get("cells"), list)
                self.assertIn("nbformat", notebook)
                self.assertIn("nbformat_minor", notebook)
if __name__ == "__main__":
    unittest.main(verbosity=2)
