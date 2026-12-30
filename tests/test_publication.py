"""Offline checks for the public entry points and the submitted study."""

import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def notebook(name):
    return json.loads((NOTEBOOKS / name).read_bytes())


def code_cells(name):
    return [
        "".join(c["source"])
        for c in notebook(name)["cells"]
        if c["cell_type"] == "code"
    ]


class PublicationTests(unittest.TestCase):
    def test_public_links(self):
        pages = [ROOT / "README.md", *ROOT.glob("docs/*.md"), NOTEBOOKS / "README.md"]
        for page in pages:
            for url in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
                link = urlsplit(url)
                if link.scheme or not link.path:
                    continue
                target = (page.parent / unquote(link.path)).resolve()
                with self.subTest(page=page.name, link=url):
                    self.assertTrue(target.is_relative_to(ROOT))
                    self.assertTrue(target.exists())

    def test_notebook_index_and_cell_syntax(self):
        index = (NOTEBOOKS / "README.md").read_text(encoding="utf-8")
        for path in NOTEBOOKS.glob("*.ipynb"):
            with self.subTest(notebook=path.name):
                self.assertIn(f"]({path.name})", index)
                doc = notebook(path.name)
                self.assertEqual(doc["nbformat"], 4)
                ids = [cell["id"] for cell in doc["cells"]]
                self.assertEqual(len(ids), len(set(ids)))
                for i, body in enumerate(code_cells(path.name)):
                    # Notebook shell escapes and line magics are interpreted by IPython.
                    code = "\n".join(
                        "pass" if line.startswith(("%", "!")) else line
                        for line in body.splitlines()
                    )
                    compile(code, f"{path.name}:code_{i}", "exec")

    def test_colab_uses_public_checkout(self):
        setup = code_cells("Experiments.ipynb")[0]
        self.assertIn('SOURCE_BRANCH = "main"', setup)
        self.assertIn("Sanskrit-English-Machine-Translation.git", setup)
        self.assertNotIn("GITHUB_TOKEN", setup)
        self.assertNotIn("userdata.get", setup)

    def test_indictrans_access_check_order(self):
        source = "\n".join(code_cells("indictrans2-a0-a4.ipynb"))
        self.assertLess(
            source.index("MODEL_NAME ="), source.index("model_info(MODEL_NAME)")
        )
        self.assertLess(
            source.index("model_info(MODEL_NAME)"), source.index("snapshot_download(")
        )

    def test_standalone_e2_source(self):
        (payload,) = [
            c for c in code_cells("E2-Kaggle.ipynb") if "SOURCE_SHA256 =" in c
        ]
        values = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in ast.parse(payload).body
            if isinstance(node, ast.Assign)
        }
        data = base64.b64decode(values["SOURCE_ZIP"], validate=True)
        self.assertEqual(hashlib.sha256(data).hexdigest(), values["SOURCE_SHA256"])
        with ZipFile(io.BytesIO(data)) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn("configs/experiments.toml", archive.namelist())
            self.assertIn("sanskrit_mt/experiments/training.py", archive.namelist())
            for name in archive.namelist():
                self.assertNotIn("..", Path(name).parts)
                self.assertTrue(
                    name.startswith(("configs/", "sanskrit_mt/"))
                    or name in {"LICENSE", "pyproject.toml", "tracking.py"}
                )

    def test_public_aggregate_checks(self):
        run = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "verify_results.py")],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("427 estimates", run.stdout)
        self.assertIn("All public result checks passed.", run.stdout)
