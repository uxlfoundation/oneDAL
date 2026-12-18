#===============================================================================
# Copyright contributors to the oneDAL project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
import tempfile
import unittest
from pathlib import Path

from bs4 import BeautifulSoup

from export_markdown import export_site


def write_html(path, content):
    path.write_text(
        f"<html><head></head><body><article class='bd-article'>{content}</article></body></html>",
        encoding="utf-8",
    )


class MarkdownExportTest(unittest.TestCase):
    def test_keeps_content_and_adds_discovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "api").mkdir()
            page = root / "api" / "reference.html"
            write_html(root / "index.html", '<h1>oneDAL</h1><a href="api/reference.html#cpp-api">API</a>')
            write_html(
                page,
                r"""
                <section id="cpp-api"><h1>API</h1>
                <div role="tablist">
                  <button role="tab" aria-controls="cpu">CPU</button>
                  <button role="tab" aria-controls="gpu">GPU</button>
                </div>
                <div role="tabpanel" id="cpu"><p>CPU example</p></div>
                <div role="tabpanel" id="gpu" hidden><p>GPU example</p></div>
                <div class="highlight-cpp"><pre>dal::train(desc, input);</pre></div>
                <table><tr><th>Metric</th><th>Value</th></tr>
                       <tr><td colspan="2"><span class="math">\(x_i\)</span></td></tr></table>
                <figure><img src="../diagram.png" alt="Rows contain observations">
                  <figcaption>Input table layout</figcaption>
                </figure></section>
                """,
            )
            index = root / "source.txt"
            index.write_text("# oneDAL\n\n## API\n\n- [Reference](api/reference.md)\n", encoding="utf-8")

            export_site(root, index)
            export_site(root, index)

            start = (root / "index.md").read_text(encoding="utf-8")
            self.assertIn("[API](api/reference.md#cpp-api)", start)
            markdown = page.with_suffix(".md").read_text(encoding="utf-8")
            for content in (
                'id="cpp-api"', "**CPU**", "**GPU**", "CPU example", "GPU example", "``` cpp",
                "dal::train(desc, input);", "Metric", "Value", r"x_i", 'colspan="2"',
                "Rows contain observations", "../diagram.png", "Input table layout",
            ):
                with self.subTest(content=content):
                    self.assertIn(content, markdown)
            html = BeautifulSoup(page.read_text(encoding="utf-8"), "html.parser")
            alternate = html.select('link[rel="alternate"][type="text/markdown"]')
            self.assertEqual([link["href"] for link in alternate], ["reference.md"])
            describedby = html.select('link[rel="describedby"]')
            self.assertEqual([link["href"] for link in describedby], ["../llms.txt"])
            self.assertEqual((root / "llms.txt").read_bytes(), index.read_bytes())

    def test_rejects_missing_index_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            page = root / "index.html"
            write_html(page, "<h1>oneDAL</h1>")
            index = root / "source.txt"
            index.write_text("# oneDAL\n\n## API\n\n- [FAQ](faq.md)\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, r"no Markdown page for faq\.md"):
                export_site(root, index)
            self.assertFalse((root / "llms.txt").exists())
            self.assertNotIn("describedby", page.read_text(encoding="utf-8"))

    @unittest.skipUnless(os.environ.get("DOCS_HTML_DIR"), "requires a built documentation site")
    def test_published_site(self):
        root = Path(os.environ["DOCS_HTML_DIR"]).resolve()
        markdown_paths = set(root.rglob("*.md"))
        self.assertIn(root / "index.md", markdown_paths)
        for page in root.rglob("*.html"):
            if any(part.startswith((".", "_")) for part in page.relative_to(root).parts[:-1]):
                continue
            with self.subTest(page=page.relative_to(root)):
                self.assertIn(page.with_suffix(".md"), markdown_paths)
                soup = BeautifulSoup(page.read_text(encoding="utf-8").split("</head>", 1)[0], "html.parser")
                alternate = soup.select_one('link[rel="alternate"][type="text/markdown"]')
                self.assertIsNotNone(alternate)
                self.assertEqual(alternate["href"], page.with_suffix(".md").name)
                index_link = soup.select_one('link[rel="describedby"]')
                self.assertIsNotNone(index_link)
                self.assertEqual((page.parent / index_link["href"]).resolve(), root / "llms.txt")

        index = (root / "llms.txt").read_text(encoding="utf-8")
        targets = re.findall(r"^\s*- \[[^\]]+\]\(([^)]+)\)", index, re.MULTILINE)
        self.assertTrue(targets)
        for target in targets:
            self.assertIn(root / target, markdown_paths)
