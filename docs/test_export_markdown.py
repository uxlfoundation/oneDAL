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
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt


@unittest.skipUnless(os.environ.get("DOCS_HTML_DIR"), "requires a built documentation site")
class MarkdownExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["DOCS_HTML_DIR"]).resolve()
        cls.renderer = MarkdownIt().enable("table")

    def test_published_site(self):
        root = self.root
        index = root / "llms.txt"
        self.assertTrue(index.is_file())
        for page in root.rglob("*.html"):
            if any(part.startswith((".", "_")) for part in page.relative_to(root).parts[:-1]):
                continue
            with self.subTest(page=page.relative_to(root)):
                head = BeautifulSoup(page.read_text(encoding="utf-8").split("</head>", 1)[0], "html.parser")
                alternates = head.select('link[rel="alternate"][type="text/markdown"]')
                indexes = head.select('link[rel="describedby"]')
                if page in (root / "genindex.html", root / "search.html"):
                    self.assertFalse(alternates)
                    self.assertFalse(indexes)
                    continue

                self.assertEqual(len(alternates), 1)
                self.assertEqual(page.parent / unquote(alternates[0]["href"]), page.with_suffix(".html.md"))
                for suffix in (".html.md", ".md"):
                    self.assertTrue(page.with_suffix(suffix).read_text(encoding="utf-8").strip())

                self.assertEqual(len(indexes), 1)
                index_target = (page.parent / indexes[0]["href"]).resolve()
                self.assertEqual(index_target.name, "llms.txt")
                self.assertTrue(index_target.is_relative_to(root))
                self.assertTrue(index_target.is_file())

        text = index.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("# oneDAL\n\n> "))
        sitemap = BeautifulSoup(self.renderer.render(text), "html.parser")
        targets = [node["href"] for node in sitemap.select("li a[href]")]
        self.assertIn("index.html.md", targets)
        self.assertIn("api/index.html.md", targets)
        self.assertIn("llms-full.txt", targets)
        self.assertTrue((root / "llms-full.txt").read_text(encoding="utf-8").strip())
        self.assertTrue((root / "api/llms.txt").is_file())
        for target in targets:
            with self.subTest(target=target):
                self.assertFalse(urlsplit(target).scheme)
                self.assertTrue((root / unquote(target)).is_file())

    def test_markdown_links_and_assets(self):
        documents = {}
        for page in self.root.rglob("*.md"):
            html = BeautifulSoup(self.renderer.render(page.read_text(encoding="utf-8")), "lxml")
            documents[page] = (
                {node["id"] for node in html.select("[id]")},
                [node.get("href") or node.get("src") for node in html.select("a[href], img[src]")],
            )

        for page, (_, urls) in documents.items():
            for link in filter(None, urls):
                url = urlsplit(link)
                if url.scheme or url.netloc or url.path.startswith("/"):
                    continue
                with self.subTest(page=page.relative_to(self.root), link=link):
                    target = (page.parent / unquote(url.path)).resolve() if url.path else page
                    self.assertTrue(target.is_file())
                    if url.fragment and target in documents:
                        self.assertIn(unquote(url.fragment), documents[target][0])

    def test_markdown_content(self):
        cases = {
            "api/algorithms/clustering/kmeans": ('id="_CPPv4', 'colspan="3"', "Programming Interface"),
            "examples/cpp/kmeans_lloyd_dense_batch": ("```cpp", "dal::train(kmeans_desc"),
            "daal/algorithms/kmeans/computation-distributed": (
                r"$n_i \times p$", "Each local node applies the current centroids",
                "K-Means Computation: Distributed Processing, Step 1 - on Local Nodes",
            ),
        }
        for path, snippets in cases.items():
            contents = self.read_markdown(path)
            for snippet in snippets:
                with self.subTest(path=path, snippet=snippet):
                    self.assertIn(snippet, contents)

        requirements = self.read_markdown("system-requirements")
        self.assertRegex(requirements, r"(?s)\*\*GPU\*\*.*Iris.*\*\*CPU\*\*.*Intel Atom")

    def read_markdown(self, docname):
        page = self.root / f"{docname}.md"
        if not page.is_file():
            page = self.root / f"{docname}.html.md"
        return page.read_text(encoding="utf-8")
