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

import argparse
import re
import subprocess
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from bs4 import BeautifulSoup


def document_html(page, pages):
    soup = BeautifulSoup(page.read_text(encoding="utf-8"), "html.parser")
    article = soup.select_one("article.bd-article")
    if article is None:
        raise ValueError(f"{page}: missing Sphinx article")

    for label in article.select('button[role="tab"][aria-controls]'):
        panel = article.find(id=label["aria-controls"])
        if panel is None:
            raise ValueError(f"{page}: missing panel for {label.get_text(strip=True)}")
        heading = soup.new_tag("strong")
        heading.string = label.get_text(strip=True)
        paragraph = soup.new_tag("p")
        paragraph.append(heading)
        panel.insert(0, paragraph)
    for element in article.select('[role="tablist"], .headerlink'):
        element.decompose()

    for code in article.select("pre"):
        highlight = code.find_parent(class_=re.compile(r"^highlight-"))
        if highlight is not None:
            language = next(name[10:] for name in highlight["class"] if name.startswith("highlight-"))
            code["class"] = [language if language != "default" else "text"]

    for element in article.select("figure, figcaption"):
        element.name = "div"

    # Pandoc regenerates heading IDs. Keep Sphinx's cross-reference targets.
    for element in article.select("[id]"):
        anchor = soup.new_tag("a", id=element.attrs.pop("id"))
        if element.name in {"dt", "p", "span", "h1", "h2", "h3", "h4", "h5", "h6"}:
            element.insert(0, anchor)
        else:
            paragraph = soup.new_tag("p")
            paragraph.append(anchor)
            element.insert_before(paragraph)

    for link in article.select("a[href]"):
        url = urlsplit(link["href"])
        if url.scheme or url.netloc or not url.path.endswith(".html"):
            continue
        target = (page.parent / unquote(url.path)).resolve()
        if target in pages and target.name != "search.html":
            link["href"] = url._replace(path=url.path.removesuffix(".html") + ".md").geturl()

    # GFM pipe tables cannot represent merged cells.
    for table in article.select("table"):
        if table.select_one("td[rowspan], td[colspan], th[rowspan], th[colspan]"):
            block = soup.new_tag("pre", attrs={"class": "onedal-html-table"})
            block.string = table.decode()
            table.replace_with(block)

    return article.decode_contents()


def convert_page(page, pages):
    if page.name == "search.html":
        return "# Search\n\n[Search the documentation](search.html).\n"

    content = document_html(page, pages)
    result = subprocess.run(
        [
            "pandoc",
            "--from=html-native_divs-native_spans+tex_math_single_backslash",
            "--to=gfm+tex_math_dollars",
            "--mathjax",
            f"--lua-filter={Path(__file__).with_name('preserve_tables.lua')}",
            "--wrap=none",
            "--fail-if-warnings",
        ],
        input=content,
        capture_output=True,
        encoding="utf-8",
    )
    if result.returncode:
        raise ValueError(f"{page}: Pandoc conversion failed\n{result.stderr}")
    if not result.stdout.strip():
        raise ValueError(f"{page}: Markdown output is empty")
    return result.stdout


def add_discovery_links(page, root):
    html = page.read_text(encoding="utf-8")
    depth = len(page.relative_to(root).parent.parts)
    index = "../" * depth + "llms.txt"
    alternate = f'<link rel="alternate" type="text/markdown" href="{quote(page.with_suffix(".md").name)}">'
    describedby = f'<link rel="describedby" href="{index}">'
    links = [tag for tag in (alternate, describedby) if tag not in html]
    if links:
        head, end_head, rest = html.partition("</head>")
        if not end_head:
            raise ValueError(f"{page}: missing Sphinx HTML head")
        page.write_text(f"{head}  " + "\n  ".join(links) + f"\n{end_head}{rest}", encoding="utf-8")


def export_site(root, index_path):
    root = root.resolve()
    pages = {
        page
        for page in root.rglob("*.html")
        if not any(part.startswith((".", "_")) for part in page.relative_to(root).parts[:-1])
    }
    if root / "index.html" not in pages:
        raise ValueError(f"{root}: missing Sphinx index.html")

    index = index_path.read_text(encoding="utf-8")
    markdown_paths = {page.with_suffix(".md").relative_to(root).as_posix() for page in pages}
    for target in re.findall(r"^\s*- \[[^\]]+\]\(([^)]+)\)", index, re.MULTILINE):
        if target not in markdown_paths:
            raise ValueError(f"{index_path}: no Markdown page for {target}")

    for page in sorted(pages):
        page.with_suffix(".md").write_text(convert_page(page, pages), encoding="utf-8")
    (root / "llms.txt").write_text(index, encoding="utf-8")
    for page in sorted(pages):
        add_discovery_links(page, root)
    print(f"Exported {len(pages)} Markdown pages and llms.txt to {root}")


def main():
    parser = argparse.ArgumentParser(description="Export Markdown beside the oneDAL HTML documentation.")
    parser.add_argument("html_dir", type=Path, help="Sphinx HTML output directory")
    parser.add_argument("--index", type=Path, default=Path(__file__).with_name("llms.txt"))
    args = parser.parse_args()
    try:
        export_site(args.html_dir, args.index)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
