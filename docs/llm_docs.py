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

import posixpath
from html import escape
from urllib.parse import quote

from docutils import nodes
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin
from sphinx_llm.markdown_builder import SphinxLlmMarkdownBuilder, SphinxLlmMarkdownTranslator
from sphinx_markdown_builder.contexts import SubContext, SubContextParams, TableContext
from sphinx_tabs.tabs import SphinxTabsTablist


def render_table_math(content, options):
    tex = escape(content)
    return rf'\[{tex}\]' if options['display_mode'] else rf'\({tex}\)'


TABLE_MARKDOWN = MarkdownIt().use(dollarmath_plugin, renderer=render_table_math)


class SpanningTableContext(TableContext):
    def __init__(self, params):
        super().__init__(params)
        self.spans = []

    def add_entry(self, entry):
        rowspan = entry.get('morerows', 0) + 1
        colspan = entry.get('morecols', 0) + 1
        attributes = f' rowspan="{rowspan}"' if rowspan > 1 else ''
        if colspan > 1:
            attributes += f' colspan="{colspan}"'
        self.spans.append(attributes)

    def make(self):
        spans = iter(self.spans)
        table = ['<table>']
        for group, tag, rows in (('thead', 'th', self.headers), ('tbody', 'td', self.body)):
            if not rows:
                continue
            table.append(f'<{group}>')
            for row in rows:
                table.append('<tr>')
                for cell in row:
                    content = TABLE_MARKDOWN.render(''.join(cell)).strip()
                    table.append(f'<{tag}{next(spans)}>{content}</{tag}>')
                table.append('</tr>')
            table.append(f'</{group}>')
        table.append('</table>')
        context = SubContext()
        context.add(self.internal_context.make())
        context.add('\n'.join(table), prefix_eol=2)
        return context.make()


class OneDALMarkdownTranslator(SphinxLlmMarkdownTranslator):
    def _add_anchor(self, anchor):
        if self.builder.current_doc_name != self.config.llms_txt_override_source:
            super()._add_anchor(anchor)

    visit_comment = SphinxLlmMarkdownTranslator._skip
    visit_toctree = SphinxLlmMarkdownTranslator._skip
    visit_desc_inline = SphinxLlmMarkdownTranslator._pass
    visit_admonition = SphinxLlmMarkdownTranslator._pass

    def visit_target(self, node):
        super().visit_target(node)
        if not any(attribute in node for attribute in ('refuri', 'refid', 'refname')):
            for anchor in node['ids']:
                self._add_anchor(anchor)

    def visit_citation(self, node):
        for anchor in node['ids']:
            self._add_anchor(anchor)
        self.add(f'**[{node[0].astext()}]** ', prefix_eol=2)

    def visit_label(self, node):
        if isinstance(node.parent, nodes.citation):
            raise nodes.SkipNode
        super().visit_label(node)

    def visit_attribution(self, node):
        self.add('-- ', prefix_eol=1, suffix_eol=0)

    def visit_caption(self, node):
        self.ensure_eol(2)

    def depart_caption(self, node):
        self.ensure_eol(2)

    def visit_image(self, node):
        asset = self.builder.env.images.get(node['uri'])
        if asset is None:
            super().visit_image(node)
            return
        directory = posixpath.dirname(self.builder.current_doc_name) or '.'
        uri = posixpath.relpath(f'_images/{asset[1]}', directory)
        self.add(f'![{node.get("alt", "image")}]({quote(uri)})', prefix_eol=2, suffix_eol=2)

    def visit_SphinxTabsTablist(self, node):
        raise nodes.SkipNode

    def visit_SphinxTabsPanel(self, node):
        # HTML doctrees store tab labels separately from their panels.
        tablist = node.parent[0]
        if isinstance(tablist, SphinxTabsTablist):
            label = next(tab for tab in tablist if node['aria-labelledby'] in tab['ids'])
            self.ensure_eol(2)
            nodes.strong('', '', *label.deepcopy().children).walkabout(self)
            self.ensure_eol(2)

    def visit_table(self, node):
        if any(entry.get('morecols') or entry.get('morerows') for entry in node.findall(nodes.entry)):
            # Markdown pipe tables cannot represent merged cells.
            self._push_context(SpanningTableContext(SubContextParams(2, 1)))
        else:
            super().visit_table(node)

    depart_table = SphinxLlmMarkdownTranslator._pop_context

    def visit_entry(self, node):
        super().visit_entry(node)
        if isinstance(self.ctx, SpanningTableContext):
            self.ctx.add_entry(node)


def set_full_index_tag(app, config):
    """Expose the bulk download in the curated index when it is published."""
    if config.llms_txt_enabled and config.llms_txt_full_build:
        app.tags.add('llms_full')


def setup(app):
    app.set_translator(SphinxLlmMarkdownBuilder.name, OneDALMarkdownTranslator)
    app.connect('config-inited', set_full_index_tag)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
