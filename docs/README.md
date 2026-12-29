<!-- file: README.md
******************************************************************************
* Copyright 2014 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/-->

# Authoring and Editing

## Cross references (internal links)

To create a cross reference from one page of this document to another page,
ensure that an explicit target is used so that the cross reference is pointing
to a unique identifier, rather than a heading that could be repeated somewhere
else in the document.

The syntax for explicit targets is as follows:

For the target:

```none
.. _my-page:

My Page of Information
~~~~~~~~~~~~~~~~~~~~~~

```


For the cross reference:

```none
To learn more about my information, see :ref:`My Page of Information <my-page>`
```

To learn more about explicit targets, see:
<https://docs.readthedocs.io/en/stable/guides/cross-referencing-with-sphinx.html#explicit-targets>


# Build oneDAL documentation

Our documentation is written in restructured text markup and built with [Sphinx](http://www.sphinx-doc.org/en/master/).

## Software requirements

- Python 3.12 or later
- `pip` package manager
- Doxygen for the C++ API reference

## Generate documentation

To build oneDAL documentation locally:

1. Clone the repository:

		git clone https://github.com/uxlfoundation/oneDAL.git

2. Go to `docs` folder:

		cd oneDAL/docs

3. Install the required Python packages using `pip`:

		pip install -r requirements.txt

4. Run in the command line:

		make html

	The HTML starts at `build/index.html`.

	For the release output, run:

		make html-publish

	[Sphinx-LLM](https://github.com/NVIDIA/sphinx-llm) generates Markdown
	companions (`.html.md` and `.md`) alongside the HTML. Each page advertises
	its canonical companion and the closest `llms.txt`. The root index links
	to `build/llms-full.txt` for bulk reading. The build validates the links.
	Edit `source/llms-index.rst` to update the curated links.
	Use a clean output directory when changing publication formats so obsolete
	files stay out of the release artifact.

	For HTML with the unbranded library name, run `make html-github`.
