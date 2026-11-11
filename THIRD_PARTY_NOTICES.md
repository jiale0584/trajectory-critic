# Third-party research inputs

The original project implementation, third-party test fixtures, and historical trajectory excerpts have different origins. This notice does not relicense upstream material. Original copyright and license headers in retained files remain authoritative.

## Retained public test sources

`reports/test-in-loop-real-4b/public-base-tests/` contains public-base test sources used to freeze a prospective experiment, not newly authored project implementation. Task names and base revisions are recorded in the adjacent `frozen-agent-data.json`. These files retain their source headers and upstream terms:

| Source | Retained task directories | License / upstream source |
|---|---|---|
| Astropy developers | `astropy__astropy-*` | BSD-3-Clause; <https://github.com/astropy/astropy> |
| xarray developers | `pydata__xarray-*` | Apache-2.0; <https://github.com/pydata/xarray> |
| Pylint contributors named in file headers | `pylint-dev__pylint-*` | GPL-2.0 as specified in the source headers; <https://github.com/pylint-dev/pylint> |
| Sphinx team | `sphinx-doc__sphinx-*` | BSD-2-Clause; <https://github.com/sphinx-doc/sphinx> |

License copies are in [`licenses/`](licenses/). The public-base tests were not altered by the 2026-11-11 privacy cleanup. Generated agent patches and trajectory excerpts are experimental artifacts, not upstream releases; their task/repository identities and original input hashes are retained in their experiment manifests. Modified or generated snippets must not be represented as original upstream code. GPL-covered excerpts, including historical qutebrowser patches, retain their upstream GPL terms; a GPL-3.0 copy is included as well.

The separately retained Boltons and more-itertools fixture licenses are already recorded at:

- [`LICENSE-boltons-addlist-iterators.txt`](reports/multifile-gigpo-001/final/LICENSE-boltons-addlist-iterators.txt)
- [`LICENSE-more-itertools-ichunked-boundaries.txt`](reports/multifile-gigpo-001/final/LICENSE-more-itertools-ichunked-boundaries.txt)

## External dependencies and datasets

- mini-SWE-agent: <https://github.com/SWE-agent/mini-swe-agent> (MIT).
- Harbor: <https://github.com/laude-institute/harbor> (Apache-2.0).
- SWE-bench Verified: <https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified>; individual task repositories retain their own licenses.
- `ricdomolm/mini-coder-4b`: the retained author model card reports MIT; <https://huggingface.co/ricdomolm/mini-coder-4b>.
- Qwen model revisions and their terms are identified in the training/configuration records. Model weights, optimizer checkpoints and complete raw datasets are not distributed in this repository.

The 2026-11-11 cleanup changes deployment identifiers in historical evidence copies only; the accompanying redaction manifest records source/sanitized Git trees, replacement counts, and the digest of the locally retained per-file SHA256 audit inventory. Original task source hashes continue to identify original research inputs rather than the sanitized evidence copies.
