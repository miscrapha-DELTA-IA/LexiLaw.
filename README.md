# How Can Natural Language Processing Reveal Thematic and Semantic Relationships in AI Governance? A Comparative Analysis across Ten Jurisdictions

LexiLaw accompanies an unpublished study of 18 analytical units from ten jurisdictions. The study asks which themes recur across AI governance instruments, how lexical and semantic representations rank their relationships, and how selected instruments compare across time and institutional settings. Documentary comparisons examine who must act, under which conditions and with what authority.

| Analytical coverage | Instruments | Methods |
| --- | ---: | --- |
| Historical corpus from Brazil, the European Union and the United States | 6 | Latent Dirichlet allocation (LDA), co-occurrence networks and Louvain communities, lexical comparisons including Dice |
| English analytical texts, including translations | 14 | Expanded TF-IDF and Jaccard similarity across 91 pairs. Eight additional instruments projected onto the frozen historical topic model |
| Multilingual corpus | 18 | Sentence-BERT (SBERT) similarity across 153 pairs, document exclusion, embedding centering and language-sensitive diagnostics |

TF-IDF and Jaccard showed the closest rank agreement on common support (Spearman’s ρ = 0.914). Length adjustment and document exclusion assess sensitivity to the composition of that support. Passages selected for close reading place computational relationships in their legal and institutional context. The purposive corpus supports comparisons among these texts. It cannot establish regulatory influence or legal equivalence.

## Reproduce from archived outputs

Use Python 3.11 and Liberation Sans. The direct dependency versions in [requirements.txt](requirements.txt) were used for the secondary checks. Run the following commands from the repository root in a dedicated environment.

```sh
python -m pip install -r requirements.txt
python tests/verify.py
python scripts/figures.py
```

If Liberation Sans is available as local font files, pass their directory with `--font-dir` to the figure command. Recomputed tables and figures are written under `build/`. The verifier regenerates 15 descriptive tables, then checks topic shares and similarity diagnostics. The topic check combines segment posteriors with the effective historical weights to recover all 70 reported shares. Similarity checks start from archived measurements and retain each metric’s eligible pairs. Figure 1 is the approved, author-supplied AI-assisted illustration. The figure command renders the eleven analytical figures.

## Materials

| Location | Contents |
| --- | --- |
| [Corpus register](data/corpus.csv) | Source records, analytical languages, hashes and method eligibility |
| [Results](results) and [supplementary tables](supplementary) | Original and corrected matrices, topic and network diagnostics, evidence locators and vocabulary profiles |
| [Figures](figures) and [exhibit index](docs/exhibits.csv) | Manuscript and supplementary figures, with input and program mappings |
| [Notebooks](notebooks), [analysis code](src) and [recorded environments](environment) | Historical fit, expansion, controlled correction and documentary analyses |
| [Methodology and access](docs/methods.md) | Restricted inputs, model revisions, execution requirements and interpretation limits |
| [Artifact map](docs/artifact-map.csv) | Historical identifiers, publication paths, SHA-256 digests and excerpt restrictions |

## Citation and rights

Use the author order and title in [CITATION.cff](CITATION.cff) and identify the commit used. No open license has been granted for the software, figures or derived tables. Source documents, translations and pretrained models are subject to their respective rights and access conditions. Contact the corresponding author for access to the hash-identified analytical snapshots.
