# How Can Natural Language Processing Reveal Thematic and Semantic Relationships in AI Governance? A Comparative Analysis across Ten Jurisdictions

<div align="center">
  <h2>LexiLaw</h2>
  <p><strong>Computational analysis of AI governance instruments</strong></p>
  <p>
    <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
    <a href="https://jupyter.org/"><img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&amp;logo=jupyter&amp;logoColor=white"></a>
    <a href="https://scikit-learn.org/"><img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&amp;logo=scikitlearn&amp;logoColor=white"></a>
    <a href="https://spacy.io/"><img alt="spaCy" src="https://img.shields.io/badge/spaCy-09A3D5?style=flat-square&amp;logo=spacy&amp;logoColor=white"></a>
    <a href="https://sbert.net/"><img alt="Sentence-BERT" src="https://img.shields.io/badge/Sentence--BERT-55468A?style=flat-square"></a>
    <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white"></a>
    <a href="https://networkx.org/"><img alt="NetworkX" src="https://img.shields.io/badge/NetworkX-277D7A?style=flat-square"></a>
    <a href="https://matplotlib.org/"><img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-475569?style=flat-square"></a>
  </p>
  <p>Research artifact &nbsp;·&nbsp; 2021–2025 &nbsp;·&nbsp; Unpublished manuscript</p>
  <p>Raphael Di Giorgio · Aquiles Esau da Silva Reis · Rayele Moreira · Ariel Soares Teles</p>
  <p><em>Federal University of Delta do Parnaíba, Brazil</em></p>
  <p>
    <a href="#research-overview">Overview</a> &nbsp;·&nbsp;
    <a href="#selected-results">Results</a> &nbsp;·&nbsp;
    <a href="#reproduce-from-archived-outputs">Reproduce</a> &nbsp;·&nbsp;
    <a href="#research-materials">Materials</a> &nbsp;·&nbsp;
    <a href="#citation-and-rights">Cite</a>
  </p>
  <table>
    <tr>
      <td align="center" width="25%"><strong>18</strong><br>Analytical units</td>
      <td align="center" width="25%"><strong>10</strong><br>Jurisdictions</td>
      <td align="center" width="25%"><strong>91</strong><br>English-text pairs</td>
      <td align="center" width="25%"><strong>153</strong><br>Multilingual pairs</td>
    </tr>
  </table>
  <img src="figures/background_text_as_data.png" width="96%" alt="Four computational representations of an illustrative regulatory passage: lexical features, topic distributions, word co-occurrence networks and semantic embeddings">
  <p><sub>Figure 1 of the manuscript. Author-supplied, AI-assisted conceptual illustration.</sub></p>
</div>

---

## Research overview

LexiLaw examines which themes recur across AI governance instruments, how lexical and semantic representations rank their relationships, and how selected instruments compare across time and institutional settings. Documentary readings examine who must act, under which conditions and with what authority.

The study retains individual instruments and legislative stages as analytical units, rather than aggregating each jurisdiction into a single observation. The purposive corpus captures institutional variety without claiming global representativeness.

**Analytical coverage**

| Corpus | Units | Methods |
| :--- | ---: | :--- |
| Historical: Brazil, European Union and United States | 6 | LDA, co-occurrence networks, Louvain communities and lexical similarity including Dice |
| English analytical texts, including translations | 14 | TF-IDF and Jaccard across 91 pairs; eight additional instruments projected onto the frozen historical topic model |
| Multilingual corpus | 18 | Sentence-BERT across 153 pairs; document exclusion, embedding centering and language-sensitive diagnostics |

The expanded corpus includes Australia, Canada, Chile, China, Japan, South Korea and the United Kingdom.

## Selected results

<div align="center">
  <img src="figures/06-topic-profiles.png" width="88%" alt="Five-topic profiles for six historical units and eight frozen projections">
  <p><sub>Topic distributions from the descriptive five-topic reference model.</sub></p>
  <img src="figures/01-agreement.png" width="96%" alt="Pairwise agreement between TF-IDF, Jaccard and Sentence-BERT on the 91 shared English-text pairs">
  <p><sub>Agreement between lexical and semantic representations on common support.</sub></p>
</div>

| Comparison | Spearman's rho | After minimum-length adjustment |
| :--- | ---: | ---: |
| TF-IDF / Jaccard | 0.914 | 0.803 |
| SBERT / TF-IDF | 0.806 | 0.736 |
| SBERT / Jaccard | 0.680 | 0.540 |

TF-IDF and Jaccard show the closest rank agreement. This ordering persists under the reported length adjustments and single-document exclusions. The correlation between SBERT similarity and minimum document length decreases from 0.604 to 0.150 after subtracting the unweighted document centroid across the full panel.

<div align="center">
  <img src="figures/03-centering.png" width="76%" alt="Rank changes across 153 document pairs before and after embedding centering">
  <p><sub>Embedding geometry changes pair rankings; these changes do not establish greater legal validity.</sub></p>
</div>

These are descriptive results on the selected corpus. Textual similarity does not establish legal equivalence, regulatory influence or causal policy diffusion. The archive retains original and corrected scenarios, and documents translation and provenance limitations.

[All figures](figures) · [Exhibit index](docs/exhibits.csv) · [Methodological details](docs/methods.md)

---

## Reproduce from archived outputs

Use Python 3.11 and Liberation Sans. Run the commands from the repository root in a dedicated environment. The pinned direct dependencies are listed in [requirements.txt](requirements.txt).

```sh
python -m pip install -r requirements.txt
python tests/verify.py
python scripts/figures.py
```

The verifier regenerates 15 descriptive tables, recovers all 70 reported topic shares from segment posteriors and weights, and checks similarity diagnostics. The figure script renders eleven analytical figures. Recomputed materials are written to `build/`. If Liberation Sans is available as local font files, pass their directory using `--font-dir` to the figure command.

**Scope of public reproduction.** These commands reproduce deterministic secondary results from archived measurements. End-to-end re-execution of the fitted models requires authorized analytical texts, translations, embedding arrays, model objects and the recorded environments. See [Methods and reproduction conditions](docs/methods.md).

## Research materials

| Location | Contents |
| :--- | :--- |
| [Corpus register](data/corpus.csv) | Official sources, analytical languages, hashes and method eligibility |
| [Results](results) | Original and corrected matrices, model and network diagnostics |
| [Supplementary tables](supplementary) | Topic evidence, robustness checks, vocabulary profiles and evidence locators |
| [Figures](figures) | Manuscript and supplementary figures |
| [Notebooks](notebooks) / [Analysis code](src) | Historical fit, expansion, controlled correction and documentary analyses |
| [Recorded environments](environment) | Software and model configuration |
| [Artifact map](docs/artifact-map.csv) | Source identifiers, publication paths, hashes and excerpt restrictions |
| [Integrity manifest](SHA256SUMS.txt) | SHA-256 checksums for distributed files |

## Citation and rights

Please cite the accompanying study using the author order and title recorded in [CITATION.cff](CITATION.cff), and identify the repository commit used. The manuscript is unpublished; no journal acceptance or DOI is claimed.

No open license has been granted for the software, figures or derived tables. Source documents, translations and pretrained models remain subject to their respective rights and access conditions. Contact the corresponding author for access to the hash-identified analytical snapshots.

---

<div align="center">
  <sub>LexiLaw · Federal University of Delta do Parnaíba · Research artifact</sub>
</div>
