# AKGAM: A Public Dataset of Annotations and Knowledge Graph for Aircraft Maintenance
[![Ontology](https://img.shields.io/badge/Ontology-W3ID-success)](https://w3id.org/ZorroOntology)
[![Annotated Corpus](https://img.shields.io/badge/AnnotatedCorpus-Zenodo-blue)](https://doi.org/10.5281/zenodo.17815628)
[![User-Interface](https://img.shields.io/badge/SPARQL-Interface-orange)](https://kai-vu.github.io/zorro/query.html)
[![License](https://img.shields.io/badge/License-CC--BY_4.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)


**License**: CC-BY 4.0  **Version**: v1.0.0 (see ontology for version) **Persistent identifier**: 
https://w3id.org/ZorroOntology (registered via perma-id/w3id.org) **User inteface**:  https://kai-vu.github.io/zorro/query.html
**Zenodo DOI**: https://doi.org/10.5281/zenodo.17815628 **Repository**: https://github.com/kai-vu/zorro

## News
- **December 2026:** We are extending the **vocabulary registry coverage** of the Zorro ontology by preparing its submission to [Linked Open Vocabularies (LOV)](https://lov.linkeddata.es)
- **June 2026:** We published a revised version of the logbook annotations according to aircraft maintenance expert feedback. https://doi.org/10.5281/zenodo.17815628
- We evaluated a representative subset of the logbook annotations together with an aircraft maintenance expert.
- We updated the user interface page to include additional competency questions. https://kai-vu.github.io/zorro/query.html


## Introduction

AKGAM provides a knowledge graph (KG), an annotated corpus, a reproducible population pipeline, and a lightweight competency question (CQ) execution interface. By offering the first Cyber Pysical Ssystem (CPs) KG with full schema governance and end-to-end provenance, AKGAM enables systematic development and benchmarking of KG-based diagnostic methods under realistic CPS conditions.

## Annotated Corpus
We construct an annotated corpus from real aircraft engine maintenance logbooks. Each record in this dataset consists of an identifier, a free-text problem description, and the corresponding maintenance action.  To support KG construction, we extract five diagnostic entities from each entry: problem type, faulty component, location, action type, and action part. These labels capture the essential information required for downstream semantic modelling. To establish ground truth, 500 records were manually annotated. These examples served as ten-shot in-context prompt demonstrations for GPT-4.1-mini, which annotated the remaining 5,669 records. All the annotation were then manually reviewed and corrected, yielding a fully validated corpus suitable as a ground truth. The whole annotated corpus is available at (https://doi.org/10.5281/zenodo.17903357).

## How to run and reuse
**Exploring the AKGAM knowledge graph**
The AKGAM knowledge graph can be explored in two ways: (1) through a local GraphDB installation, or (2) through the online query interface.
1. Uploading the KG in GraphDB. Go through the following steps:
   - Install GraphDB from: https://graphdb.ontotext.com/
   - Create a new GraphDB repository.
   - Upload all the files contained in the following folders: "generated-rdf" , "prompt-extracted", and "part-links".
   - Open the GraphDB SPARQL editor. Copy the SPARQL queries that exist in the issues tab on this Github project.
   - The query results can be inspected directly in GraphDB or exported for further analysis.
2. Using the User interface available at: https://kai-vu.github.io/zorro/query.html. This interface contains a collection of preloaded competency-question queries used in the paper.
   - Run `python -m src.sparql_bar_chart` to execute the default top-problem query (`queries/logbook/01-top10-problem-types.rq`) against the GPT extraction graph and render a horizontal bar chart (`query_bar_chart.png`).
   - Tweak the visualization with options such as `--top-n`, `--orientation`, `--wrap-width`, or `--style` (see `python -m src.sparql_bar_chart --help`).
   - Produce a markdown regression report for all competency questions with `python -m src.competency_report`. Use `--report-path` to control the output location (defaults to `queries/reports/competency-report.md`). Queries are grouped under `queries/documentation/` (documentation-derived knowledge) and `queries/logbook/` (logbook-derived knowledge).

**Constring the AKGAM knowledge graph**
The AKGAM knowledge graph can be constructed as follow:
- Run the end-to-end workflow with `python -m src.build_all`. The makeprov CLI orchestrates the prompt extractions, regex extractions, part linking (SSSOM TSV + TriG) and RDF graph synthesis, skipping steps that are already up to date.
- Individual stages can be executed directly by calling the decorated rules, for example `python -m log_extract_regex`, `python -m log_extract_gpt` (uses cached OpenAI completions by default), `python -m log_extract_ner` (trains + runs spaCy), or `python -m make_rdf`.
- Validate outputs with `python -m pytest`, which parses the generated TriG datasets and the SSSOM TSV to ensure schema compliance.

**Benchmark LLM answers**
- Benchmark LLM answers to documentation-focused competency questions with `python -m src.competency_llm_eval`. By default it extracts depth-1 subgraphs per question; add `--depth N` to widen the neighbourhood, `--full-graph` to fall back to the legacy whole-graph mode, `--model NAME` to pick a different API deployment, `--lenience FRACTION` to permit proportional per-row mismatches during scoring, `--cache-only` to avoid new calls, or `--profile-subgraphs` to dump only the retrieved subgraphs (Turtle under a depth/model/lenience-specific directory) plus JSON telemetry. Outputs are written to `queries/reports/competency_llm_depth-<depth|full>_model-<model>_lenience-<fraction>_{cache,results,report}.json/md`, which capture the retrieval request, triple breakdown, lenience setting, and evaluation metrics for reproducibility.

## Domain Knowledge
We extracted two tables from documents about the Lycoming O-320 engine:

- **Parts Catalog** (from PDF)<br>
Provides full list of parts, in a physical and logical hierarchy. The catalog is structured into sections which correspond to physical (sub)systems of the engine, which contain figures that describe assemblies. Each part description contains the logical type of the part, and has a unique part number.

- **Troubleshooting** (from operator manual PDF)<br>
A table describing frequent observable troubles, possible causes, and remedies.

Then, we enriched this data by treating *GPT4 as a Proxy Expert*, asking it for knowledge that would further integrate this information. The prompt first gives some background information on the engine (from the operator manual), and then asks for structured output about:

- the functions of assemblies and systems in the parts catalog,
- the functional dependencies of systems and assemblies on one another,
- links between problems and components,
- and a classification scheme for part types.

## Historical Records
We extract information from [**MaintNet**](https://people.rit.edu/fa3019/MaintNet/data_aviation.html) ([Akhbardeh et al.](#maintnet)) records of free text fields describing problems and actions.

### Part Links
We link extracted part names to parts from the part catalog.

One of the methods is called Filtered Contextual Bag-of-Words matching.
For every unique extracted part name, we try to find the most likely matching candidates from the part catalog.
First, we try to construct a set of candidates by (exactly) matching the (lemmatized) *last word* (such as "gasket") of the mentioned part name (the head of the noun phrase) to a *type* from the parts catalog (this is the filter).

- If this fails, we return the similarities of the part name with the names of systems and assemblies.
- Else, the set of candidates consists of all parts of the matched type.
We then calculate the similarities of the extracted part name with the candidate descriptions (including the names of their assemblies and systems).
    - If this gives any non-zero similarities, we return those.
    - Else, we collect the descriptions of all neighboring parts in the same assembly for each candidate part. Then we return the similarities between the extracted part name and these texts.

The text similarity function we use is the cosine similarity of TFIDF bag-of-words vectors.

From these weighted candidates, we derive a simplified semantic mapping in SKOS format. High-confidence matches are expressed as skos:exactMatch, while lower-confidence but plausible correspondences are encoded as skos:closeMatch or skos:broadMatch.

### Provenance
Provenance is central to the design of  AKGAM: it supports reproducibility, enables auditing of extraction and linking decisions, and it also allows industrial partners to trace each KG assertion back to its original documents. We capture provenance using `PROVO`, modeling every major pipeline step. Extraction, linking, assembly, and validation as a `prov:Activity`, while datasets, intermediate artifacts, mappings, and KG exports are represented as`prov:Entity`. 
Software components and human curators are modelled as `prov:Agent`.


## Scope and Limit Statement
This resource provides a knowledge graph, an annotated corpus, and a pipeline for constructing both resources. The annotated corpus can be used as ground truth for the evaluation of automatic information extraction methods as well as for ontology population.

The KG is domain-specific and was designed primarily to support fault diagnosis tasks. Although the released KG was instantiaed from aviation maintenance data, the underlying ontology and CQs were designed at a level of abstraction that makes it applicable to a broader range of fault-diagnosis domains involving industrial equipment and machinery.
We acknowledge that the KG is more suitable for research on domain-specific knowledge graphs than for general-purpose knowledge graph applications that covers multiple domains or broad world knowledge.


## Citation
If you reuse AKGAM, please cite the accompanying paper. It is currently under review at ESWC 2027 Resources Track; BibTeX will be added once the venue assigns a citation key.

```bibtex
```

## Licence 
The entire AKGAM components (the ontology, knowledge graph, competency question, annotated corpus) are released under Creative Commons Attribution 4.0 (CC-BY 4.0). 

## Contact
Should you have any questions, please contact Ameneh Naghdipour at a.naghdipour@vu.nl.




### References
- NaghdiPour, A., Kruit, B., Chen,J., and Schlobach, S. (2024). Knowledge Representation and Engineering for Smart Diagnosis of Cyber Physical Systems. SOFLIM2KG-SemIIM@ISWC.
- NaghdiPour, A., Kruit, B., Chen,J., and Schlobach, S. (2024). Intelligent Fault Diagnosis of Cyber Physical Systems using Knowledge Graphs. International Conference Knowledge Engineering and Knowledge Management.
- Akhbardeh, F., Desell, T., & Zampieri, M. (2020, December). MaintNet: A Collaborative Open-Source Library for Predictive Maintenance Language Resources. In Proceedings of the 28th International Conference on Computational Linguistics: System Demonstrations (pp. 7-11).
