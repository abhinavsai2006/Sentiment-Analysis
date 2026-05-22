# Bugfix Requirements Document

## Introduction

This document specifies the requirements for fixing overlapping elements and formatting issues in LaTeX research paper figures. The paper uses IEEE journal format with TikZ-based diagrams. Multiple figures currently have overfull hbox warnings causing elements to exceed column width, overlap with tables, and display incorrectly positioned or undersized content.

The affected figures include:
- **Fig1** (fig1_architecture.tex): Lexicon-Guided Architecture with misaligned arrows
- **Fig2** (sparse_hybrid_ensemble.tex): Sparse Hybrid Ensemble that renders too small
- **Fig4** (fig4_preprocessing.tex): Preprocessing Pipeline with severe width overflow (833.66pt too wide)
- **Additional figures**: Multiple other figures with overfull hbox warnings

## Bug Analysis

### Current Behavior (Defect)

1.1 WHEN fig4_preprocessing.tex is compiled THEN the system produces an overfull hbox warning of 833.66pt too wide causing the figure to overlap with Table 2, Table 3, and Table 4

1.2 WHEN fig1_architecture.tex is compiled THEN the arrows in the neural pathway and symbolic pathway are positioned below the boxes instead of being properly aligned with box edges

1.3 WHEN sparse_hybrid_ensemble.tex is compiled THEN the figure renders at an inappropriately small size making it difficult to read

1.4 WHEN any figure with overfull hbox warnings is compiled THEN the figure elements exceed the column width boundary (\columnwidth) causing layout violations

1.5 WHEN figures with excessive node distances or wide minimum widths are compiled THEN the TikZ diagrams generate overfull hbox warnings and overlap with surrounding content

1.6 WHEN fig1_architecture.tex annotations are rendered THEN the text annotations (e.g., "lexically biased attention", "confidence calibration") may overlap with diagram elements

1.7 WHEN preprocessing pipeline nodes contain multi-line text THEN the horizontal spacing causes the total width to exceed column constraints

### Expected Behavior (Correct)

2.1 WHEN fig4_preprocessing.tex is compiled THEN the system SHALL produce no overfull hbox warnings and the figure SHALL fit within \columnwidth without overlapping any tables

2.2 WHEN fig1_architecture.tex is compiled THEN the arrows in the neural pathway and symbolic pathway SHALL be properly aligned connecting box edges without positioning below boxes

2.3 WHEN sparse_hybrid_ensemble.tex is compiled THEN the figure SHALL render at an appropriate readable size that fits within \columnwidth

2.4 WHEN any figure is compiled THEN the system SHALL produce no overfull hbox warnings and all figure elements SHALL remain within the column width boundary

2.5 WHEN figures with TikZ diagrams are compiled THEN the node distances, minimum widths, and spacing SHALL be adjusted to fit within \columnwidth constraints

2.6 WHEN fig1_architecture.tex annotations are rendered THEN the text annotations SHALL be positioned to avoid overlapping with diagram elements while remaining readable

2.7 WHEN preprocessing pipeline nodes contain multi-line text THEN the horizontal spacing and node widths SHALL be optimized to fit the entire pipeline within column constraints

2.8 WHEN all figures are compiled THEN the LaTeX compilation log SHALL show zero overfull hbox warnings for figure content

### Unchanged Behavior (Regression Prevention)

3.1 WHEN figures use the figures_common.tex style definitions THEN the system SHALL CONTINUE TO apply consistent styling (fonts, colors, line widths, rounded corners)

3.2 WHEN fig1_architecture.tex is rendered THEN the system SHALL CONTINUE TO display all components (Input, Preprocessing, Transformer Encoder, Multi-Head Self-Attention, Lexicon-Guided Attention, Neural Confidence, Lexicon Scoring, Rule Engine, Calibration, Symbolic Confidence, Entropy Router, Dynamic Sparse Gate, Meta Fusion Layer, Prediction Head, Explainability, Deployment API)

3.3 WHEN sparse_hybrid_ensemble.tex is rendered THEN the system SHALL CONTINUE TO display all components (Raw Text Input, Preprocessing & Normalization, Transformer Encoder, Syntactic Rule Engine, LGA Mechanism, Platt Calibration, Entropy Router, Meta-Classifier Fusion, Explainability Outputs, Deployment Layer, Final Prediction)

3.4 WHEN fig4_preprocessing.tex is rendered THEN the system SHALL CONTINUE TO display all preprocessing steps in sequence (Raw Text, HTML Cleaning, URL/Mention Removal, Contraction Expansion, Emoji Translation, Tokenization, Negation Handling, Stopword Filtering, Final Tokens)

3.5 WHEN figures are compiled with adjustbox or resizebox THEN the system SHALL CONTINUE TO scale figures proportionally maintaining aspect ratios

3.6 WHEN figures use black-and-white publication-grade styling THEN the system SHALL CONTINUE TO use grayscale fills and avoid color dependencies

3.7 WHEN the main.tex document is compiled THEN the system SHALL CONTINUE TO successfully compile all sections and produce a complete PDF output

3.8 WHEN figures use TikZ positioning libraries THEN the system SHALL CONTINUE TO support relative positioning (above, below, left, right) and coordinate-based layouts
