# LaTeX Figure Overlap Fix Design

## Overview

This design addresses overlapping elements and formatting issues in LaTeX research paper figures for IEEE journal format. The primary issues are overfull hbox warnings caused by excessive TikZ node spacing, undersized figures, and misaligned arrows. The fix strategy involves:

1. **Fig4 (Preprocessing Pipeline)**: Reduce horizontal spacing from 18mm to 8-10mm between nodes, reduce minimum width from 20mm to 16mm, and adjust node distance to fit within \columnwidth
2. **Fig1 (Architecture)**: Fix arrow positioning by adjusting coordinate calculations and anchor points, reposition text annotations to avoid overlaps
3. **Fig2 (Sparse Hybrid Ensemble)**: Increase figure scale while maintaining \columnwidth constraint by adjusting node distances and minimum sizes

The approach prioritizes minimal changes to preserve existing styling and component visibility while eliminating layout violations.

## Glossary

- **Bug_Condition (C)**: The condition that triggers layout violations - when TikZ figures exceed \columnwidth due to excessive node spacing, minimum widths, or misaligned elements
- **Property (P)**: The desired behavior - figures compile without overfull hbox warnings and fit within \columnwidth while maintaining readability
- **Preservation**: Existing visual styling (colors, fonts, line widths), component visibility, and semantic structure that must remain unchanged
- **Overfull hbox**: LaTeX warning indicating content exceeds the specified width boundary
- **\columnwidth**: IEEE journal column width constraint (~246pt for single column)
- **node distance**: TikZ parameter controlling spacing between adjacent nodes (format: "Ymm and Xmm" for vertical and horizontal)
- **minimum width/height**: TikZ parameters setting minimum node dimensions
- **resizebox**: LaTeX command that scales content to fit specified dimensions (may distort aspect ratio)
- **adjustbox**: LaTeX package providing flexible scaling with aspect ratio preservation
- **anchor**: TikZ reference point on a node (e.g., .west, .east, .north, .south) used for positioning and connections

## Bug Details

### Bug Condition

The bug manifests when TikZ figures are compiled with node spacing, minimum widths, or positioning that causes the total figure width to exceed \columnwidth. The compilation produces overfull hbox warnings and figures overlap with surrounding content (tables, text).

**Formal Specification:**
```
FUNCTION isBugCondition(input)
  INPUT: input of type TikZFigure
  OUTPUT: boolean
  
  RETURN (input.totalWidth > \columnwidth)
         OR (input.hasOverfullHboxWarning)
         OR (input.arrowsPositionedIncorrectly)
         OR (input.annotationsOverlap)
         OR (input.rendersTooSmall)
END FUNCTION
```

### Examples

- **Fig4 Preprocessing Pipeline**: Node distance of 18mm between 9 nodes with 20mm minimum width produces total width of ~850pt, exceeding \columnwidth (~246pt) by 833.66pt → causes overlap with Tables 2, 3, 4
- **Fig1 Architecture**: Arrows connecting neural/symbolic pathways positioned below boxes instead of at box edges → visual misalignment
- **Fig2 Sparse Hybrid Ensemble**: Figure renders too small to read comfortably despite fitting within \columnwidth → readability issue
- **Fig4 Multi-line Text**: Nodes with text like "HTML Cleaning \\\\ (strip tags, normalize)" consume excessive horizontal space → contributes to width overflow

## Expected Behavior

### Preservation Requirements

**Unchanged Behaviors:**
- All figures must continue using figures_common.tex style definitions (fonts, colors, line widths, rounded corners)
- All components in each figure must remain visible with identical labels and semantic structure
- Figures must continue using grayscale fills (black!6, black!8, black!12) for publication-grade black-and-white styling
- TikZ positioning libraries (relative positioning, coordinate-based layouts) must continue to function
- Aspect ratios must be preserved when using adjustbox or resizebox
- Main.tex document must compile successfully producing complete PDF output

**Scope:**
All inputs that do NOT involve the specific buggy figures (fig1_architecture.tex, sparse_hybrid_ensemble.tex, fig4_preprocessing.tex) should be completely unaffected by this fix. This includes:
- Other figures in the paper
- Text content and tables
- Bibliography and references
- Document structure and formatting

## Hypothesized Root Cause

Based on the bug description and code analysis, the most likely issues are:

1. **Excessive Horizontal Spacing (Fig4)**: The preprocessing pipeline uses `node distance=10mm and 12mm` combined with `right=18mm of` positioning, creating cumulative spacing of ~30mm per node. With 9 nodes, this produces ~270mm total width, far exceeding \columnwidth (~88mm for IEEE single column).
   - The `minimum width=20mm` setting further exacerbates the issue
   - Multi-line text in nodes (e.g., "HTML Cleaning \\\\ (strip tags, normalize)") adds vertical height but doesn't reduce horizontal footprint

2. **Incorrect Arrow Anchor Points (Fig1)**: The arrows in neural and symbolic pathways may be using default node centers instead of explicit edge anchors (.east, .west), causing them to position below boxes when nodes have vertical offsets.
   - The coordinate-based spine alignment may introduce positioning errors
   - Elbow connectors using `|-` and `-|` may calculate incorrect intersection points

3. **Undersized Node Dimensions (Fig2)**: The sparse hybrid ensemble uses `minimum width=1.6cm` and `minimum height=0.6cm` with `node distance=1.5cm`, producing a compact but potentially too-small figure.
   - The `\scriptsize` font may be unnecessarily small
   - The adjustbox scaling may be reducing the figure below optimal readability

4. **Annotation Positioning (Fig1)**: Text annotations like "lexically biased attention" use `right=0mm of lga, anchor=west`, which places them immediately adjacent to nodes, risking overlap when the figure is scaled with resizebox.

## Correctness Properties

Property 1: Bug Condition - Figures Fit Within Column Width

_For any_ TikZ figure where the bug condition holds (total width exceeds \columnwidth or overfull hbox warnings occur), the fixed figure SHALL compile without overfull hbox warnings, fit entirely within \columnwidth, maintain all component visibility, and preserve readability.

**Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8**

Property 2: Preservation - Styling and Structure Unchanged

_For any_ figure element that is NOT directly involved in the spacing/positioning fix (style definitions, component labels, color schemes, line widths), the fixed code SHALL produce exactly the same visual appearance as the original code, preserving all styling consistency and semantic structure.

**Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8**

## Fix Implementation

### Changes Required

Assuming our root cause analysis is correct:

**File**: `paper/figures/preprocessing/fig4_preprocessing.tex`

**Function**: TikZ preprocessing pipeline diagram

**Specific Changes**:
1. **Reduce Horizontal Node Spacing**: Change `right=18mm of` to `right=8mm of` for all node positioning
   - This reduces inter-node spacing from 18mm to 8mm, saving 10mm × 8 gaps = 80mm total
   - Maintains visual separation while dramatically reducing total width

2. **Reduce Minimum Node Width**: Change `minimum width=20mm` to `minimum width=16mm` in ppstep style
   - Saves 4mm × 9 nodes = 36mm total width
   - Still provides adequate space for text content

3. **Adjust Node Distance**: Change `node distance=10mm and 12mm` to `node distance=8mm and 8mm`
   - Reduces default spacing to match explicit positioning
   - Ensures consistency across all node placements

4. **Optimize Multi-line Text**: Review nodes with `\\` line breaks to ensure they don't unnecessarily increase width
   - Keep existing line breaks for readability
   - Verify that text wrapping is optimal

5. **Wrap in adjustbox**: Replace bare tikzpicture with `\begin{adjustbox}{max width=\columnwidth}...\end{adjustbox}`
   - Provides automatic scaling if manual adjustments are insufficient
   - Preserves aspect ratio

**File**: `paper/figures/architecture/fig1_architecture.tex`

**Function**: Lexicon-guided architecture diagram

**Specific Changes**:
1. **Fix Arrow Anchor Points**: Explicitly specify `.east` and `.west` anchors for all horizontal connections
   - Change `(trans) -- (mha)` to `(trans.east) -- (mha.west)`
   - Apply to all within-branch flows in neural and symbolic pathways

2. **Adjust Elbow Connector Calculations**: Modify confidence-to-router connections to use explicit coordinates
   - Change `(nconf.east) -| ([yshift=6mm]router.west)` to use intermediate coordinate
   - Example: `\coordinate[right=5mm of nconf] (nconf_out); \draw[line] (nconf.east) -- (nconf_out) |- (router.west);`

3. **Reposition Text Annotations**: Move annotations below or above nodes instead of to the right
   - Change `right=0mm of lga, anchor=west` to `below=1mm of lga, anchor=north`
   - Prevents overlap when figure is scaled with resizebox

4. **Verify Background Group Fit**: Ensure background boxes don't extend beyond figure boundaries
   - The `fit=(trans) (mha) (lga) (nconf)` should automatically adjust
   - Add explicit margin if needed: `inner sep=3mm` instead of `inner sep=5mm`

**File**: `paper/figures/sparse_hybrid_ensemble.tex`

**Function**: Sparse hybrid ensemble architecture diagram

**Specific Changes**:
1. **Increase Node Dimensions**: Change `minimum width=1.6cm` to `minimum width=2.0cm` and `minimum height=0.6cm` to `minimum height=0.8cm`
   - Increases node size for better readability
   - Still fits within \columnwidth with adjustbox scaling

2. **Increase Node Distance**: Change `node distance=1.5cm` to `node distance=1.8cm`
   - Provides more breathing room between components
   - Improves visual clarity

3. **Upgrade Font Size**: Change `font=\scriptsize` to `font=\footnotesize` in node style
   - Improves readability without excessive size increase
   - Maintains professional appearance

4. **Verify adjustbox Scaling**: Ensure `max width=\columnwidth` is correctly applied
   - The adjustbox should scale the larger figure to fit
   - Verify aspect ratio is preserved

5. **Adjust Arrow Label Font**: Change `font=\tiny` to `font=\scriptsize` for pathway labels
   - Improves label readability
   - Maintains visual hierarchy

**File**: `paper/figures/figures_common.tex`

**Function**: Common TikZ style definitions

**Specific Changes**:
1. **No changes required**: The common styles are well-designed and should be preserved
   - The `minimum width=20mm` in block style is appropriate for most figures
   - Individual figures can override with local tikzset if needed

## Testing Strategy

### Validation Approach

The testing strategy follows a two-phase approach: first, compile the UNFIXED figures to observe overfull hbox warnings and measure actual widths, then apply fixes and verify warnings are eliminated while preserving visual appearance.

### Exploratory Bug Condition Checking

**Goal**: Surface counterexamples that demonstrate the bug BEFORE implementing the fix. Confirm or refute the root cause analysis by measuring actual figure widths and identifying specific overflow sources.

**Test Plan**: Compile main.tex with UNFIXED figures and capture LaTeX log output. Measure overfull hbox warnings for each figure. Use pdfinfo or PDF viewer to measure actual figure widths in points. Compare against \columnwidth (~246pt for IEEE single column).

**Test Cases**:
1. **Fig4 Width Measurement**: Compile fig4_preprocessing.tex and observe overfull hbox warning (will show 833.66pt too wide on unfixed code)
2. **Fig1 Arrow Positioning**: Visually inspect PDF to confirm arrows positioned below boxes instead of at edges (will fail on unfixed code)
3. **Fig2 Size Measurement**: Measure rendered figure dimensions and compare to optimal readability threshold (will be too small on unfixed code)
4. **LaTeX Log Analysis**: Count total overfull hbox warnings related to figures (will show multiple warnings on unfixed code)

**Expected Counterexamples**:
- Fig4 produces "Overfull \hbox (833.66pt too wide)" warning
- Fig1 shows arrows visually disconnected from box edges
- Fig2 renders at suboptimal size (estimated <0.6\columnwidth)
- Multiple figures produce overfull hbox warnings in compilation log

### Fix Checking

**Goal**: Verify that for all inputs where the bug condition holds, the fixed figures produce the expected behavior (no overfull hbox warnings, proper fit within \columnwidth, correct arrow alignment, appropriate sizing).

**Pseudocode:**
```
FOR ALL figure WHERE isBugCondition(figure) DO
  result := compileFigure_fixed(figure)
  ASSERT result.overfullHboxWarnings == 0
  ASSERT result.totalWidth <= \columnwidth
  ASSERT result.arrowsAlignedCorrectly == true
  ASSERT result.readabilityScore >= THRESHOLD
END FOR
```

**Test Plan**: Compile main.tex with FIXED figures and verify LaTeX log shows zero overfull hbox warnings for figure content. Measure figure widths to confirm they fit within \columnwidth. Visually inspect arrows and annotations for correct positioning.

**Test Cases**:
1. **Fig4 No Overflow**: Compile fixed fig4_preprocessing.tex and verify no overfull hbox warning
2. **Fig4 Width Compliance**: Measure total width and confirm ≤ \columnwidth
3. **Fig1 Arrow Alignment**: Visually verify arrows connect box edges properly
4. **Fig1 Annotation Positioning**: Verify text annotations don't overlap diagram elements
5. **Fig2 Appropriate Size**: Measure rendered size and confirm readability improvement
6. **Zero Warning Compilation**: Verify LaTeX log shows zero overfull hbox warnings for all figures

### Preservation Checking

**Goal**: Verify that for all inputs where the bug condition does NOT hold, the fixed figures produce the same result as the original figures. Additionally, verify that styling, component visibility, and semantic structure are preserved for all figures.

**Pseudocode:**
```
FOR ALL figureElement WHERE NOT isBugCondition(figureElement) DO
  ASSERT renderFixed(figureElement) = renderOriginal(figureElement)
END FOR

FOR ALL figure IN [fig1, fig2, fig4] DO
  ASSERT figure.usesCommonStyles == true
  ASSERT figure.allComponentsVisible == true
  ASSERT figure.colorScheme == GRAYSCALE
  ASSERT figure.aspectRatioPreserved == true
END FOR
```

**Testing Approach**: Property-based testing is recommended for preservation checking because:
- It generates many test cases automatically across the input domain (different figure elements, styles, components)
- It catches edge cases that manual unit tests might miss (e.g., specific node combinations, unusual text lengths)
- It provides strong guarantees that behavior is unchanged for all non-buggy inputs

**Test Plan**: Observe behavior on UNFIXED code first for styling consistency and component visibility, then write property-based tests capturing that behavior. Compare rendered PDFs side-by-side to verify visual preservation.

**Test Cases**:
1. **Style Consistency Preservation**: Verify all figures continue using figures_common.tex styles (fonts, colors, line widths, rounded corners)
2. **Component Visibility Preservation**: Verify all components in fig1 (15 components), fig2 (11 components), fig4 (9 components) remain visible with identical labels
3. **Grayscale Preservation**: Verify figures use black!6, black!8, black!12 fills without color dependencies
4. **Aspect Ratio Preservation**: Verify adjustbox and resizebox maintain proportional scaling
5. **Document Compilation Preservation**: Verify main.tex compiles successfully producing complete PDF
6. **Other Figures Preservation**: Verify figures not mentioned in bugfix (fig3, fig5, etc.) are completely unaffected

### Unit Tests

- Compile each figure individually and check for overfull hbox warnings
- Measure figure widths using pdfinfo or PDF viewer measurement tools
- Visually inspect arrow positioning and annotation placement
- Verify all component labels are readable and correctly positioned
- Test edge cases: figures with maximum number of nodes, longest text labels, deepest nesting

### Property-Based Tests

- Generate random node configurations (varying node distances, minimum widths) and verify they fit within \columnwidth when using recommended values
- Generate random text content for nodes and verify multi-line wrapping doesn't cause overflow
- Test that all combinations of TikZ positioning (above, below, left, right, coordinate-based) work correctly with explicit anchors
- Verify that adjustbox scaling preserves aspect ratios across wide range of input dimensions

### Integration Tests

- Compile full main.tex document and verify zero overfull hbox warnings
- Generate PDF and visually inspect all figures for correct layout
- Verify figures don't overlap with tables or text content
- Test that figure references (\ref{fig:...}) work correctly
- Verify figure captions display properly
- Test document compilation with different LaTeX engines (pdflatex, xelatex) if applicable
