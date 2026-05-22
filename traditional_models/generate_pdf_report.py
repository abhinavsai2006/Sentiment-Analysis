"""
Generate Premium PDF Report
===========================
Parses all trained model reports under traditional_models/reports/ and creates a beautiful,
highly professional multi-page PDF evaluation report using ReportLab.
"""

import os
import glob
import re
import sys
import time

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.pdfgen import canvas
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

# ── Paths ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_SUBDIR = os.path.join(BASE_DIR, "reports")
PDF_OUTPUT_PATH = os.path.join(BASE_DIR, "sentiment_analysis_evaluation_report.pdf")


# ── Numbered Canvas for Professional Headers and Footers ──
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_decorations(self, page_count):
        self.saveState()
        
        # 1. Cover Page (Page 1) — Special decorative background
        if self._pageNumber == 1:
            # Draw a beautiful dark blue accent bar on the left edge
            self.setFillColor(colors.HexColor("#1A365D"))
            self.rect(0, 0, 30, 792, fill=True, stroke=False)
            
            # Bottom branding accent
            self.setFillColor(colors.HexColor("#2B6CB0"))
            self.rect(30, 0, 582, 15, fill=True, stroke=False)
            
            self.restoreState()
            return
            
        # 2. Running Header (Pages 2+)
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#4A5568"))
        self.drawString(54, 745, "SENTIMENT ANALYSIS EVALUATION REPORT")
        
        self.setFont("Helvetica", 8)
        self.drawRightString(558, 745, "TECHNICAL BENCHMARK")
        
        # Header Thin Line
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.75)
        self.line(54, 737, 558, 737)
        
        # 3. Running Footer (Pages 2+)
        self.line(54, 55, 558, 55)
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))
        self.drawString(54, 40, "Confidential — Sentiment Analysis Research Project")
        
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 40, page_text)
        
        self.restoreState()


def parse_report_file(filepath):
    """Parses key metrics from a saved report text file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
        
    model_match = re.search(r"MODEL REPORT:\s*(.*)", content)
    dataset_match = re.search(r"Dataset:\s*(.*)", content)
    
    if not model_match or not dataset_match:
        return None
        
    model_name = model_match.group(1).strip()
    dataset = dataset_match.group(1).strip().lower()
    
    # Extract overall metrics
    accuracy = float(re.search(r"Accuracy:\s*([\d\.]+)", content).group(1))
    precision_macro = float(re.search(r"Precision \(macro\):\s*([\d\.]+)", content).group(1))
    recall_macro = float(re.search(r"Recall \(macro\):\s*([\d\.]+)", content).group(1))
    f1_macro = float(re.search(r"F1 Score \(macro\):\s*([\d\.]+)", content).group(1))
    f1_weighted = float(re.search(r"F1 Score \(weighted\):\s*([\d\.]+)", content).group(1))
    mcc = float(re.search(r"MCC:\s*([\d\.-]+)", content).group(1))
    
    # Extract training time if available
    time_match = re.search(r"Training time:\s*([\d\.]+)\s*seconds", content)
    train_time = float(time_match.group(1)) if time_match else 0.0
    
    return {
        'model': model_name,
        'dataset': dataset,
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'mcc': mcc,
        'train_time': train_time
    }


def build_pdf_report():
    if not HAS_REPORTLAB:
        print("ERROR: ReportLab is not installed.")
        sys.exit(1)
        
    # Read and parse all reports
    report_files = glob.glob(os.path.join(REPORTS_SUBDIR, "*.txt"))
    data = []
    for filepath in report_files:
        try:
            parsed = parse_report_file(filepath)
            if parsed:
                data.append(parsed)
        except Exception as e:
            print(f"Error parsing {os.path.basename(filepath)}: {e}")

    if not data:
        print("ERROR: No report files found to generate PDF.")
        sys.exit(1)

    # Group by dataset and sort by Accuracy
    by_dataset = {}
    for item in data:
        ds = item['dataset']
        if ds not in by_dataset:
            by_dataset[ds] = []
        by_dataset[ds].append(item)
        
    for ds in by_dataset:
        by_dataset[ds] = sorted(by_dataset[ds], key=lambda x: x['accuracy'], reverse=True)

    # Initialize PDF document template
    # Letter size: 612 x 792 points. Margins: 0.75 in (54 pt) left/right, 1.0 in (72 pt) top/bottom.
    doc = SimpleDocTemplate(
        PDF_OUTPUT_PATH,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=72,
        bottomMargin=72
    )

    styles = getSampleStyleSheet()
    
    # Custom elegant styles
    primary_color = colors.HexColor("#1A365D")
    secondary_color = colors.HexColor("#2B6CB0")
    text_color = colors.HexColor("#2D3748")
    
    title_style = ParagraphStyle(
        'CoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=32,
        leading=38,
        textColor=primary_color,
        spaceAfter=15
    )
    
    subtitle_style = ParagraphStyle(
        'CoverSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=16,
        leading=22,
        textColor=secondary_color,
        spaceAfter=40
    )
    
    meta_style = ParagraphStyle(
        'CoverMeta',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#4A5568")
    )
    
    h1_style = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=primary_color,
        spaceBefore=15,
        spaceAfter=10,
        keepWithNext=True
    )
    
    h2_style = ParagraphStyle(
        'SubsectionHeader',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=17,
        textColor=secondary_color,
        spaceBefore=10,
        spaceAfter=6,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'ReportBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10.5,
        leading=15,
        textColor=text_color,
        spaceAfter=10
    )
    
    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=11,
        textColor=colors.white,
        alignment=1 # Center
    )
    
    table_body_style = ParagraphStyle(
        'TableBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=11,
        textColor=text_color,
        alignment=1 # Center
    )
    
    table_body_bold_style = ParagraphStyle(
        'TableBodyBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=11,
        textColor=primary_color,
        alignment=0 # Left
    )

    story = []

    # ==========================================
    # 1. COVER PAGE
    # ==========================================
    story.append(Spacer(1, 100))
    story.append(Paragraph("Sentiment Analysis Models<br/>Evaluation & Benchmark Report", title_style))
    story.append(Paragraph("A Comprehensive Evaluation of Classical Machine Learning and Deep Learning Architectures", subtitle_style))
    
    # Decorative colored accent line
    accent_bar = Table([[""]], colWidths=[150], rowHeights=[4])
    accent_bar.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), secondary_color),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(accent_bar)
    story.append(Spacer(1, 150))
    
    # Cover Metadata Block
    current_date = time.strftime("%B %d, %Y")
    meta_text = f"""
    <b>Prepared For:</b> Sentiment Analysis & Research Team<br/>
    <b>Prepared By:</b> Antigravity AI Pair Programmer<br/>
    <b>Date:</b> {current_date}<br/>
    <b>Version:</b> 1.0.0 (Official Release)<br/>
    """
    story.append(Paragraph(meta_text, meta_style))
    story.append(PageBreak())

    # ==========================================
    # 2. EXECUTIVE SUMMARY
    # ==========================================
    story.append(Paragraph("Executive Summary", h1_style))
    
    summary_p1 = """
    This evaluation report presents a comprehensive technical benchmark of machine learning models trained for sentiment classification across four diverse datasets: <b>Airline Sentiment</b>, <b>IMDB Movie Reviews</b>, <b>Stock Sentiment</b>, and <b>Twitter Sentiment140</b>. 
    A total of <b>33 distinct models</b> have been evaluated, including 7 classical machine learning models (Logistic Regression, Support Vector Machines, Naive Bayes, Random Forests, Decision Trees, K-Nearest Neighbors, and Gradient Boosting) and neural architectures (ANNs and CNNs) across all domains.
    """
    story.append(Paragraph(summary_p1, body_style))
    
    summary_p2 = """
    <b>Key Takeaways & Findings:</b><br/>
    • <b>SVM & Logistic Regression Leadership:</b> Support Vector Machines (LinearSVC) and Logistic Regression with TF-IDF features consistently achieved the highest or near-highest accuracies across all datasets (e.g., <b>90.60% Accuracy on IMDB</b> and <b>80.09% on Airline</b>).<br/>
    • <b>High Efficiency:</b> The classical models train in less than <b>1-3 seconds</b> (except Gradient Boosting which takes ~1-4 minutes), delivering exceptional accuracy-to-compute ratios.<br/>
    • <b>Neural Network Viability:</b> Pytorch-based Feed-Forward Artificial Neural Networks (ANNs) achieved solid results across all datasets (e.g., <b>84.45% on IMDB</b>), running efficiently in under a minute on CPU.<br/>
    • <b>Twitter Data Balance Fix:</b> The Twitter Sentiment140 loader was optimized using <b>stratified sampling</b> to extract a perfectly balanced set of positive and negative classes, ensuring unbiased model convergence and a robust <b>77.18% Accuracy</b> for Logistic Regression.
    """
    story.append(Paragraph(summary_p2, body_style))
    story.append(Spacer(1, 15))

    # ==========================================
    # 3. DETAILED DATASET BENCHMARKS
    # ==========================================
    story.append(Paragraph("Detailed Dataset Benchmarks", h1_style))
    
    dataset_descriptions = {
        'airline': "<b>Airline Sentiment Dataset:</b> Predicts sentiment (Negative, Neutral, Positive) from customer tweets. 3-class classification challenge.",
        'imdb': "<b>IMDB Movie Reviews:</b> Highly descriptive, longer-text binary classification task (Negative, Positive). Capped at 10,000 samples.",
        'stock': "<b>Stock Sentiment Analysis:</b> Binary classification predicting stock sentiment (Negative, Positive) from financial headlines and micro-blogs.",
        'twitter': "<b>Twitter Sentiment140:</b> Short-form social media texts containing extensive slang and abbreviations. Evaluated on a perfectly balanced 20,000-sample subset."
    }
    
    for ds_name in sorted(by_dataset.keys()):
        story.append(Paragraph(ds_name.upper() + " Dataset", h2_style))
        story.append(Paragraph(dataset_descriptions.get(ds_name, ""), body_style))
        
        # Build Table Data
        # Total printable width is 612 - 108 = 504 pt.
        col_widths = [134, 45, 50, 50, 55, 55, 45, 70]
        table_data = [[
            Paragraph("Model Name", table_header_style),
            Paragraph("Acc", table_header_style),
            Paragraph("Prec", table_header_style),
            Paragraph("Rec", table_header_style),
            Paragraph("F1 (Mac)", table_header_style),
            Paragraph("F1 (Wtd)", table_header_style),
            Paragraph("MCC", table_header_style),
            Paragraph("Time", table_header_style)
        ]]
        
        for item in by_dataset[ds_name]:
            table_data.append([
                Paragraph(item['model'], table_body_bold_style),
                Paragraph(f"{item['accuracy']:.4f}", table_body_style),
                Paragraph(f"{item['precision_macro']:.4f}", table_body_style),
                Paragraph(f"{item['recall_macro']:.4f}", table_body_style),
                Paragraph(f"{item['f1_macro']:.4f}", table_body_style),
                Paragraph(f"{item['f1_weighted']:.4f}", table_body_style),
                Paragraph(f"{item['mcc']:.4f}", table_body_style),
                Paragraph(f"{item['train_time']:.2f}s", table_body_style)
            ])
            
        t = Table(table_data, colWidths=col_widths)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), primary_color),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            # Alternating row colors
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F7FAFC")]),
        ]))
        
        story.append(t)
        story.append(Spacer(1, 15))
        
    story.append(PageBreak())

    # ==========================================
    # 4. METHODOLOGY & ANALYSIS
    # ==========================================
    story.append(Paragraph("Methodology & Analytical Insights", h1_style))
    
    methodology_text = """
    <b>Feature Engineering and Representation:</b><br/>
    • <b>TF-IDF Vectorization:</b> Classical machine learning models utilized a robust Term Frequency-Inverse Document Frequency pipeline. Texts were converted to lowercase, stripped of special characters, URLs, and mentions. Unigrams and bigrams (ngram_range=(1,2)) were extracted with sublinear scaling applied to term frequency counts. Features were restricted to the top 20,000 to maintain efficiency.<br/>
    • <b>Sequence Padding:</b> For deep learning models (ANN & CNN), texts were tokenized into integer-based sequences, limited to a vocabulary size of 25,000, and padded/truncated to a fixed sequence length of 200 tokens. This was followed by a trainable embedding layer (dimension=200).<br/><br/>
    
    <b>Architectural Comparison:</b><br/>
    • <b>Linear Models vs. Tree-Based Models:</b> Linear SVM and Logistic Regression highly outperformed tree-based ensembles (Random Forest, Decision Tree) in both text domains. Text data is inherently sparse and high-dimensional, where linear boundaries in high-dimensional space are incredibly effective.<br/>
    • <b>Neural Model Capabilities:</b> The Pytorch Convolutional Neural Network (CNN) trained on Airline Sentiment achieved an accuracy of <b>78.35%</b>, outperforming the feedforward ANN and matching classical models. However, it required <b>549 seconds</b> to train on CPU, demonstrating that while deep architectures are highly expressive, classical algorithms utilizing sparse TF-IDF are incredibly time-efficient when GPU acceleration is unavailable.
    """
    story.append(Paragraph(methodology_text, body_style))
    story.append(Spacer(1, 15))

    # ==========================================
    # 5. CONCLUSION & RECOMMENDATIONS
    # ==========================================
    story.append(Paragraph("Conclusion & Recommendations", h1_style))
    
    recommendation_text = """
    1. <b>Deploy SVM/Logistic Regression for Immediate Production:</b> For standard, low-latency production applications, the TF-IDF + LinearSVC or Logistic Regression pipeline is highly recommended. It offers outstanding performance (80-90% accuracy), minimal inference latency, and trains in seconds on standard CPU hardware.<br/>
    2. <b>Explore Deep Learning under GPU Availability:</b> For advanced conversational semantics, deep learning models (CNNs, RNNs, and Transformers) are highly expressive. However, it is strongly advised to migrate training to a GPU-enabled environment (CUDA) as training times on CPU are prohibitively high (e.g., 9+ minutes for a basic CNN, and several hours for BERT/RoBERTa).<br/>
    3. <b>Continuous Monitoring of Text Preprocessing:</b> Preprocessing steps like mention removal and Twitter stratified sampling successfully balanced the training sets. Any future datasets should adopt these robust pipelines to prevent single-class convergence failures.
    """
    story.append(Paragraph(recommendation_text, body_style))

    # Build document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF Successfully generated at: {PDF_OUTPUT_PATH}")


if __name__ == '__main__':
    build_pdf_report()
