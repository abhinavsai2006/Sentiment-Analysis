"""PDF and DOCX builder for the research manuscript."""
import os, logging
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from docx import Document
from docx.shared import Inches, Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH

logger = logging.getLogger(__name__)
OUT = r"E:\S A\research_output"

def build_pdf(sections, path=None):
    path = path or os.path.join(OUT, "MASTER_RESEARCH_PAPER.pdf")
    doc = SimpleDocTemplate(path, pagesize=A4, rightMargin=1.25*inch, leftMargin=1.25*inch, topMargin=1.5*inch, bottomMargin=1.5*inch)
    st = getSampleStyleSheet()
    styles = {
        'title': ParagraphStyle('T', parent=st['Heading1'], fontName='Times-Bold', fontSize=20, leading=24, alignment=TA_CENTER, spaceAfter=24),
        'author': ParagraphStyle('A', parent=st['Normal'], fontName='Times-Roman', fontSize=13, alignment=TA_CENTER, spaceAfter=30),
        'h1': ParagraphStyle('H1', parent=st['Heading1'], fontName='Times-Bold', fontSize=15, spaceBefore=22, spaceAfter=10),
        'h2': ParagraphStyle('H2', parent=st['Heading2'], fontName='Times-Bold', fontSize=13, spaceBefore=16, spaceAfter=8),
        'h3': ParagraphStyle('H3', parent=st['Heading3'], fontName='Times-Bold', fontSize=12, spaceBefore=12, spaceAfter=6),
        'p': ParagraphStyle('P', parent=st['Normal'], fontName='Times-Roman', fontSize=11.5, leading=17, alignment=TA_JUSTIFY, spaceAfter=12, firstLineIndent=24),
        'eq': ParagraphStyle('EQ', parent=st['Normal'], fontName='Times-Italic', fontSize=11, alignment=TA_CENTER, spaceBefore=10, spaceAfter=10),
        'cap': ParagraphStyle('C', parent=st['Normal'], fontName='Times-Italic', fontSize=9.5, alignment=TA_CENTER, spaceBefore=6, spaceAfter=16),
    }
    story = []
    for sec in sections:
        t = sec["type"]
        c = sec["content"]
        if t == "title": story.append(Paragraph(c, styles['title']))
        elif t == "authors":
            for line in c.split('\n'): story.append(Paragraph(line, styles['author']))
            story.append(Spacer(1, 20))
        elif t == "h1": story.append(Paragraph(c, styles['h1']))
        elif t == "h2": story.append(Paragraph(c, styles['h2']))
        elif t == "h3": story.append(Paragraph(c, styles['h3']))
        elif t == "p": story.append(Paragraph(c, styles['p']))
        elif t == "eq": story.append(Paragraph(c, styles['eq']))
        elif t == "pagebreak": story.append(PageBreak())
        elif t == "image":
            try:
                im = Image(c, width=5.8*inch, height=3.8*inch)
                story.append(im)
                story.append(Paragraph(sec.get("caption",""), styles['cap']))
            except Exception as e: logger.error(f"Image error: {e}")
        elif t == "table":
            data = sec["content"]
            ts = TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2E4053')),
                ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('FONTNAME', (0,0), (-1,0), 'Times-Bold'),
                ('FONTSIZE', (0,0), (-1,0), 10),
                ('BOTTOMPADDING', (0,0), (-1,0), 10),
                ('BACKGROUND', (0,1), (-1,-1), colors.HexColor('#F8F9F9')),
                ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#F8F9F9'), colors.HexColor('#EBF5FB')]),
                ('GRID', (0,0), (-1,-1), 0.7, colors.HexColor('#BDC3C7')),
                ('FONTNAME', (0,1), (-1,-1), 'Times-Roman'),
                ('FONTSIZE', (0,1), (-1,-1), 9.5),
            ])
            tbl = Table(data, style=ts)
            story.append(Spacer(1, 8))
            story.append(tbl)
            story.append(Paragraph(sec.get("caption",""), styles['cap']))
    doc.build(story)
    logger.info(f"PDF saved: {path}")

def build_docx(sections, path=None):
    path = path or os.path.join(OUT, "MASTER_RESEARCH_PAPER.docx")
    doc = Document()
    for section in doc.sections:
        section.page_width = Cm(21.0); section.page_height = Cm(29.7)
        section.top_margin = Cm(2.5); section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5); section.right_margin = Cm(2.5)
    for sec in sections:
        t = sec["type"]; c = sec["content"]
        if t == "title":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(c); r.bold = True; r.font.size = Pt(20); r.font.name = 'Times New Roman'
        elif t == "authors":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(c); r.font.size = Pt(13); r.font.name = 'Times New Roman'
        elif t in ("h1","h2","h3"):
            lvl = {"h1":1,"h2":2,"h3":3}[t]
            h = doc.add_heading(c, level=lvl)
            for r in h.runs: r.font.name = 'Times New Roman'; r.font.color.rgb = None
        elif t == "p":
            p = doc.add_paragraph(c); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = 1.5; p.paragraph_format.first_line_indent = Pt(24)
            p.paragraph_format.space_after = Pt(10)
            for r in p.runs: r.font.name = 'Times New Roman'; r.font.size = Pt(11.5)
        elif t == "eq":
            p = doc.add_paragraph(c); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs: r.font.name = 'Times New Roman'; r.font.size = Pt(11); r.font.italic = True
        elif t == "image":
            try:
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(c, width=Inches(5.8))
                cp = doc.add_paragraph(sec.get("caption","")); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in cp.runs: r.font.italic = True; r.font.size = Pt(9.5); r.font.name = 'Times New Roman'
            except Exception as e: logger.error(f"Image error: {e}")
        elif t == "table":
            data = sec["content"]
            tbl = doc.add_table(rows=len(data), cols=len(data[0])); tbl.style = 'Table Grid'
            for i, row in enumerate(data):
                for j, cell_text in enumerate(row):
                    cell = tbl.cell(i, j); cell.text = str(cell_text)
                    for p in cell.paragraphs:
                        for r in p.runs: r.font.name='Times New Roman'; r.font.size=Pt(10)
                        if i==0:
                            for r in p.runs: r.bold=True
            cp = doc.add_paragraph(sec.get("caption","")); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in cp.runs: r.font.italic=True; r.font.size=Pt(9.5)
        elif t == "pagebreak":
            doc.add_page_break()
    doc.save(path)
    logger.info(f"DOCX saved: {path}")
