"""
Master Research Paper Generator
Orchestrates figure generation, content assembly, and PDF/DOCX export.
"""
import sys, os, logging
sys.path.insert(0, os.path.dirname(__file__))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("=== Master Research Manuscript Generation Pipeline ===")

    # 1. Generate all figures
    logger.info("Phase 1: Generating publication figures...")
    from paper_figures import generate_all_figures
    figs = generate_all_figures()
    logger.info(f"Generated {len(figs)} figure sets.")

    # 2. Build content sections
    logger.info("Phase 2: Assembling manuscript content...")
    import paper_content_a as ca
    import paper_content_b as cb
    ca.set_figures(figs)
    cb.set_figures(figs)
    sections = ca.sections_1_to_12() + cb.sections_13_to_25()
    logger.info(f"Assembled {len(sections)} content elements.")

    # 3. Build PDF and DOCX
    logger.info("Phase 3: Building PDF...")
    from paper_builder import build_pdf, build_docx
    OUT = r"E:\S A\research_output"
    build_pdf(sections, os.path.join(OUT, "MASTER_RESEARCH_PAPER.pdf"))
    logger.info("Phase 4: Building DOCX...")
    build_docx(sections, os.path.join(OUT, "MASTER_RESEARCH_PAPER.docx"))

    logger.info("=== Pipeline Complete ===")
    logger.info(f"PDF: {os.path.join(OUT, 'MASTER_RESEARCH_PAPER.pdf')}")
    logger.info(f"DOCX: {os.path.join(OUT, 'MASTER_RESEARCH_PAPER.docx')}")

if __name__ == "__main__":
    main()
