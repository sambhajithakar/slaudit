import unicodedata
"""Builds Manuscript.docx, Title_Page.docx and Online_Resource_1.docx for Computational Statistics.
Usage: python build_docx.py BUILD_DIR DATA_DIR FIG_DIR OUT_DIR"""
import sys, re, os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

B, D, F, O = sys.argv[1:5]
sys.path.insert(0, B)
from refs_sn import R
import tables_cs as T

SRC = open(f'{B}/ms_src.md', encoding='utf8').read()
TITLE = SRC.split('@TITLE ', 1)[1].split('\n', 1)[0].strip()
ABSTRACT = SRC.split('@ABSTRACT', 1)[1].split('@KEYWORDS', 1)[0].strip()
KEYWORDS = SRC.split('@KEYWORDS ', 1)[1].split('\n', 1)[0].strip()
BODY = SRC.split('@KEYWORDS ', 1)[1].split('\n', 1)[1]
BLACK = RGBColor(0, 0, 0)
CITED = []

AUTHORS = [('Sambhaji Balaso Thakar', '1*'), ('Pradnya Namdev Ghorpade', '1')]
AFF = 'Aditya BioNova Analytics, Thakar Mala Road, At/Post Haroli, Taluka Shirol, Kolhapur 416102, Maharashtra, India'
CORR = 'Corresponding author: Sambhaji Balaso Thakar, E-mail: drsambhajithakar@adityabionova.com'
ORCID = 'ORCID: Sambhaji Balaso Thakar 0000-0002-0423-2015; Pradnya Namdev Ghorpade 0000-0001-6593-825X'


def cite(m):
    textual = m.group(1) == '-'
    keys = [k.strip().lstrip('-@') for k in m.group(2).split(';')]
    for k in keys:
        if k not in CITED: CITED.append(k)
    if textual:
        return '(' + ', '.join(R[k][0].rsplit(' ', 1)[1] for k in keys) + ')'
    return '(' + '; '.join(R[k][0] for k in keys) + ')'


def resolve(text):
    return re.sub(r'\[(-?)(@[^\]]+)\]', cite, text)


TOK = re.compile(r'(\*\*[^*]+\*\*|\*[^*]+\*|~[^~]+~|\^[^^]+\^)')


def runs(p, text, size=None, bold=False, italic=False):
    text = resolve(text)
    for part in TOK.split(text):
        if not part: continue
        b, i, sub, sup = bold, italic, False, False
        if part.startswith('**'): part, b = part[2:-2], True
        elif part.startswith('*'): part, i = part[1:-1], True
        elif part.startswith('~'): part, sub = part[1:-1], True
        elif part.startswith('^'): part, sup = part[1:-1], True
        # nested italics inside sub/sup
        for q in re.split(r'(\*[^*]+\*)', part):
            if not q: continue
            it = i
            if q.startswith('*') and q.endswith('*') and len(q) > 2: q, it = q[1:-1], True
            r = p.add_run(q); r.bold = b; r.italic = it; r.font.subscript = sub; r.font.superscript = sup
            r.font.color.rgb = BLACK
            if size: r.font.size = Pt(size)
    return p


def base(line_numbers=True):
    d = Document()
    st = d.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    pf = st.paragraph_format; pf.line_spacing = 1.5; pf.space_after = Pt(6)
    for s in d.sections:
        s.page_height, s.page_width = Cm(29.7), Cm(21.0)
        s.left_margin = s.right_margin = Cm(2.5); s.top_margin = s.bottom_margin = Cm(2.5)
        if line_numbers:
            ln = OxmlElement('w:lnNumType'); ln.set(qn('w:countBy'), '1'); ln.set(qn('w:restart'), 'continuous'); ln.set(qn('w:distance'), '284')
            s._sectPr.append(ln)
        # page number in footer
        fp = s.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run(); f1 = OxmlElement('w:fldChar'); f1.set(qn('w:fldCharType'), 'begin')
        it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = 'PAGE'
        f2 = OxmlElement('w:fldChar'); f2.set(qn('w:fldCharType'), 'end')
        r._r.append(f1); r._r.append(it); r._r.append(f2)
    return d


def para(d, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, bold=False, italic=False, after=6, indent=None):
    p = d.add_paragraph(); p.alignment = align; p.paragraph_format.space_after = Pt(after)
    if indent is not None: p.paragraph_format.left_indent = Cm(indent)
    return runs(p, text, size, bold, italic)


def heading(d, text, level):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8); p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text); r.bold = True; r.font.size = Pt(13 if level == 1 else 12); r.font.color.rgb = BLACK
    if level == 2: r.italic = False


def set_cell_borders(table):
    tbl = table._tbl; tblPr = tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for edge, val in (('top', 'single'), ('bottom', 'single'), ('insideH', 'nil'), ('insideV', 'nil'), ('left', 'nil'), ('right', 'nil')):
        e = OxmlElement(f'w:{edge}'); e.set(qn('w:val'), val); e.set(qn('w:sz'), '6'); e.set(qn('w:color'), '000000'); b.append(e)
    tblPr.append(b)


def table(d, caption, head, rows, note=None, size=8, widths=None):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.15
    num, rest = caption.split(' ', 2)[0:2], caption.split(' ', 2)[2]
    r = p.add_run(' '.join(num) + ' '); r.bold = True; r.font.size = Pt(10)
    runs(p, rest, size=10)
    t = d.add_table(rows=1 + len(rows), cols=len(head)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_cell_borders(t)
    for j, h in enumerate(head):
        c = t.rows[0].cells[j]; c.text = ''; q = c.paragraphs[0]; q.paragraph_format.line_spacing = 1.0; q.paragraph_format.space_after = Pt(1)
        runs(q, h, size=size, bold=True)
        tcPr = c._tc.get_or_add_tcPr(); bb = OxmlElement('w:tcBorders'); e = OxmlElement('w:bottom'); e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), '4'); bb.append(e); tcPr.append(bb)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.rows[i + 1].cells[j]; c.text = ''; q = c.paragraphs[0]; q.paragraph_format.line_spacing = 1.0; q.paragraph_format.space_after = Pt(1)
            runs(q, v, size=size)
            if j > 0: q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for row in t.rows:
            for j, w in enumerate(widths): row.cells[j].width = Cm(w)
    if note:
        q = d.add_paragraph(); q.paragraph_format.line_spacing = 1.0; q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        runs(q, note, size=8)
    d.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(d, n, caption):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(f'{F}/Fig{n}.png', width=Cm(16))
    q = d.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; q.paragraph_format.line_spacing = 1.15
    r = q.add_run(f'Fig. {n} '); r.bold = True; r.font.size = Pt(10)
    runs(q, caption, size=10)


def equation(d, n, tex):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['mathtext.fontset'] = 'stix'
    fn = f'{O}/eq{n}.png'
    fig = plt.figure(figsize=(0.01, 0.01)); fig.text(0, 0, f'${tex}$', fontsize=13)
    fig.savefig(fn, dpi=600, bbox_inches='tight', pad_inches=0.02, transparent=False, facecolor='white'); plt.close(fig)
    from PIL import Image
    w, h = Image.open(fn).size
    from docx.enum.text import WD_TAB_ALIGNMENT
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run('\t'); p.add_run().add_picture(fn, height=Cm(h / 600 * 2.54))
    r = p.add_run(f'\t({n})'); r.font.color.rgb = BLACK


FIGCAP = {
 1: 'Computation of SASE. The input is the configuration-by-experiment gain matrix. Centring each row removes every true effect but keeps the dispersion of the experiments and the dependence between configurations; resampling whole experiments then gives the null distribution of the selected maximum (the selection level), from which SASE-T and SASE-P are obtained without refitting any model',
 2: 'Simulation under the null (no configuration better than the reference), against the number of experiments *G*, for *K* = 377 (solid lines) and *K* = 32 (dashed lines); 300 replicates per setting. (**a**) Root-mean-square error of six of the nine estimators (all nine are in Table 2). (**b**) Proportion of replicates in which a non-existent gain was certified by a one-sided 95% lower bound; the dotted line marks the nominal 5%. SASE-P is close to SASE-T because its shrinkage factor is close to zero under the null. Indep. bootstrap (centred), variances computed after removing the experiment effect (Section 3.3)',
 3: 'Size-adjusted power: proportion of replicates in which a configuration carrying a true gain of Δ = 0.08 AUROC was selected and certified, after shifting each lower bound so that its false-certification rate in the matching null setting is 5%; (**a**) *K* = 32 (one gain-carrying configuration) and (**b**) *K* = 377 (18 gain-carrying configurations). 300 replicates per point',
 4: 'Real benchmark on LCDB 1.0 (OpenML data sets as experiments). Root-mean-square error of each estimator divided by that of the naive report, against the number of data sets used for selection; values below the dotted line improve on the naive report. (**a**) Accuracy, all 16 learners; (**b**) accuracy, 8 learners drawn at random; (**c**) AUROC, 8 learners. Accuracy panels pool the two random halvings (600 replicates per point; AUROC 300).',
 5: 'Ten multi-site tasks. (**a**) Naive selected gain and, for BBC-CV, the independence-based bootstrap and SASE-T, the point estimate with a line to the one-sided 95% lower bound; a bound above zero certifies the gain. The number of experiments is given in parentheses. (**b**) Split-institution test on the pan-cancer task: root-mean-square error against the mean gain on the held-out institutions when *G* institutions are used for selection (300 replicates per point)',
}
TABCAP = {
 1: ('Table 1 Approaches to a selected performance estimate and how they treat the unit of variation', None),
 2: ('Table 2 Root-mean-square error of nine estimators under the null in the simulation study, *K* = 377 configurations', 'The lowest value in each row is in bold. TT2009, Tibshirani and Tibshirani (2009); Indep., the ranked-winner bootstrap with independent normal errors and marginal variances (Section 3.3). 300 replicates per row; the corresponding results for *K* = 32 are in Online Resource 1, Table S1'),
 3: ('Table 3 Percentage of replicates in which a gain was certified (one-sided 95% lower bound above zero), *K* = 377', 'Columns 2–6: no true gain (false certification; nominal 5%, Monte Carlo standard error about 1.3 points). Columns 7–11: 18 of the 377 configurations carry a true gain Δ = 0.08; size-adjusted power, counting only certifications of a gain-carrying configuration after each lower bound is shifted to a 5% false-certification rate in the matching null setting. Indep., independence-based bootstrap with marginal variances; Indep. (c), with variances computed after removing the experiment effect. SASE-P gives almost the same decisions as SASE-T (Online Resource 1)'),
 4: ('Table 4 Root-mean-square error against held-out data sets on the LCDB 1.0 benchmark', 'Gains are relative to logistic regression; the selected learner is scored on the data sets of the same half that were not used for selection, and the sampling variance of that proxy is subtracted. 150 replicates from each half per row. The lowest value in each row is in bold. Acc. 1 and Acc. 2, accuracy on two independent random halvings; *K*, learners. The last column is the RMSE of SASE-T divided by that of the naive report. Replicates within a half share data sets, so differences are descriptive'),
 5: ('Table 5 Six of the nine estimators on ten real multi-site tasks (estimate, with the approximate one-sided 95% lower bound in parentheses)', 'An asterisk marks a certified gain (lower bound above zero). *K*, configurations; *G*, experiments (institutions or screen studies); Improved, experiments on which the selected configuration beat the reference. SL, synthetic lethality; GNN, graph neural network. Bounds within 0.01 of zero are given to four decimals. Resamples: 20,000 for SASE, 5,000 for BBC-CV'),
}


def make_tables():
    h1, r1 = T.table1()
    (h2, r2), (h3, r3) = T.sim_tables(D, 377)
    h4, r4 = T.lcdb_table(D)
    h5, r5 = T.real_table(D)
    return {1: (h1, r1, 7.5), 2: (h2, r2, 8), 3: (h3, r3, 8), 4: (h4, r4, 7), 5: (h5, r5, 7)}


def body(d, src, TB):
    for blk in [b.strip() for b in src.split('\n\n') if b.strip()]:
        if blk.startswith('@EQ '):
            _, n, tex = blk.split(' ', 2); equation(d, int(n), tex); continue
        if blk.startswith('@FIG'):
            n = int(blk[4:]); figure(d, n, FIGCAP[n].rstrip('.') + '.'); continue
        if blk.startswith('@TABLE'):
            n = int(blk[6:]); h, rws, sz = TB[n]; cap, note = TABCAP[n]
            table(d, cap, h, rws, note.rstrip('.') + '.' if note else None, size=sz); continue
        if blk.startswith('## '): heading(d, blk[3:], 2); continue
        if blk.startswith('# '): heading(d, blk[2:], 1); continue
        if re.match(r'^\d+\. ', blk):
            for line in blk.split('\n'): para(d, line, indent=0.6)
            continue
        if blk.startswith('**Proposition') or blk.startswith('*Proof'):
            para(d, blk); continue
        para(d, blk)


DECL = [
 ('Supplementary Information', 'The online version contains supplementary material: Online Resource 1 (supplementary tables S1–S6, the reconstruction of the clinical gain matrices and institution sizes) and Online Resource 2 (code and data).'),
 ('Funding', 'The authors did not receive support from any organization for the submitted work.'),
 ('Competing interests', 'The authors have no competing interests to declare that are relevant to the content of this article.'),
 ('Ethics approval and consent to participate', 'Not applicable. The study is a secondary analysis of public, de-identified data (LCDB 1.0, open-access TCGA clinical records, the UCI heart-disease cohorts and published CRISPR screen deposits); no participants were recruited and no identifying information was accessed.'),
 ('Data availability', 'All primary data are public: LCDB 1.0 [@mohr2023] (lcdb package 0.1.0 on PyPI), the SLKB screen deposit [@gokbag2024], SynLethDB [@wang2022], the UCI heart-disease cohorts [@detrano1989] and TCGA clinical records from the NCI Genomic Data Commons [@wilson2017]. The derived gain matrices and the source data of every table and figure are provided in Online Resource 2 and in the slaudit repository (https://github.com/sambhajithakar/slaudit; Zenodo concept DOI https://doi.org/10.5281/zenodo.24684064).'),
 ('Code availability', 'The stand-alone implementation sase_cli.py, the scripts that rebuild the LCDB gain matrices, run the simulation and benchmark comparisons and draw every figure are provided in Online Resource 2 and in the slaudit repository under the folder paper_sase_compstat.'),
 ('Author contributions', 'Conceptualization, methodology, software, formal analysis, investigation, data curation, visualization and writing – original draft: Sambhaji Balaso Thakar. Writing – review and editing: Pradnya Namdev Ghorpade. Both authors read and approved the final manuscript.'),
]


def author_block(d):
    para(d, TITLE, align=WD_ALIGN_PARAGRAPH.CENTER, size=15, bold=True, after=10)
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, (n, s) in enumerate(AUTHORS):
        r = p.add_run(n + (', ' if False else '')); r.font.color.rgb = BLACK
        q = p.add_run(s); q.font.superscript = True
        if i < len(AUTHORS) - 1: p.add_run(' · ')
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q = p.add_run('1'); q.font.superscript = True; r = p.add_run(' ' + AFF); r.italic = True; r.font.size = Pt(11)
    para(d, '\u2217' + CORR, align=WD_ALIGN_PARAGRAPH.LEFT, size=11, after=2)
    para(d, ORCID, align=WD_ALIGN_PARAGRAPH.LEFT, size=11, after=12)


def references(d):
    heading(d, 'References', 1)
    ents = sorted([R[k][1] for k in CITED], key=lambda s: unicodedata.normalize('NFKD', s).encode('ascii','ignore').decode().lower())
    for e in ents:
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(0.6); p.paragraph_format.first_line_indent = Cm(-0.6); p.paragraph_format.line_spacing = 1.15
        r = p.add_run(e); r.font.size = Pt(11); r.font.color.rgb = BLACK


def manuscript():
    d = base(); TB = make_tables()
    author_block(d)
    heading(d, 'Abstract', 1); para(d, ABSTRACT)
    p = d.add_paragraph(); r = p.add_run('Keywords '); r.bold = True; p.add_run(KEYWORDS.replace(';', ' ·'))
    body(d, BODY, TB)
    heading(d, 'Statements and Declarations', 1)
    for h, t in DECL:
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; r = p.add_run(h + '. '); r.bold = True; runs(p, t)
    references(d)
    d.save(f'{O}/Manuscript.docx')


def title_page():
    d = base(line_numbers=False); author_block(d)
    for h, t in [('Acknowledgements', 'Not applicable.')] + [x for x in DECL if x[0] in ('Funding', 'Competing interests', 'Author contributions')]:
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; r = p.add_run(h + '. '); r.bold = True; runs(p, t)
    d.save(f'{O}/Title_Page.docx')


if __name__ == '__main__':
    os.makedirs(O, exist_ok=True)
    manuscript(); title_page()
    print('cited', len(CITED), 'missing', [k for k in R if k not in CITED])
