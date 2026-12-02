from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import pptx.oxml.ns as nsmap
from lxml import etree

# ── Colour Palette ──────────────────────────────────────────────
BG_DARK      = RGBColor(0x0A, 0x0D, 0x14)   # #0A0D14  deep navy
ACCENT_PURP  = RGBColor(0x6C, 0x63, 0xFF)   # #6C63FF  violet
ACCENT_CYAN  = RGBColor(0x06, 0xB6, 0xD4)   # #06B6D4  cyan
ACCENT_GREEN = RGBColor(0x10, 0xB9, 0x81)   # #10B981  emerald
ACCENT_PINK  = RGBColor(0xF4, 0x72, 0xB6)   # #F472B6  pink
WHITE        = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GREY   = RGBColor(0x94, 0xA3, 0xB8)   # slate-400
CARD_BG      = RGBColor(0x14, 0x18, 0x27)   # card surface


def hex_to_rgb(h):
    h = h.lstrip('#')
    return RGBColor(int(h[0:2],16), int(h[2:4],16), int(h[4:6],16))


# ── Helpers ─────────────────────────────────────────────────────
def set_slide_bg(slide, color: RGBColor):
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, l, t, w, h, fill_color=None, line_color=None, line_width=Pt(0)):
    shape = slide.shapes.add_shape(
        pptx.enum.shapes.MSO_SHAPE_TYPE.AUTO_SHAPE if False else 1,  # MSO_SHAPE_TYPE.RECTANGLE = 1
        Inches(l), Inches(t), Inches(w), Inches(h)
    )
    if fill_color:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    else:
        shape.fill.background()
    if line_color:
        shape.line.color.rgb = line_color
        shape.line.width = line_width
    else:
        shape.line.fill.background()
    return shape


def add_text_box(slide, text, l, t, w, h,
                 font_size=Pt(14), bold=False, color=WHITE,
                 align=PP_ALIGN.LEFT, italic=False, font_name="Calibri"):
    txBox = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = font_size
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.italic = italic
    run.font.name = font_name
    return txBox


def add_multiline_textbox(slide, lines, l, t, w, h,
                          font_size=Pt(13), color=WHITE, font_name="Calibri",
                          line_spacing=None):
    txBox = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, (text, bold, fsize, fcolor) in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        run = p.add_run()
        run.text = text
        run.font.size = fsize if fsize else font_size
        run.font.bold = bold
        run.font.color.rgb = fcolor if fcolor else color
        run.font.name = font_name
    return txBox


def add_pill_badge(slide, text, l, t, w, h, bg_color, text_color=WHITE):
    """Rounded badge (simulated with rounded rect)."""
    from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        Inches(l), Inches(t), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = bg_color
    shape.line.fill.background()
    shape.adjustments[0] = 0.5
    tf = shape.text_frame
    tf.text = text
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    run = tf.paragraphs[0].runs[0]
    run.font.size = Pt(11)
    run.font.bold = True
    run.font.color.rgb = text_color
    run.font.name = "Calibri"
    return shape


# ════════════════════════════════════════════════════════════════
# BUILD PRESENTATION
# ════════════════════════════════════════════════════════════════
prs = Presentation()
prs.slide_width  = Inches(13.33)
prs.slide_height = Inches(7.5)

blank_layout = prs.slide_layouts[6]   # completely blank


# ── SLIDE 1 : TITLE ─────────────────────────────────────────────
s = prs.slides.add_slide(blank_layout)
set_slide_bg(s, BG_DARK)

# Gradient accent strip (top)
r = add_rect(s, 0, 0, 13.33, 0.07, fill_color=ACCENT_PURP)

# Glow circle decoration (right side)
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
circ = s.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL,
    Inches(9.8), Inches(1.5), Inches(4.5), Inches(4.5))
circ.fill.solid()
circ.fill.fore_color.rgb = RGBColor(0x1A, 0x1F, 0x38)
circ.line.fill.background()

circ2 = s.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL,
    Inches(10.3), Inches(2.0), Inches(3.5), Inches(3.5))
circ2.fill.solid()
circ2.fill.fore_color.rgb = RGBColor(0x0F, 0x17, 0x2A)
circ2.line.fill.background()

# Brain emoji / icon placeholder
add_text_box(s, "🧠", 1.0, 1.4, 1.2, 1.2, font_size=Pt(54))

# Main title
add_text_box(s, "AI Image Hallucination\nEvaluation Platform",
    1.0, 2.3, 8.5, 1.8, font_size=Pt(38), bold=True, color=WHITE,
    align=PP_ALIGN.LEFT)

# Subtitle
add_text_box(s,
    "Automated Quality Assessment of AI-Generated Images\nfor Prompt Adherence · Visual Realism · Hallucination Detection",
    1.0, 4.1, 8.5, 1.0, font_size=Pt(16), color=LIGHT_GREY, align=PP_ALIGN.LEFT)

# Version badge
add_pill_badge(s, "v3.0.0 Pro", 1.0, 5.3, 1.3, 0.38,
               bg_color=ACCENT_GREEN, text_color=WHITE)

# Tech stack badges
for i, (label, color) in enumerate([
    ("Streamlit", ACCENT_PURP), ("OpenCLIP", ACCENT_CYAN),
    ("BLIP", ACCENT_PINK), ("spaCy", hex_to_rgb("F59E0B")),
    ("MediaPipe", ACCENT_GREEN)
]):
    add_pill_badge(s, label, 1.0 + i*1.65, 5.85, 1.45, 0.35,
                   bg_color=color, text_color=WHITE)

# Bottom strip
add_rect(s, 0, 7.3, 13.33, 0.2, fill_color=RGBColor(0x14, 0x18, 0x27))
add_text_box(s, "Team Presentation  |  Hall v3", 0, 7.3, 13.33, 0.2,
             font_size=Pt(10), color=LIGHT_GREY, align=PP_ALIGN.CENTER)


# ── SLIDE 2 : PROBLEM STATEMENT ─────────────────────────────────
s = prs.slides.add_slide(blank_layout)
set_slide_bg(s, BG_DARK)
add_rect(s, 0, 0, 13.33, 0.07, fill_color=ACCENT_CYAN)

add_text_box(s, "THE PROBLEM", 0.6, 0.25, 4, 0.4,
             font_size=Pt(11), bold=True, color=ACCENT_CYAN)
add_text_box(s, "AI Images Look Great — But Are They Accurate?",
    0.6, 0.55, 10, 0.75, font_size=Pt(28), bold=True, color=WHITE)

# Problem cards
problems = [
    ("❌  Missing Objects",    "You ask for 'a red apple'\nbut no apple appears in the image",         ACCENT_PINK),
    ("🎨  Wrong Colors",       "You ask for 'blue sky'\nbut the AI generates an orange sky",           ACCENT_PURP),
    ("👋  Anatomy Errors",     "Human hands with 6 fingers,\nextra limbs, or deformed joints",         ACCENT_CYAN),
    ("👻  Extra Hallucinations","Objects appear in the image\nthat were never mentioned in the prompt", ACCENT_GREEN),
]

for i, (title, desc, color) in enumerate(problems):
    col = i % 2
    row = i // 2
    lx = 0.6 + col * 6.3
    ty = 1.6 + row * 2.4
    card = add_rect(s, lx, ty, 5.9, 2.1,
                    fill_color=CARD_BG,
                    line_color=color, line_width=Pt(1.5))
    # accent bar
    add_rect(s, lx, ty, 0.07, 2.1, fill_color=color)
    add_text_box(s, title, lx+0.2, ty+0.15, 5.4, 0.45,
                 font_size=Pt(15), bold=True, color=WHITE)
    add_text_box(s, desc, lx+0.2, ty+0.65, 5.4, 1.1,
                 font_size=Pt(13), color=LIGHT_GREY)

add_text_box(s, "🎯  Manual review is impossible at scale — we need AUTOMATION",
    0.6, 6.85, 12, 0.45, font_size=Pt(14), bold=True,
    color=ACCENT_GREEN, align=PP_ALIGN.CENTER)


# ── SLIDE 3 : WHAT THE PROJECT DOES ─────────────────────────────
s = prs.slides.add_slide(blank_layout)
set_slide_bg(s, BG_DARK)
add_rect(s, 0, 0, 13.33, 0.07, fill_color=ACCENT_PURP)

add_text_box(s, "OUR SOLUTION", 0.6, 0.25, 4, 0.4,
             font_size=Pt(11), bold=True, color=ACCENT_PURP)
add_text_box(s, "Automated Multi-Signal Evaluation Engine",
    0.6, 0.55, 12, 0.75, font_size=Pt(28), bold=True, color=WHITE)

# Input box
add_rect(s, 0.5, 1.6, 3.3, 2.4, fill_color=CARD_BG,
         line_color=ACCENT_CYAN, line_width=Pt(1.5))
add_text_box(s, "INPUT", 0.5, 1.6, 3.3, 0.4,
             font_size=Pt(11), bold=True, color=ACCENT_CYAN, align=PP_ALIGN.CENTER)
add_text_box(s, "📝  Text Prompt\n\n🖼️  AI-Generated Image",
    0.6, 2.1, 3.0, 1.6, font_size=Pt(14), color=WHITE)

# Arrow
add_text_box(s, "➜", 3.9, 2.4, 0.8, 0.6, font_size=Pt(28), color=ACCENT_PURP, align=PP_ALIGN.CENTER)

# Engine box
add_rect(s, 4.7, 1.6, 4.0, 2.4, fill_color=RGBColor(0x1A, 0x1F, 0x3A),
         line_color=ACCENT_PURP, line_width=Pt(2))
add_text_box(s, "🧠  EVALUATION ENGINE", 4.7, 1.6, 4.0, 0.4,
             font_size=Pt(10), bold=True, color=ACCENT_PURP, align=PP_ALIGN.CENTER)
add_text_box(s,
    "• NLP Prompt Parsing (spaCy)\n• Vision Captioning (BLIP)\n• Semantic Similarity (CLIP)\n• Anatomy Check (MediaPipe)",
    4.85, 2.1, 3.7, 1.7, font_size=Pt(12), color=WHITE)

# Arrow
add_text_box(s, "➜", 8.75, 2.4, 0.7, 0.6, font_size=Pt(28), color=ACCENT_PURP, align=PP_ALIGN.CENTER)

# Output box
add_rect(s, 9.4, 1.6, 3.4, 2.4, fill_color=CARD_BG,
         line_color=ACCENT_GREEN, line_width=Pt(1.5))
add_text_box(s, "OUTPUT", 9.4, 1.6, 3.4, 0.4,
             font_size=Pt(11), bold=True, color=ACCENT_GREEN, align=PP_ALIGN.CENTER)
add_text_box(s,
    "📊  Score 0–100\n✅  Clean / ⚠️ Hallucinated\n📋  Detailed Report\n📁  Auto-sorted Images",
    9.5, 2.1, 3.1, 1.7, font_size=Pt(13), color=WHITE)

# Score cards
scores = [
    ("🎯 Prompt Adherence",  "Did it draw what was asked?",    ACCENT_CYAN),
    ("🛡️ Hallucination",    "What's missing or extra?",        ACCENT_GREEN),
    ("🎨 Visual Realism",    "Does it look like a real photo?", ACCENT_PINK),
    ("🌟 Composite Score",   "Final quality index (0-100)",     ACCENT_PURP),
]
for i, (title, sub, color) in enumerate(scores):
    lx = 0.5 + i * 3.2
    add_rect(s, lx, 4.35, 3.0, 1.6, fill_color=CARD_BG,
             line_color=color, line_width=Pt(1.5))
    add_rect(s, lx, 4.35, 3.0, 0.07, fill_color=color)
    add_text_box(s, title, lx+0.1, 4.5, 2.8, 0.45,
                 font_size=Pt(13), bold=True, color=WHITE)
    add_text_box(s, sub, lx+0.1, 4.95, 2.8, 0.7,
                 font_size=Pt(11), color=LIGHT_GREY)

add_text_box(s, "Score ≥ 70  →  ✨ Clean Image           Score < 70  →  ⚠️ Hallucinated",
    1.5, 6.15, 10, 0.5, font_size=Pt(14), bold=True, color=ACCENT_GREEN, align=PP_ALIGN.CENTER)


# ── SLIDE 4 : SYSTEM ARCHITECTURE ───────────────────────────────
s = prs.slides.add_slide(blank_layout)
set_slide_bg(s, BG_DARK)
add_rect(s, 0, 0, 13.33, 0.07, fill_color=ACCENT_PINK)

add_text_box(s, "SYSTEM ARCHITECTURE", 0.6, 0.25, 6, 0.4,
             font_size=Pt(11), bold=True, color=ACCENT_PINK)
add_text_box(s, "How the Pipeline Works",
    0.6, 0.55, 12, 0.6, font_size=Pt(28), bold=True, color=WHITE)

# Dashboard box
add_rect(s, 4.3, 1.4, 4.7, 0.8, fill_color=RGBColor(0x1A,0x1F,0x38),
         line_color=ACCENT_PURP, line_width=Pt(1.5))
add_text_box(s, "🖥️  Streamlit Dashboard  (app.py)",
    4.3, 1.4, 4.7, 0.8, font_size=Pt(13), bold=True, color=WHITE, align=PP_ALIGN.CENTER)

# Evaluator
add_rect(s, 4.3, 2.55, 4.7, 0.75, fill_color=RGBColor(0x1A,0x1F,0x38),
         line_color=ACCENT_CYAN, line_width=Pt(1.5))
add_text_box(s, "⚙️  Evaluation Engine  (evaluator.py)",
    4.3, 2.55, 4.7, 0.75, font_size=Pt(13), bold=True, color=WHITE, align=PP_ALIGN.CENTER)

# Down arrow
add_text_box(s, "▼", 6.5, 2.2, 0.6, 0.4, font_size=Pt(16), color=ACCENT_PURP, align=PP_ALIGN.CENTER)

# 3 pillar boxes
pillars = [
    (0.3, "📝 NLP Parsing\n(spaCy)",        ACCENT_CYAN),
    (4.5, "👁️ Vision + Caption\n(BLIP)",   ACCENT_PINK),
    (8.7, "🦴 Anatomy Check\n(MediaPipe)", ACCENT_GREEN),
]
for lx, title, color in pillars:
    add_rect(s, lx, 3.6, 3.7, 1.0, fill_color=CARD_BG,
             line_color=color, line_width=Pt(1.5))
    add_text_box(s, title, lx+0.1, 3.65, 3.5, 0.9,
                 font_size=Pt(13), bold=True, color=WHITE, align=PP_ALIGN.CENTER)

# Connecting arrows (down from evaluator)
for lx_arrow in [2.0, 6.5, 10.5]:
    add_text_box(s, "▼", lx_arrow, 3.3, 0.6, 0.4,
                 font_size=Pt(16), color=LIGHT_GREY, align=PP_ALIGN.CENTER)

# Scoring engine
add_rect(s, 3.0, 4.9, 7.3, 0.85, fill_color=RGBColor(0x1A,0x1F,0x38),
         line_color=ACCENT_PURP, line_width=Pt(2))
add_text_box(s, "📊  Multi-Metric Scoring Engine  →  Final Score (0–100)",
    3.0, 4.9, 7.3, 0.85, font_size=Pt(13), bold=True, color=WHITE, align=PP_ALIGN.CENTER)

# Down arrow
add_text_box(s, "▼", 6.5, 5.85, 0.6, 0.4, font_size=Pt(16), color=ACCENT_PURP, align=PP_ALIGN.CENTER)

# Output
add_rect(s, 3.0, 6.3, 7.3, 0.75, fill_color=CARD_BG,
         line_color=ACCENT_GREEN, line_width=Pt(2))
add_text_box(s, "✅  Scores  |  Detailed Report  |  CSV Export  |  Auto-sorted Folders",
    3.0, 6.3, 7.3, 0.75, font_size=Pt(12), bold=True, color=ACCENT_GREEN, align=PP_ALIGN.CENTER)


# ── SLIDE 5 : 3 PILLARS ─────────────────────────────────────────
s = prs.slides.add_slide(blank_layout)
set_slide_bg(s, BG_DARK)
add_rect(s, 0, 0, 13.33, 0.07, fill_color=ACCENT_GREEN)

add_text_box(s, "SCORING METHODOLOGY", 0.6, 0.25, 5, 0.4,
             font_size=Pt(11), bold=True, color=ACCENT_GREEN)
add_text_box(s, "3 Pillars of Evaluation",
    0.6, 0.55, 12, 0.6, font_size=Pt(28), bold=True, color=WHITE)

cols_data = [
    {
        "icon": "🎯",
        "title": "Prompt Adherence",
        "subtitle": "0–100 Score",
        "color": ACCENT_CYAN,
        "points": [
            "spaCy extracts objects from the text prompt",
            "BLIP generates a caption from the image",
            "Compare what was ASKED vs what APPEARS",
            "CLIP measures semantic similarity",
            "",
            "Formula:",
            "40% × Recall  +  30% × Precision\n+  30% × CLIP Score",
        ]
    },
    {
        "icon": "🛡️",
        "title": "Hallucination Score",
        "subtitle": "Higher = Cleaner",
        "color": ACCENT_GREEN,
        "points": [
            "Missing object  → −20 pts each",
            "Extra object    → −12 pts each",
            "Wrong color     → −20 pts each",
            "Structural error → −15 pts",
            "Bad AI caption  → −40 pts",
            "Low CLIP score  → −30 pts",
            "+ MediaPipe anatomy blend (40%)",
        ]
    },
    {
        "icon": "🎨",
        "title": "Visual Realism",
        "subtitle": "0–100 Score",
        "color": ACCENT_PINK,
        "points": [
            "Single Image: CLIP contrast between",
            "  'photorealistic' vs 'AI artifact'",
            "",
            "Dataset Level: Fréchet CLIP Distance",
            "  measures how close the AI image",
            "  distribution is to real photos",
            "",
        ]
    },
]

for i, col in enumerate(cols_data):
    lx = 0.4 + i * 4.3
    color = col["color"]
    # Card background
    add_rect(s, lx, 1.5, 4.0, 5.6, fill_color=CARD_BG,
             line_color=color, line_width=Pt(1.5))
    # Top colour bar
    add_rect(s, lx, 1.5, 4.0, 0.08, fill_color=color)
    # Icon + title
    add_text_box(s, col["icon"], lx+0.15, 1.65, 0.7, 0.6, font_size=Pt(26))
    add_text_box(s, col["title"], lx+0.9, 1.72, 2.9, 0.4,
                 font_size=Pt(14), bold=True, color=WHITE)
    add_text_box(s, col["subtitle"], lx+0.9, 2.1, 2.9, 0.3,
                 font_size=Pt(11), color=color)
    # Points
    body = "\n".join(col["points"])
    add_text_box(s, body, lx+0.2, 2.5, 3.6, 4.3,
                 font_size=Pt(12), color=LIGHT_GREY)

# Composite formula
add_rect(s, 0.5, 7.0, 12.33, 0.37, fill_color=RGBColor(0x1A,0x1F,0x38),
         line_color=ACCENT_PURP, line_width=Pt(1))
add_text_box(s,
    "🌟  Composite = ( Adherence + Hallucination + Realism ) ÷ 3",
    0.5, 7.0, 12.33, 0.37, font_size=Pt(13), bold=True,
    color=WHITE, align=PP_ALIGN.CENTER)


# ── SLIDE 6 : AI MODELS USED ────────────────────────────────────
s = prs.slides.add_slide(blank_layout)
set_slide_bg(s, BG_DARK)
add_rect(s, 0, 0, 13.33, 0.07, fill_color=ACCENT_PURP)

add_text_box(s, "TECHNOLOGY STACK", 0.6, 0.25, 5, 0.4,
             font_size=Pt(11), bold=True, color=ACCENT_PURP)
add_text_box(s, "AI Models & Libraries Used",
    0.6, 0.55, 12, 0.6, font_size=Pt(28), bold=True, color=WHITE)

models = [
    ("🔭", "OpenCLIP  ViT-B-32",      "Vision-Language Model",
     "Measures how well the generated image\nmatches the text prompt semantically.\nOutputs a similarity score (0 to 1).",
     ACCENT_PURP),
    ("📸", "Salesforce  BLIP",         "Image Captioning Model",
     "Reads the AI-generated image and\nauto-generates a natural language\ndescription/caption from it.",
     ACCENT_CYAN),
    ("📖", "spaCy  NLP",               "Text Parsing Library",
     "Parses the text prompt to extract\nobject names, colors, and attributes\nfor comparison with the image.",
     hex_to_rgb("F59E0B")),
    ("🦴", "Google  MediaPipe",        "Body Landmark Detection",
     "Detects human hands, body pose,\nand face landmarks to identify\nanatomy errors (e.g. 6 fingers).",
     ACCENT_GREEN),
]

for i, (icon, name, role, desc, color) in enumerate(models):
    row = i // 2
    col = i % 2
    lx = 0.5 + col * 6.4
    ty = 1.6 + row * 2.65
    add_rect(s, lx, ty, 6.0, 2.4, fill_color=CARD_BG,
             line_color=color, line_width=Pt(1.5))
    add_rect(s, lx, ty, 0.08, 2.4, fill_color=color)
    add_text_box(s, icon, lx+0.2, ty+0.1, 0.8, 0.8, font_size=Pt(30))
    add_text_box(s, name, lx+1.1, ty+0.15, 4.6, 0.45,
                 font_size=Pt(16), bold=True, color=WHITE)
    add_text_box(s, role, lx+1.1, ty+0.6, 4.6, 0.3,
                 font_size=Pt(11), bold=True, color=color)
    add_text_box(s, desc, lx+0.2, ty+1.0, 5.6, 1.2,
                 font_size=Pt(12), color=LIGHT_GREY)


# ── SLIDE 7 : DASHBOARD MODES ───────────────────────────────────
s = prs.slides.add_slide(blank_layout)
set_slide_bg(s, BG_DARK)
add_rect(s, 0, 0, 13.33, 0.07, fill_color=ACCENT_CYAN)

add_text_box(s, "INTERACTIVE DASHBOARD", 0.6, 0.25, 6, 0.4,
             font_size=Pt(11), bold=True, color=ACCENT_CYAN)
add_text_box(s, "3 Evaluation Modes — No Coding Required",
    0.6, 0.55, 12, 0.6, font_size=Pt(28), bold=True, color=WHITE)

modes = [
    ("📊", "Mode 1 : Dataset Batch Analytics",
     [
         "→  Upload a CSV file with hundreds of images",
         "→  Runs all images through the neural pipeline",
         "→  Displays Executive Dashboard with 4 KPI cards",
         "→  Distribution charts, scatter plots, breakdowns",
         "→  Export full results as CSV",
         "→  Auto-sorts images into clean / hallucinated folders",
     ], ACCENT_PURP, 1.4),
    ("🔍", "Mode 2 : Single Image Inspector",
     [
         "→  Upload any single image + type a prompt",
         "→  Live multimodal analysis in real-time",
         "→  Radar chart showing all 5 score dimensions",
         "→  Gauge chart for Composite Quality",
         "→  Badge chips for matched / missing / extra objects",
         "→  Anatomy diagnostic report",
     ], ACCENT_CYAN, 3.9),
    ("🖐️", "Mode 3 : Human Anatomy Benchmark",
     [
         "→  Specifically tests human hand hallucinations",
         "→  Counts fingers — detects 6-finger anomalies",
         "→  Checks joint angles and face structure",
         "→  One of the hardest known problems for AI generators",
         "→  Blends MediaPipe + CLIP for final score",
         "",
     ], ACCENT_GREEN, 6.1),
]

for icon, title, points, color, ty in modes:
    add_rect(s, 0.5, ty, 12.33, 2.2, fill_color=CARD_BG,
             line_color=color, line_width=Pt(1.5))
    add_rect(s, 0.5, ty, 0.08, 2.2, fill_color=color)
    add_text_box(s, icon, 0.7, ty+0.05, 0.75, 0.75, font_size=Pt(28))
    add_text_box(s, title, 1.55, ty+0.1, 10, 0.45,
                 font_size=Pt(15), bold=True, color=WHITE)
    pts = "    ".join([f"  {p}" for p in points[:3]]) + "\n" + \
          "    ".join([f"  {p}" for p in points[3:]])
    body = "\n".join(points)
    add_text_box(s, body, 1.55, ty+0.6, 10.7, 1.4,
                 font_size=Pt(12), color=LIGHT_GREY)


# ── SLIDE 8 : KEY FEATURES ──────────────────────────────────────
s = prs.slides.add_slide(blank_layout)
set_slide_bg(s, BG_DARK)
add_rect(s, 0, 0, 13.33, 0.07, fill_color=ACCENT_GREEN)

add_text_box(s, "KEY FEATURES", 0.6, 0.25, 4, 0.4,
             font_size=Pt(11), bold=True, color=ACCENT_GREEN)
add_text_box(s, "What Makes This Project Special",
    0.6, 0.55, 12, 0.6, font_size=Pt(28), bold=True, color=WHITE)

features = [
    ("🔀", "Multi-Modal",        "Combines NLP + Vision + Anatomy\n— not just one model",         ACCENT_PURP),
    ("🤖", "Fully Automated",    "No human needed to judge images.\nCompletely hands-free.",       ACCENT_CYAN),
    ("💡", "Explainable AI",     "Tells you WHAT is wrong, not just\nthe score",                  ACCENT_PINK),
    ("📦", "Batch Processing",   "Evaluate thousands of images\nat once via CSV upload",           ACCENT_GREEN),
    ("🌐", "Live Web Dashboard", "Browser-based UI — no coding\nneeded to operate",               hex_to_rgb("F59E0B")),
    ("📁", "Auto-Sorting",       "Clean images and hallucinated\nimages auto-routed to folders",   ACCENT_PURP),
]

for i, (icon, title, desc, color) in enumerate(features):
    col = i % 3
    row = i // 3
    lx = 0.4 + col * 4.3
    ty = 1.5 + row * 2.7
    add_rect(s, lx, ty, 3.9, 2.4, fill_color=CARD_BG,
             line_color=color, line_width=Pt(1.5))
    add_rect(s, lx, ty, 3.9, 0.07, fill_color=color)
    add_text_box(s, icon, lx+0.2, ty+0.2, 0.7, 0.7, font_size=Pt(28))
    add_text_box(s, title, lx+0.2, ty+0.95, 3.5, 0.45,
                 font_size=Pt(14), bold=True, color=WHITE)
    add_text_box(s, desc, lx+0.2, ty+1.45, 3.5, 0.75,
                 font_size=Pt(12), color=LIGHT_GREY)


# ── SLIDE 9 : DATASET & RESULTS ─────────────────────────────────
s = prs.slides.add_slide(blank_layout)
set_slide_bg(s, BG_DARK)
add_rect(s, 0, 0, 13.33, 0.07, fill_color=ACCENT_PINK)

add_text_box(s, "DATASET & RESULTS", 0.6, 0.25, 5, 0.4,
             font_size=Pt(11), bold=True, color=ACCENT_PINK)
add_text_box(s, "Data Used & What We Measure",
    0.6, 0.55, 12, 0.6, font_size=Pt(28), bold=True, color=WHITE)

# Dataset info
add_rect(s, 0.5, 1.4, 5.8, 3.3, fill_color=CARD_BG,
         line_color=ACCENT_CYAN, line_width=Pt(1.5))
add_text_box(s, "📂  Dataset", 0.7, 1.5, 5.4, 0.45,
             font_size=Pt(16), bold=True, color=ACCENT_CYAN)
ds_lines = [
    ("DiffusionDB Benchmark", True, Pt(14), WHITE),
    ("", False, Pt(8), WHITE),
    ("• 1,001 prompt-image pairs", False, Pt(13), LIGHT_GREY),
    ("• Real AI-generated images from Stable Diffusion", False, Pt(13), LIGHT_GREY),
    ("• Diverse categories of prompts", False, Pt(13), LIGHT_GREY),
    ("", False, Pt(8), WHITE),
    ("Anatomy Benchmark", True, Pt(14), WHITE),
    ("", False, Pt(8), WHITE),
    ("• Hand hallucination test dataset", False, Pt(13), LIGHT_GREY),
    ("• Finger count anomaly images", False, Pt(13), LIGHT_GREY),
    ("• Real + synthetic mixed benchmark", False, Pt(13), LIGHT_GREY),
]
add_multiline_textbox(s, ds_lines, 0.7, 2.0, 5.4, 2.5)

# Output info
add_rect(s, 6.9, 1.4, 5.9, 3.3, fill_color=CARD_BG,
         line_color=ACCENT_GREEN, line_width=Pt(1.5))
add_text_box(s, "📊  What You Get", 7.1, 1.5, 5.5, 0.45,
             font_size=Pt(16), bold=True, color=ACCENT_GREEN)
out_lines = [
    ("Per-image output:", True, Pt(14), WHITE),
    ("", False, Pt(8), WHITE),
    ("• Prompt Adherence Score (0–100)", False, Pt(13), LIGHT_GREY),
    ("• Hallucination Freedom Score (0–100)", False, Pt(13), LIGHT_GREY),
    ("• Visual Realism Score (0–100)", False, Pt(13), LIGHT_GREY),
    ("• Composite Quality Score (0–100)", False, Pt(13), LIGHT_GREY),
    ("• Matched / Missing / Extra objects list", False, Pt(13), LIGHT_GREY),
    ("• Anatomy diagnostic report", False, Pt(13), LIGHT_GREY),
    ("• Full CSV export + auto-sorted folders", False, Pt(13), LIGHT_GREY),
]
add_multiline_textbox(s, out_lines, 7.1, 2.0, 5.5, 2.5)

# Time info
add_rect(s, 0.5, 4.95, 12.33, 0.9, fill_color=RGBColor(0x1A,0x1F,0x38),
         line_color=ACCENT_PURP, line_width=Pt(1))
add_text_box(s, "⏱️  Processing Speed",
    0.7, 5.0, 3, 0.4, font_size=Pt(13), bold=True, color=ACCENT_PURP)
add_text_box(s,
    "CPU: ~5–15 sec / image          GPU (CUDA): ~1–3 sec / image          10 images on CPU ≈ ~2 minutes",
    0.7, 5.42, 12, 0.35, font_size=Pt(13), color=LIGHT_GREY)

# Score threshold
add_rect(s, 0.5, 6.1, 12.33, 1.0, fill_color=CARD_BG,
         line_color=ACCENT_GREEN, line_width=Pt(1.5))
add_text_box(s,
    "✅  Score ≥ 70  →  Clean Image  (auto-saved to outputs/clean_images/)\n"
    "⚠️  Score < 70  →  Hallucinated  (auto-saved to outputs/hallucinated_images/)",
    0.7, 6.15, 12, 0.85, font_size=Pt(13), bold=True, color=WHITE)


# ── SLIDE 10 : THANK YOU ────────────────────────────────────────
s = prs.slides.add_slide(blank_layout)
set_slide_bg(s, BG_DARK)
add_rect(s, 0, 0, 13.33, 0.07, fill_color=ACCENT_PURP)

# decorative circles
for lx, ty, sz, color in [
    (9.5, 0.5, 4.5, RGBColor(0x1A,0x1F,0x38)),
    (10.0, 1.0, 3.5, RGBColor(0x0F,0x17,0x2A)),
    (0.5, 4.5, 3.0, RGBColor(0x14,0x18,0x27)),
]:
    c = s.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL,
        Inches(lx), Inches(ty), Inches(sz), Inches(sz))
    c.fill.solid()
    c.fill.fore_color.rgb = color
    c.line.fill.background()

add_text_box(s, "🧠", 5.5, 1.5, 2.0, 1.5, font_size=Pt(60), align=PP_ALIGN.CENTER)
add_text_box(s, "Thank You", 2.0, 2.9, 9.33, 1.0,
             font_size=Pt(48), bold=True, color=WHITE, align=PP_ALIGN.CENTER)
add_text_box(s,
    "AI Image Hallucination Evaluation Platform  |  v3.0.0",
    2.0, 3.9, 9.33, 0.5, font_size=Pt(16), color=LIGHT_GREY, align=PP_ALIGN.CENTER)

# Summary pills
summary = [
    ("4 AI Models", ACCENT_PURP),
    ("3 Evaluation Modes", ACCENT_CYAN),
    ("3 Score Pillars", ACCENT_GREEN),
    ("Fully Automated", ACCENT_PINK),
    ("1,001 Sample Dataset", hex_to_rgb("F59E0B")),
]
total_w = len(summary) * 2.2 + (len(summary)-1) * 0.2
start_x = (13.33 - total_w) / 2
for i, (label, color) in enumerate(summary):
    add_pill_badge(s, label, start_x + i * 2.4, 5.1, 2.1, 0.45,
                   bg_color=color, text_color=WHITE)

add_text_box(s, "Open Q & A  —  Live Demo Available",
    2.0, 5.85, 9.33, 0.45, font_size=Pt(14), color=LIGHT_GREY, align=PP_ALIGN.CENTER)

add_rect(s, 0, 7.3, 13.33, 0.2, fill_color=RGBColor(0x14,0x18,0x27))
add_text_box(s, "localhost:8501  |  streamlit run app.py", 0, 7.3, 13.33, 0.2,
             font_size=Pt(10), color=LIGHT_GREY, align=PP_ALIGN.CENTER)


# ── SAVE ────────────────────────────────────────────────────────
out_path = "Hall_v3_Presentation.pptx"
prs.save(out_path)
print(f"✅ Presentation saved → {out_path}")
print(f"   Slides: {len(prs.slides)}")
