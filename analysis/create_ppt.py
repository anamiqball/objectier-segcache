# hot_pages_analysis_slides.py
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

prs = Presentation()

def add_bullet_slide(title, bullets, subtitle=None):
    slide_layout = prs.slide_layouts[1]  # Title and Content
    slide = prs.slides.add_slide(slide_layout)

    # Title
    slide.shapes.title.text = title
    tp = slide.shapes.title.text_frame.paragraphs[0]
    tp.font.size = Pt(40)
    tp.font.bold = True

    # Optional subtitle
    if subtitle:
        tb = slide.shapes.add_textbox(Inches(0.9), Inches(1.6), Inches(11), Inches(0.6))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        p.text = subtitle
        p.font.size = Pt(16)
        p.font.color.rgb = RGBColor(90, 90, 90)

    # Bullets
    body = slide.placeholders[1].text_frame
    body.clear()
    for i, group in enumerate(bullets):
        p = body.add_paragraph() if i > 0 else body.paragraphs[0]
        p.text = group[0]
        p.level = 0
        p.font.size = Pt(20)
        for sub in group[1:]:
            sp = body.add_paragraph()
            sp.text = sub
            sp.level = 1
            sp.font.size = Pt(18)

# Slide 1: Analysis framework & metrics
bullets1 = [
    ("Goal",
     "Quantify whether ‘hot’ segments also contain strong page-level skew.",
     "Expose headroom for page-aware promotion/demotion (ObjectTier)."),
    ("Scope & selection",
     "Per epoch (trace-time window), rank segments by total ASFC; analyze top-K.",
     "Within selected segments, compute per-page (4 KiB) heat: page_sum_asfc, hot_bytes, hot_items."),
    ("Hotness signals",
     "Item is ‘hot’ if ASFC ≥ 16 (current threshold).",
     "Page heat = Σ ASFC of items mapped to the page; page hot-bytes = bytes in hot items."),
    ("Primary metrics",
     "HIR_seg = hot_items / all_items; HBR_seg = hot_bytes / total_bytes (per segment).",
     "Gini_page_hotbytes (inequality of hot-byte distribution across pages).",
     "Top10 / Top10% hot-bytes share (Pareto skew).",
     "Entropy_hotbytes_norm (0=concentrated, 1=uniform).",
     "Page-type mix: mostly-hot / mixed / mostly-cold by byte-share thresholds."),
    ("Stability & controls",
     "Cross-epoch Jaccard/Spearman for top-K segments & top pages.",
     "Sanity checks: totals match segment sums; exclude tombstones; align epoch boundaries.")
]
add_bullet_slide(
    "Analysis framework & metrics",
    bullets1,
    subtitle="How we quantify page-level skew inside the hottest segments",
)

# Slide 2: Findings & implications
bullets2 = [
    ("Observed skew patterns (so far)",
     "Pages inside hot segments show heavy-tail heat (inequality across pages).",
     "Top-10 pages often hold a large share of hot-bytes (high Gini).",
     "Even in ‘top’ pages, hot-byte ratio can be modest (≈30% median) → lots of cold bytes mixed in."),
    ("Why this matters",
     "Hot pages still carry cold payload ⇒ underused DRAM locality.",
     "Object-aware reclustering can concentrate hot items, improving hit-rate or freeing DRAM."),
    ("Policy hooks",
     "Promote if page_sum_asfc is high AND hot_byte_ratio is high & stable.",
     "Demote if page_sum_asfc is high but hot_byte_ratio is low (cold bloat).",
     "Gate actions by stability across epochs to avoid churn."),
    ("Checks before acting",
     "Validate epoch alignment vs trace-time; ensure full HT passes per epoch.",
     "Re-confirm page totals (items/bytes/asfc) aggregate to segment totals."),
    ("Next steps",
     "Automate per-epoch report (top-K segments, top-10 pages, metrics panel).",
     "Prototype page-aware compaction/promotion and simulate hit-rate impact.")
]
add_bullet_slide(
    "Findings & implications",
    bullets2,
    subtitle="Turning evidence of skew into an actionable policy",
)

out = "hot_pages_analysis_slides.pptx"
prs.save(out)
print(f"Saved: {out}")

