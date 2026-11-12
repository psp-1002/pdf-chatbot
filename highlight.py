import re

import fitz  # PyMuPDF

STOP = {
    "the", "and", "for", "are", "was", "what", "whats", "how", "who", "why", "when", "where",
    "this", "that", "with", "from", "have", "has", "does", "did", "can", "tell", "about",
    "documents", "document", "couldn", "find", "not", "you", "your", "its", "than", "then",
}


def _keywords(text):
    words = (w.strip(".,;:!?()[]\"'-") for w in re.findall(r"[A-Za-z0-9/.%-]+", text.lower()))
    return {w for w in words if len(w) > 1 and w not in STOP}


def pick_sentences(chunk_text, question, answer, top=2):
    """Return the lines/sentences of the chunk that best match the question and answer."""
    kws = _keywords(question + " " + answer)
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", chunk_text) if len(s.strip()) > 3]
    scored = []
    for s in parts:
        score = len(kws & _keywords(s))
        if score:
            scored.append((score, s))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:top]]


def _find_rects(page, text):
    rects = page.search_for(text)
    if rects:
        return rects
    words = text.split()  # fallback: look for short pieces of the text
    found = []
    for i in range(0, len(words), 4):
        frag = " ".join(words[i : i + 4])
        if len(frag) >= 6:
            found += page.search_for(frag)
    return found


def render_highlight(pdf_path, page_index, snippets, dpi=110):
    """Return PNG bytes of the page area around the highlighted snippets, or None."""
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_index]
        rects = []
        for s in snippets:
            rects += _find_rects(page, s)
        if not rects:
            return None
        union = fitz.Rect(rects[0])
        for r in rects:
            page.add_highlight_annot(r)
            union.include_rect(r)
        pr = page.rect
        clip = fitz.Rect(pr.x0, max(pr.y0, union.y0 - 90), pr.x1, min(pr.y1, union.y1 + 90))
        return page.get_pixmap(dpi=dpi, clip=clip).tobytes("png")
    finally:
        doc.close()