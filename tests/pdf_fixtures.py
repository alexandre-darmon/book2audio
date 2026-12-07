"""Test PDFs that look like printed books: cover, table of contents, running heads, page numbers, hyphenation, outline."""
import sys
from reportlab.lib.pagesizes import A5
from reportlab.pdfgen import canvas
from reportlab.pdfbase.pdfmetrics import stringWidth

W, H = A5
PARAS = [
    "Le matin où tout commença, la pluie battait les carreaux de la petite maison du quai. Marthe s'était levée avant l'aube, comme chaque jour depuis trente ans, et avait allumé le poêle en silence pour ne réveiller personne.",
    "— Tu ne dors donc jamais ? demanda une voix derrière elle.",
    "— Pas quand il pleut, répondit-elle sans se retourner. La pluie me rappelle mon père, et mon père ne dormait jamais non plus.",
    "Elle posa la cafetière sur le feu et regarda par la fenêtre. Au-delà du quai, le fleuve gonflé charriait des branches, des planches, parfois un tonneau échappé d'une cave inondée. Les bateliers ne sortiraient pas aujourd'hui ; personne ne sortirait, d'ailleurs, sauf le facteur, qui n'avait jamais manqué une tournée de sa vie.",
    "Il arriva vers huit heures, trempé jusqu'aux os, et lui tendit une enveloppe jaunie dont l'écriture lui sembla aussitôt familière. Elle la retourna plusieurs fois entre ses doigts avant d'oser l'ouvrir.",
    "* * *",
    "La lettre ne comptait que trois lignes. Elle les lut une première fois sans comprendre, puis une deuxième, puis une troisième, et à chaque lecture les mots semblaient changer de sens, comme si quelqu'un, quelque part, s'amusait à les déplacer pendant qu'elle avait les yeux ailleurs.",
]


def wrap(text, font, size, width):
    words, lines, line = text.split(), [], ""
    for w in words:
        trial = (line + " " + w).strip()
        if stringWidth(trial, font, size) <= width:
            line = trial
            continue
        # hyphenate long words at the line end, as typesetters do
        if len(w) > 7 and "-" not in w:
            cut = len(w) // 2
            head = (line + " " + w[:cut] + "-").strip()
            if stringWidth(head, font, size) <= width:
                lines.append(head)
                line = w[cut:]
                continue
        lines.append(line)
        line = w
    lines.append(line)
    return lines


def make(path, outline=True, chapters=4, title="La Maison du quai", author="Jeanne Exemple"):
    c = canvas.Canvas(path, pagesize=A5)
    c.setTitle(title)
    c.setAuthor(author)
    # cover
    c.setFillColorRGB(0.15, 0.25, 0.4); c.rect(0, 0, W, H, fill=1)
    c.setFillColorRGB(1, 1, 1); c.setFont("Times-Bold", 28); c.drawCentredString(W / 2, H * 0.6, title)
    c.setFont("Times-Roman", 16); c.drawCentredString(W / 2, H * 0.5, author)
    c.showPage()
    # table of contents page
    c.setFont("Times-Bold", 16); c.drawString(50, H - 80, "Table des matières")
    c.setFont("Times-Roman", 11)
    for i in range(chapters):
        c.drawString(60, H - 120 - 18 * i, f"Chapitre {['I','II','III','IV','V','VI'][i]} . . . . . . . . . {3 + 2 * i}")
    c.showPage()
    page = 3
    margin, font, size, lead = 50, "Times-Roman", 11, 14
    width = W - 2 * margin
    for ch in range(chapters):
        name = f"Chapitre {['I','II','III','IV','V','VI'][ch]}"
        sub = ["La lettre", "Le fleuve", "Le retour", "La nuit", "Le départ", "La fin"][ch]
        if outline:
            c.bookmarkPage(f"c{ch}")
            c.addOutlineEntry(f"{name}. {sub}", f"c{ch}", level=0)
        y = H - 140
        c.setFont("Times-Bold", 20); c.drawCentredString(W / 2, y, name); y -= 26
        c.setFont("Times-Italic", 14); c.drawCentredString(W / 2, y, sub); y -= 40
        first_page_of_chapter = True
        for rep in range(3):
            for para in PARAS:
                if para == "* * *":
                    y -= lead
                    c.setFont(font, size); c.drawCentredString(W / 2, y, para); y -= lead * 1.5
                    continue
                lines = wrap(para, font, size, width - 15)
                for k, line in enumerate(lines):
                    if y < 70:
                        # footer and running head, then new page
                        c.setFont(font, 9); c.drawCentredString(W / 2, 35, str(page))
                        if not first_page_of_chapter:
                            c.drawCentredString(W / 2, H - 35, title if page % 2 == 0 else name)
                        c.showPage(); page += 1; y = H - 70; first_page_of_chapter = False
                    c.setFont(font, size)
                    x = margin + (15 if k == 0 else 0)
                    if k < len(lines) - 1:   # justified
                        words = line.split()
                        gap = (width - (15 if k == 0 else 0) - sum(stringWidth(w, font, size) for w in words)) / max(1, len(words) - 1)
                        for w in words:
                            c.drawString(x, y, w); x += stringWidth(w, font, size) + gap
                    else:
                        c.drawString(x, y, line)
                    y -= lead
        c.setFont(font, 9); c.drawCentredString(W / 2, 35, str(page))
        if not first_page_of_chapter:
            c.drawCentredString(W / 2, H - 35, title if page % 2 == 0 else name)
        c.showPage(); page += 1
    c.save()


if __name__ == "__main__":
    make(sys.argv[1], outline=sys.argv[2] == "outline")
