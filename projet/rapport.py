"""Met en page rapport.md dans rapport.pdf. À relancer après chaque modification du texte :

    uv run --with reportlab python projet/rapport.py

reportlab n'est pas dans l'environnement du cours ; `--with` l'ajoute le temps de la commande, sans rien modifier.
Syntaxe comprise : titres #, ##, ###, paragraphes, **gras**, listes, tableaux, et ![légende](figure.png){largeur en cm}.
"""
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ICI = Path(__file__).resolve().parent
LARGEUR = A4[0] - 4 * cm

TEXTE = ParagraphStyle("texte", fontName="Helvetica", fontSize=9.8, leading=13.4, spaceAfter=6)
PUCE = ParagraphStyle("puce", TEXTE, leftIndent=14, bulletIndent=2, spaceAfter=3)
LEGENDE = ParagraphStyle("legende", TEXTE, fontSize=8.3, leading=10.5, textColor=colors.HexColor("#555555"), alignment=1, spaceAfter=9)
CELLULE = ParagraphStyle("cellule", TEXTE, fontSize=8.7, leading=11, spaceAfter=0)
TITRES = {1: ParagraphStyle("t1", TEXTE, fontName="Helvetica-Bold", fontSize=17, leading=21, spaceAfter=8),
          2: ParagraphStyle("t2", TEXTE, fontName="Helvetica-Bold", fontSize=13.5, leading=17, spaceBefore=12, spaceAfter=6, keepWithNext=1),
          3: ParagraphStyle("t3", TEXTE, fontName="Helvetica-Bold", fontSize=10.8, leading=14, spaceBefore=7, spaceAfter=4, keepWithNext=1)}


def gras(texte):
    texte = texte.replace("&", "&amp;").replace("<", "&lt;")
    # Espaces insécables : un nombre reste avec son unité, et la ponctuation haute avec son mot.
    texte = re.sub(r" (?=[%€:;?!»])|(?<=«) |(?<=\d) (?=\d{3}\b)", "\u00a0", texte)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", texte)


def tableau(lignes):
    cellules = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lignes if not re.fullmatch(r"[|\-: ]+", l)]
    n = len(cellules[0])
    # Colonnes proportionnelles à la longueur du texte, avec un minimum pour rester lisibles.
    poids = [max(15, min(50, max(len(l[k]) for l in cellules))) for k in range(n)]
    contenu = [[Paragraph(f"<b>{gras(c)}</b>" if i == 0 else gras(c), CELLULE) for c in l] for i, l in enumerate(cellules)]
    t = Table(contenu, colWidths=[LARGEUR * p / sum(poids) for p in poids], repeatRows=1, splitByRow=0)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.9, colors.HexColor("#333333")),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#cccccc")),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    t.spaceAfter = 8
    return [t]


def figure(legende, fichier, largeur):
    l, h = ImageReader(str(ICI / fichier)).getSize()
    w = float(largeur) * cm
    return [KeepTogether([Image(str(ICI / fichier), w, w * h / l), Paragraph(gras(legende), LEGENDE)])]


def lire(texte):
    elements = []
    for bloc in re.split(r"\n\s*\n", texte.strip()):
        lignes = bloc.split("\n")
        if m := re.match(r"(#+) (.*)", bloc):
            elements.append(Paragraph(gras(m[2]), TITRES[len(m[1])]))
        elif m := re.match(r"!\[(.*)\]\((.*)\)\{(.*)\}", bloc):
            elements += figure(*m.groups())
        elif bloc.startswith("|"):
            elements += tableau(lignes)
        elif re.match(r"(- |\d+\. )", bloc):
            for l in lignes:
                marque, reste = l.split(" ", 1)
                elements.append(Paragraph(gras(reste), PUCE, bulletText="•" if marque == "-" else marque))
            elements.append(Spacer(1, 4))
        else:
            elements.append(Paragraph(gras(" ".join(lignes)), TEXTE))
    return elements


def numero(page, doc):
    page.setFont("Helvetica", 8)
    page.drawCentredString(A4[0] / 2, 1.1 * cm, str(doc.page))


if __name__ == "__main__":
    doc = SimpleDocTemplate(str(ICI / "rapport.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.9 * cm, title="Contrôle des tôles et surveillance des pompes", author="Projet Usine 4.0")
    doc.build(lire((ICI / "rapport.md").read_text(encoding="utf-8")), onFirstPage=numero, onLaterPages=numero)
    print(f"rapport.pdf : {doc.page} pages")
