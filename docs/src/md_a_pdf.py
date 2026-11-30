"""Convierte un Markdown con fórmulas a PDF sin LaTeX instalado.

Cadena: Markdown --(markdown)--> HTML --(PyMuPDF Story)--> PDF.

La máquina de desarrollo no tiene pandoc ni LaTeX, así que:
- cada fórmula en bloque ``$$...$$`` se rasteriza a PNG con el motor
  ``mathtext`` de matplotlib (tipografía Computer Modern) y se incrusta como
  imagen centrada: fracciones, sumatorias e índices se ven como en LaTeX;
- cada fórmula en línea ``$...$`` se traduce a HTML (letras griegas, símbolos
  y ``<sub>``/``<sup>``) para que quede alineada con el texto.
Si una fórmula en bloque no se puede renderizar, la construcción falla para que
no pase inadvertida.
"""

from __future__ import annotations

import io
import re
import shutil
from pathlib import Path

import markdown
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"] = "cm"   # tipografía tipo LaTeX
import matplotlib.pyplot as plt
import pymupdf

DPI_FORMULA = 220
PUNTOS_BLOQUE = 13

ESTILO = """
<style>
body { font-family: sans-serif; font-size: 9.4pt; line-height: 1.42; }
h1 { font-size: 19pt; margin-bottom: 2pt; }
h2 { font-size: 14pt; margin-top: 14pt; margin-bottom: 4pt; color: #1d4f91; }
h3 { font-size: 11pt; margin-top: 10pt; margin-bottom: 3pt; }
p { margin-top: 3pt; margin-bottom: 3pt; }
table { border-collapse: collapse; width: 100%; font-size: 7.8pt; margin: 5pt 0; }
th { border: 0.5px solid #9aa7b4; border-bottom: 1.2px solid #1d4f91; padding: 2pt; text-align: left; }
td { border: 0.5px solid #c3ccd5; padding: 2pt; }
code { font-family: monospace; font-size: 8.3pt; background-color: #f2f4f7; }
pre { font-family: monospace; font-size: 7.8pt; background-color: #f2f4f7; padding: 4pt; }
li { margin-top: 1.5pt; margin-bottom: 1.5pt; }
.m { font-family: serif; font-style: italic; }
.formula { margin: 6pt 0; text-align: center; }
.figura { margin: 6pt 0; text-align: center; }
</style>
"""

#: Comandos de LaTeX que se traducen a un carácter en las fórmulas en línea.
SIMBOLOS = {
    r"\gamma": "γ", r"\tau": "τ", r"\mu": "μ", r"\sigma": "σ", r"\lambda": "λ", r"\kappa": "κ",
    r"\pi": "π", r"\delta": "δ", r"\varepsilon": "ε", r"\alpha": "α", r"\leq": "≤", r"\geq": "≥",
    r"\in": "∈", r"\dots": "…", r"\cdot": "·", r"\times": "×", r"\infty": "∞", r"\sum": "Σ",
    r"\prime": "′", r"\ln": "ln ", r"\max": "max ", r"\to": "→", r"\pm": "±", r"\{": "{", r"\}": "}",
    r"\#": "#", r"\qquad": "  ", r"\quad": " ", r"\,": " ", r"\;": " ", r"\ ": " ",
    r"\left": "", r"\right": "",
}


def formula_en_linea(formula: str) -> str:
    """Traduce una fórmula sencilla de LaTeX a HTML (griegas, símbolos, sub/superíndices)."""
    t = formula.strip()
    t = re.sub(r"\\(?:mathrm|text)\{([^{}]*)\}", lambda m: m.group(1).replace(r"\ ", " "), t)
    t = re.sub(r"\\mathcal\{N\}", "𝒩", t)
    t = re.sub(r"\\mathcal\{X\}", "𝒳", t)
    t = re.sub(r"\\mathbb\{E\}", "𝔼", t)
    t = re.sub(r"\\hat\{([^{}]*)\}", lambda m: m.group(1) + "\u0302", t)
    t = re.sub(r"\\sqrt\{([^{}]*)\}", r"√\1", t)
    t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", t)
    for comando in sorted(SIMBOLOS, key=len, reverse=True):
        t = t.replace(comando, SIMBOLOS[comando])
    # Índices: primero los de un solo carácter, luego las llaves de adentro hacia afuera.
    t = re.sub(r"_([^{\s])", r"<sub>\1</sub>", t)
    t = re.sub(r"\^([^{\s])", r"<sup>\1</sup>", t)
    while re.search(r"[_^]\{[^{}]*\}", t):
        t = re.sub(r"_\{([^{}]*)\}", r"<sub>\1</sub>", t)
        t = re.sub(r"\^\{([^{}]*)\}", r"<sup>\1</sup>", t)
    t = t.replace("{", "").replace("}", "")
    if "\\" in t:
        raise ValueError(f"Fórmula en línea con comandos sin traducir: {formula}")
    return f'<span class="m">{t}</span>'


def _rasterizar(formula: str, destino: Path, n: int) -> str:
    """Rasteriza una fórmula en bloque y regresa la etiqueta <img> con su tamaño en puntos."""
    nombre = f"formula_{n:04d}.png"
    figura = plt.figure(figsize=(0.01, 0.01))
    figura.text(0, 0, f"${formula.strip()}$", fontsize=PUNTOS_BLOQUE)
    figura.savefig(destino / nombre, dpi=DPI_FORMULA, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(figura)
    with pymupdf.open(destino / nombre) as imagen:   # PyMuPDF ya reporta el tamaño en puntos
        ancho, alto = imagen[0].rect.width, imagen[0].rect.height
    return f'<img src="{nombre}" width="{round(ancho)}" height="{round(alto)}">'


def convertir(texto_md: str, ruta_pdf: Path, carpetas_imagenes: list[Path], titulo: str) -> int:
    """Genera ``ruta_pdf`` a partir de Markdown y regresa el número de páginas.

    Las figuras se insertan con HTML (``<img src="archivo.png" width=...>``) y
    se buscan en ``carpetas_imagenes``.
    """
    armado = ruta_pdf.parent / f"_armado_{ruta_pdf.stem}"
    shutil.rmtree(armado, ignore_errors=True)
    armado.mkdir(parents=True)
    contador = iter(range(1, 100_000))

    texto = re.sub(r"\$\$(.+?)\$\$",
                   lambda m: f'\n<p class="formula">{_rasterizar(m.group(1), armado, next(contador))}</p>\n',
                   texto_md, flags=re.DOTALL)
    texto = re.sub(r"(?<!\$)\$([^$\n]+?)\$(?!\$)", lambda m: formula_en_linea(m.group(1)), texto)
    cuerpo = markdown.markdown(texto, extensions=["tables", "sane_lists", "fenced_code"])
    html = f"<html><head>{ESTILO}</head><body>{cuerpo}</body></html>"

    archivo = pymupdf.Archive(str(armado))
    for carpeta in carpetas_imagenes:
        archivo.add(str(carpeta))
    historia = pymupdf.Story(html=html, archive=archivo)
    pagina = pymupdf.paper_rect("letter")
    intermedio = io.BytesIO()
    escritor = pymupdf.DocumentWriter(intermedio)
    mas, paginas = 1, 0
    while mas:
        dispositivo = escritor.begin_page(pagina)
        mas, _ = historia.place(pagina + (50, 50, -50, -50))
        historia.draw(dispositivo)
        escritor.end_page()
        paginas += 1
    escritor.close()
    del historia, archivo   # libera los PNG para poder borrar la carpeta de armado en Windows
    with pymupdf.open("pdf", intermedio.getvalue()) as doc:   # se recomprime: DocumentWriter no comprime
        doc.set_metadata({"title": titulo, "author": "Ernesto Andrés González Lomelí; Rogelio Adrián Arroyo Valencia"})
        for i, p in enumerate(doc, start=1):
            p.insert_text((pagina.width - 90, pagina.height - 25), f"{i} / {paginas}", fontsize=8, color=(0.4, 0.4, 0.4))
        doc.save(str(ruta_pdf), garbage=4, deflate=True, deflate_images=True, clean=True)
    shutil.rmtree(armado)
    return paginas
