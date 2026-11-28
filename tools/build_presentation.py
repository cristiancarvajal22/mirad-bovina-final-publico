"""Crea un HTML autónomo con imágenes, tipografía y PDF integrados."""
from pathlib import Path
import base64
import mimetypes
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "presentacion"
OUT = ROOT / "output/presentacion/Presentacion_Mirada_Bovina.html"
OUT.parent.mkdir(parents=True, exist_ok=True)
PDF = ROOT / "output/pdf/Informe_Mirada_Bovina.pdf"
if not PDF.exists():
    PDF = ROOT / "informe/Informe_Mirada_Bovina.pdf"


def data_uri(path):
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


text = (SOURCE / "index.html").read_text(encoding="utf-8")
for name in ["estilos.css", "mejoras.css"]:
    css = (SOURCE / name).read_text(encoding="utf-8")
    for asset in ["Manrope.ttf", "ilustracion-ojo.svg"]:
        css = css.replace("assets/" + asset, data_uri(SOURCE / "assets" / asset))
    text = re.sub(r'<link\b(?=[^>]*href="' + re.escape(name) + r'")[^>]*>', lambda _: "<style>" + css + "</style>", text)
scripts = []
for name in ["datos.js", "presentacion.js", "mejoras.js"]:
    text = re.sub(r'<script\b(?=[^>]*src="' + re.escape(name) + r'")[^>]*>\s*</script>', "", text)
    scripts.append((SOURCE / name).read_text(encoding="utf-8"))
for name in ["portada.png", "matriz.png", "plano-localizacion.svg"]:
    text = text.replace("assets/" + name, data_uri(SOURCE / "assets" / name))
text = text.replace('href="assets/creditos.json"',
                    'download="creditos.json" href="' + data_uri(SOURCE / "assets/creditos.json") + '"')
text = text.replace('href="../informe/Informe_Mirada_Bovina.pdf"',
                    'download="Informe_Mirada_Bovina.pdf" href="' + data_uri(PDF) + '"')
text = text.replace("Abrir informe PDF", "Descargar informe PDF")
license_text = (SOURCE / "assets/OFL.txt").read_text(encoding="utf-8")
bundle = '<script type="text/plain" id="licencia-manrope">' + license_text + '</script>'
bundle += "<script>\n" + "\n".join(scripts) + "\n</script>"
text = text.replace("</body>", bundle + "\n</body>")
OUT.write_text(text, encoding="utf-8")
print(f"Presentación autónoma: {OUT} ({OUT.stat().st_size:,} bytes)")
