"""Cria o ZIP de entrega: python make_zip.py <numero_do_grupo>

agent.py e .env ficam na RAIZ do ZIP, como exige o enunciado.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = [".env", "agent.py", "requirements.txt", "README.md"]

if len(sys.argv) != 2 or not sys.argv[1].isdigit():
    sys.exit("Uso: python make_zip.py <numero_do_grupo>")

out = ROOT / f"aa_project_group_{sys.argv[1]}.zip"
missing = [f for f in FILES if not (ROOT / f).exists()]
if missing:
    sys.exit(f"Faltam ficheiros: {missing}")

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(ROOT / f, arcname=f)

with zipfile.ZipFile(out) as z:
    names = z.namelist()
print(f"Criado {out.name}: {names}")
assert "agent.py" in names and ".env" in names, "agent.py/.env têm de estar na raiz"
