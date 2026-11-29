from pathlib import Path

ROOT = Path(".").resolve()
OUT_DIR = ROOT / "notebook_export"
OUT_DIR.mkdir(exist_ok=True)

ALLOWED_EXTS = {".py", ".sh", ".md", ".toml", ".yml", ".yaml", ".json", ".txt"}
IGNORE_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "wandb", "results",
    "logs", "notebook_export", ".pytest_cache", ".mypy_cache", "images", "qspjson",
}
IGNORE_FILES = {"REPO_STATUS_SNAPSHOT.md", "uv.lock"}
MAX_FILE_BYTES = 150_000  # Evita archivos de datos/JSON gigantes

def should_include(path: Path) -> bool:
    if not path.is_file():
        return False
    rel_parts = path.relative_to(ROOT).parts
    if any(part in IGNORE_DIRS or "qubits_train_" in part for part in rel_parts):
        return False
    if path.name in IGNORE_FILES or path.suffix.lower() not in ALLOWED_EXTS:
        return False
    if path.stat().st_size > MAX_FILE_BYTES:
        print(f"Omitido por tamaño (>150 KB): {path.relative_to(ROOT)}")
        return False
    return True

def write_bundle(output_file: Path, title: str, files: list[Path]) -> None:
    files = sorted(files)
    with output_file.open("w", encoding="utf-8") as out:
        out.write(f"# {title}\n\n")
        out.write(f"Total de archivos incluidos: {len(files)}\n\n")
        for f in files:
            rel = f.relative_to(ROOT)
            lang = {".py": "python", ".sh": "bash"}.get(f.suffix.lower(), f.suffix.lstrip("."))
            out.write(f"## Archivo: `{rel}`\n\n")
            out.write(f"````{lang}\n")
            out.write(f.read_text(encoding="utf-8", errors="replace"))
            out.write("\n````\n\n")
    size_kb = output_file.stat().st_size / 1024
    print(f"Generado: {output_file.relative_to(ROOT)} ({len(files)} archivos, {size_kb:.1f} KB)")

all_files = [p for p in ROOT.rglob("*") if should_include(p)]
qoop_files = [p for p in all_files if p.relative_to(ROOT).parts[0] == "qoop"]
app_files = [p for p in all_files if p.relative_to(ROOT).parts[0] != "qoop"]

write_bundle(
    OUT_DIR / "01_CODIGO_GA_QSVM_APP.md",
    "Código Completo: GA-QSVM (App, Scripts, Configs, Tests y Raíz)",
    app_files,
)
write_bundle(
    OUT_DIR / "02_CODIGO_QOOP_ENGINE.md",
    "Código Completo: Motor QOOP",
    qoop_files,
)
