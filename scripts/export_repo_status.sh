#!/usr/bin/env bash
set -euo pipefail

OUT_FILE="REPO_STATUS_SNAPSHOT.md"

{
  echo "# Snapshot Técnico de GA-QSVM-SUSY"
  echo "- **Fecha:** $(date '+%Y-%m-%d %H:%M:%S')"
  echo "- **Máquina / Ruta:** $(hostname) —$(pwd)"
  echo "- **Rama actual:** $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'N/A')"
  echo ""
  echo "## Últimos 10 commits"
  echo '```text'
  git log -n 10 --oneline 2>/dev/null || echo "Sin historial git"
  echo '```'
  echo ""
  echo "## Estado de Git (cambios sin commit)"
  echo '```text'
  git status -s 2>/dev/null || echo "Sin estado git"
  echo '```'
  echo ""
  echo "## Estructura relevante del código"
  echo '```text'
  find ga_qsvm qoop scripts configs tests -maxdepth 3 \
    -not -path '*/__pycache__*' -not -name '*.pyc' 2>/dev/null | sort
  echo '```'
  echo ""
  echo "## Resultados y artefactos recientes (top 20)"
  echo '```text'
  ls -lt results/ 2>/dev/null | head -n 20 || echo "Sin carpeta results/"
  echo '```'
} > "$OUT_FILE"

cat "$OUT_FILE"
echo ""
echo "Snapshot guardado en $OUT_FILE (copia este bloque y pégalo en el Gemini Notebook)."
