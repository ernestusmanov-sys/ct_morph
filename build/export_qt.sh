#!/bin/bash
# Выгрузить таблицы Qırım Tilim, нужные для словаря и корпуса, из ночной копии основы (pg_restore -a).
# Запуск: bash build/export_qt.sh "D:/новая темка/backups/qirim_tilim-<дата>.dump"
set -euo pipefail
DUMP="$1"
PG="/c/Program Files/PostgreSQL/16/bin/pg_restore"
OUT="$(dirname "$0")/../data/raw"
mkdir -p "$OUT"
for t in lexemes senses word_frequency lexeme_variants; do "$PG" -a -n lang -t "$t" -f "$OUT/$t.sql" "$DUMP"; done
"$PG" -a -n content -t lesson_blocks -f "$OUT/content.lesson_blocks.sql" "$DUMP"
ls -la "$OUT"
