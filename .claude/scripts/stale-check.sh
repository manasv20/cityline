#!/bin/bash
# Compares source file modification dates against memory file dates.
# Prints a warning for any block whose source is newer than its memory file.

MEMORY_DIR=".claude/memory/agents"
SRC_DIRS=("src" "app" "lib" ".")

if [ ! -d "$MEMORY_DIR" ]; then
    echo "No memory directory found at $MEMORY_DIR — skipping stale check."
    exit 0
fi

STALE=0

for mem_file in "$MEMORY_DIR"/*.md; do
    [ -f "$mem_file" ] || continue
    block=$(basename "$mem_file" .md)
    mem_ts=$(stat -f "%m" "$mem_file" 2>/dev/null || stat -c "%Y" "$mem_file" 2>/dev/null)

    for src_dir in "${SRC_DIRS[@]}"; do
        [ -d "$src_dir" ] || continue
        newest_src=$(find "$src_dir" -name "${block}*" -newer "$mem_file" 2>/dev/null | head -1)
        if [ -n "$newest_src" ]; then
            echo "⚠️  $block memory is outdated (source: $newest_src changed after memory was written)."
            echo "   Type 'update memory' to fix first, or 'skip' to proceed with potentially wrong context."
            STALE=$((STALE + 1))
        fi
    done
done

if [ "$STALE" -eq 0 ]; then
    echo "✅ Memory is current."
fi
