#!/bin/bash
# Regenerates .claude/GRAPH_SUMMARY.md from graphify-out/graph.json.
# Run after any graphify update . rebuild.

GRAPH_JSON="graphify-out/graph.json"
SUMMARY=".claude/GRAPH_SUMMARY.md"

if [ ! -f "$GRAPH_JSON" ]; then
    echo "graphify-out/graph.json not found. Run 'graphify update .' first."
    exit 1
fi

TOP_NODES=$(python3 - <<'PY'
import json, sys
with open("graphify-out/graph.json") as f:
    g = json.load(f)
nodes = g.get("nodes", [])
edges = g.get("edges", [])
degree = {}
for n in nodes:
    degree[n["id"]] = 0
for e in edges:
    degree[e.get("source", "")] = degree.get(e.get("source", ""), 0) + 1
    degree[e.get("target", "")] = degree.get(e.get("target", ""), 0) + 1
top = sorted(degree.items(), key=lambda x: -x[1])[:5]
for node_id, deg in top:
    label = next((n.get("label", node_id) for n in nodes if n["id"] == node_id), node_id)
    print(f"| {label} | {deg} | [fill manually] |")
PY
)

cat > "$SUMMARY" << GRAPH
# Graph Summary
> Updated: $(date '+%Y-%m-%d %H:%M')
> Source: graphify-out/graph.json

## Top connected nodes
| Node | Connections | Blast radius |
|---|---|---|
${TOP_NODES:-| [run graphify update . to populate] | | |}

## Main clusters
| Cluster | Purpose | Entry | Exit |
|---|---|---|---|
| [FILL MANUALLY] | | | |

## Dynamic relationships
| Location | Dispatches to | Condition |
|---|---|---|
| [FILL MANUALLY] | | |
GRAPH

echo "✅ GRAPH_SUMMARY.md updated at $(date '+%Y-%m-%d %H:%M')"
