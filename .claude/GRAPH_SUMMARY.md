# Graph Summary
> Updated: 2026-12-30 19:50
> Source: graphify-out/graph.json (230 nodes, 467 edges; code and markdown, no LLM)
> Rebuild: `graphify update .`

## Top connected nodes
| Node | Connections | Blast radius |
|---|---|---|
| `Agent` (cityline/graph.py) | 17 | cli.py, report.py, tests/test_graph.py |
| `add_report()` (cityline/db.py) | 12 | The only write path to incidents and reports. Used by Agent.save and tests |
| `UnderstandError` (cityline/understand.py) | 11 | Raised by understand(); Agent.listen turns it into a handoff |
| `understand()` (cityline/understand.py) | 9 | The only place a model is called. Used by Agent, report.py, tests |
| `match_address()` (cityline/db.py) | 7 | Agent.route and tests |

## Main clusters
| Cluster | Purpose | Entry | Exit |
|---|---|---|---|
| Database | Incidents, reports, address matching, repeat rule | db.connect | add_report, match_address |
| Call flow | LangGraph steps, danger check, reply templates | Agent.take_turn | reply and outcome |
| Model wrapper | One Claude or Ollama call, spend limit | understand() | Turn |
| Scoring | Play 30 scripted calls and score them | report.main | results/*.json |
| Tests | Free logic tests with a scripted model | pytest | pass or fail |
| Voice | Local (Parakeet, Kokoro) or Deepgram speech in and out; `Voice` wraps both | Voice.hear / hear_audio / speak | text or audio |
| Tracing | Optional Langfuse spans (trace.py); no-op without keys | trace.turn, trace.span | Langfuse session per call |
| Live call | Mic recorder, speakers, `--dial` ring-then-speak | call.main | Agent.take_turn per turn |

## Dynamic relationships
| Location | Dispatches to | Condition |
|---|---|---|
| Agent.listen (LangGraph conditional edges) | emergency, goodbye, handoff, ask, question, save | `state["route"]`, set in listen and route. Graphify can't see these edges |
| understand() | _ask_claude or _ask_ollama | Model name starts with `claude-` |
| Agent.listen | emergency | DANGER_WORDS matches, or the model sets danger. Runs before any model call for words |
