"""Talk to the agent by typing.

uv run python -m cityline.cli            # a plain call; reports are kept in cityline.db between runs
uv run python -m cityline.cli --trace    # also show what the model heard and which step ran
uv run python -m cityline.cli --diagram  # print the call flow as a Mermaid diagram
Delete cityline.db to start over. Set CITYLINE_MODEL to try another model.
"""

import sys
import uuid

from cityline import trace as langfuse
from cityline.graph import GREETING, Agent
from cityline.understand import understand


def traced(text, agent_said):
    turn = understand(text, agent_said)
    print(f"        heard: {turn.model_dump_json(exclude_none=True)}")
    return turn


def main():
    if "--diagram" in sys.argv:
        agent = Agent(":memory:")
        print(agent.graph.get_graph().draw_mermaid())
        agent.close()
        return
    trace = "--trace" in sys.argv
    agent = Agent("cityline.db", understand=traced if trace else understand)
    call_id = str(uuid.uuid4())
    print(f"Agent: {GREETING}")
    outcome, turns = None, 0
    while not outcome:
        try:
            text = input("You:   ")
        except (EOFError, KeyboardInterrupt):
            print("\n(call dropped)")
            break
        turns += 1
        with langfuse.turn(call_id, turns, text) as step:
            state = agent.take_turn(call_id, text)
            step.update(output=state["reply"], metadata={"route": state.get("route"), "outcome": state.get("outcome")})
        outcome = state.get("outcome")
        if trace:
            print(f"        step: {state.get('route')} (model {state.get('think_seconds', 0):.2f}s)")
        print(f"Agent: {state['reply']}")
    agent.close()
    langfuse.flush()


if __name__ == "__main__":
    main()
