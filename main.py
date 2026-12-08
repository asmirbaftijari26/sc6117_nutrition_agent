"""Terminal chat with the coach.   uv run python main.py [--user demo]

For the full app (photos, dashboards, plans) run:  uv run streamlit run app.py
"""

import argparse

from agent import config
from agent.coach import Coach
from agent.storage import UserStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="demo")
    args = ap.parse_args()
    llm = None
    if config.has_openai_key():
        from agent.llm import OpenAILLM

        llm = OpenAILLM()
    else:
        print("(offline mode: no OPENAI_API_KEY - try 'ate large chicken rice with egg', 'summary', 'next session')")
    coach = Coach(UserStore(args.user), llm)
    print("Coach ready. Ctrl+C or 'quit' to exit.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("quit", "exit"):
            break
        if text:
            print("\ncoach>", coach.reply(text))


if __name__ == "__main__":
    main()
