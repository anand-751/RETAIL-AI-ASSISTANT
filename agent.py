from __future__ import annotations

import uuid

from db.session import SessionLocal, init_db
from graph.workflow import run_chat_turn


def main() -> None:
    init_db()
    session_id = f"cli-{uuid.uuid4().hex[:8]}"
    print(f"\nRetail AI Assistant Ready (session: {session_id})\n")

    with SessionLocal() as db:
        while True:
            user_input = input("User: ").strip()
            if user_input.lower() in {"exit", "quit", "q"}:
                print("\nAssistant: Goodbye!")
                break
            if not user_input:
                continue

            try:
                response = run_chat_turn(db, session_id=session_id, message=user_input)
                print(f"\nAssistant [{response.route}]:\n{response.reply}\n")
            except Exception as exc:
                print(f"\nAssistant: Something went wrong while processing your request.\nError: {exc}\n")


if __name__ == "__main__":
    main()
