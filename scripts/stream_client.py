"""Terminal client that prints the live server-sent events from the API."""

import json
import time

import httpx

URL = "http://127.0.0.1:8000/api/chat/stream"


def main() -> None:
    """Ask questions in a loop and print the streamed status lines and answer."""
    thread_id: str | None = None
    print("Streaming client. Type 'quit' to stop.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        body = {"question": question, "thread_id": thread_id}
        event: str | None = None
        chunks = 0
        started: float | None = None
        with httpx.stream("POST", URL, json=body, timeout=120) as response:
            for line in response.iter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:])
                    if event == "start":
                        thread_id = data["thread_id"]
                    elif event == "status":
                        print(f"\n[{data['message']}]")
                    elif event == "token":
                        if started is None:
                            started = time.perf_counter()
                        chunks += 1
                        print(data["text"], end="", flush=True)
                    elif event == "error":
                        print(f"\nError: {data['message']}")
                    elif event == "done":
                        if data["blocked"] or not data["answer"].strip():
                            print(data["answer"])
                        print()
                        if chunks and started is not None:
                            print(f"[{chunks} chunks over {time.perf_counter() - started:.2f}s]")


if __name__ == "__main__":
    main()
