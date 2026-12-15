"""`qa` command: one entry point for the project's tools.

Each subcommand keeps the arguments of the module it wraps, for example
`qa retrieval evaluate --engine clause-fusion --layout context -k 5`.
"""

import importlib
import os
import sys

COMMANDS = {
    "retrieval": ("retrieval", "Fetch pages, search and evaluate retrieval"),
    "answer": ("answer", "Ask, evaluate, summarize or review cited answers"),
    "review": ("review", "Build, grade and score the blinded answer review"),
    "labels": ("evaluation", "Check and review development labels"),
    "freeze": ("freeze", "Write or check the design freeze manifest"),
    "heldout": ("heldout", "Run the frozen held-out evaluation once (M8)"),
    "feedback": ("feedback", "Summarize stored ratings"),
    "model": ("ollama", "Check the local Ollama model (model check)"),
    "serve": (None, "Run the HTTP service on loopback (one worker)"),
}


def usage():
    lines = ["usage: qa <command> [args...]", "", "commands:"]
    lines += [f"  {name:<10} {help}" for name, (_, help) in COMMANDS.items()]
    return "\n".join(lines)


def serve(args):
    import uvicorn

    port = int(args[0]) if args else int(os.environ.get("QA_PORT", "8000"))
    uvicorn.run(
        "fastapi_docs_qa.service:app",
        host="127.0.0.1",
        port=port,
        workers=1,
        access_log=False,
    )


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(
            usage(),
            file=sys.stderr if argv and argv[0] not in ("-h", "--help") else sys.stdout,
        )
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    name, rest = argv[0], argv[1:]
    module = COMMANDS[name][0]
    if module is None:
        serve(rest)
        return 0
    sys.argv = [f"qa {name}", *rest]
    importlib.import_module(f"fastapi_docs_qa.{module}").main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
