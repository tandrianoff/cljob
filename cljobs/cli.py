"""Command line entry point.

    python -m cljobs.cli 02139 --radius 10
    python -m cljobs.cli "Cambridge, MA" --radius 15 --query warehouse --gigs
    python -m cljobs.cli --chat
"""
from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser(description="Find entry-level Craigslist jobs near a location.")
    ap.add_argument("location", nargs="?", help="ZIP code or 'City, ST'")
    ap.add_argument("--radius", type=int, default=10, help="miles (default 10)")
    ap.add_argument("--query", default="", help="optional keywords")
    ap.add_argument("--gigs", action="store_true", help="also search the gigs section")
    ap.add_argument("--max-details", type=int, default=25, help="postings to open and classify (default 25)")
    ap.add_argument("--sites", nargs="*", help="Craigslist sites to search, e.g. boston worcester")
    ap.add_argument("--json", action="store_true", help="print raw JSON")
    ap.add_argument("--model", help="'provider:model', e.g. openai:gpt-5-mini (default: $CLJOBS_MODEL or openai:gpt-5-mini)")
    ap.add_argument("--chat", action="store_true", help="talk to the ReAct agent instead")
    args = ap.parse_args()

    if args.chat:
        return chat(args.model)
    if not args.location:
        ap.error("location is required unless --chat")

    from .classify import DEFAULT_MODEL, make_llm_classifier
    from .graph import build_graph, run_search
    from .source import CraigslistSource

    source = CraigslistSource()
    graph = build_graph(source, make_llm_classifier(args.model or DEFAULT_MODEL))
    state = run_search(graph, args.location, args.radius, query=args.query, include_gigs=args.gigs,
                       max_details=args.max_details, sites=args.sites)

    if args.json:
        print(json.dumps({k: state.get(k) for k in ("notes", "stats", "results")}, indent=2, default=str))
        return
    for note in state.get("notes", []):
        print(f"· {note}")
    print(f"· stats: {state.get('stats', {})}  (Craigslist requests: {source.requests_made})\n")
    for i, r in enumerate(state.get("results", []), 1):
        dist = f"{r['distance_mi']} mi" if r["distance_mi"] is not None else "distance unknown"
        flag = "  ⚠ scam risk: medium (" + "; ".join(r["scam_signals"]) + ")" if r["scam_risk"] == "medium" else ""
        print(f"{i}. {r['title']} — {r['location'] or '?'} ({dist})")
        print(f"   {r['summary']}  [confidence {r['confidence']}]{flag}")
        print(f"   {r['url']}\n")
    if not state.get("results"):
        print("No entry-level matches. Try a bigger radius, --gigs, or no --query.")


def chat(model: str | None = None) -> None:
    from .agent import build_agent
    from .classify import DEFAULT_MODEL, make_llm_classifier

    model = model or DEFAULT_MODEL
    agent = build_agent(model, classifier=make_llm_classifier(model))
    messages: list = []
    print("Ask for jobs, e.g. 'entry level jobs within 15 miles of 02139'. Ctrl-D to quit.")
    while True:
        try:
            text = input("\n> ").strip()
        except EOFError:
            break
        if not text:
            continue
        messages.append({"role": "user", "content": text})
        out = agent.invoke({"messages": messages}, config={"recursion_limit": 12})
        messages = out["messages"]
        print(str(messages[-1].text))


if __name__ == "__main__":
    main()
