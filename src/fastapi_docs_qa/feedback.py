"""Local opt-in ratings. No prompts, generated text or evaluation labels."""

import json
import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

DEFAULT_DB = Path(os.environ.get("QA_FEEDBACK_DIR", ".local")) / "feedback.sqlite3"


def save(path, context, vote):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=2)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            response_id TEXT PRIMARY KEY,
            engine TEXT NOT NULL,
            revision TEXT NOT NULL,
            action TEXT NOT NULL,
            citations TEXT NOT NULL,
            rating TEXT NOT NULL CHECK (rating IN ('helpful','unhelpful')),
            reason TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")
        db.execute(
            """INSERT INTO feedback
            (response_id,engine,revision,action,citations,rating,reason)
            VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(response_id) DO UPDATE SET
            rating=excluded.rating, reason=excluded.reason, updated_at=CURRENT_TIMESTAMP
            WHERE feedback.rating != excluded.rating OR feedback.reason IS NOT excluded.reason""",
            (vote.response_id, *context, vote.rating, vote.reason),
        )
    return {"rating": vote.rating, "reason": vote.reason}


def summary(path=DEFAULT_DB):
    ratings, actions, reasons, sources = Counter(), Counter(), Counter(), Counter()
    if path.exists():
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            for rating, action, reason, refs in db.execute(
                "SELECT rating,action,reason,citations FROM feedback"
            ):
                ratings[rating] += 1
                actions[action] += 1
                if reason:
                    reasons[reason] += 1
                if rating == "unhelpful":
                    sources.update(json.loads(refs))
    return {
        "total": ratings.total(),
        "ratings": dict(ratings),
        "actions": dict(actions),
        "reasons": dict(reasons),
        "frequent_refs_in_unhelpful_responses": dict(sources.most_common(10)),
    }


def main():
    print(json.dumps(summary(), indent=2))


if __name__ == "__main__":
    main()
