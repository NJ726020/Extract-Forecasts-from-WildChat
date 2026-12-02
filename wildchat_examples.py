"""
wildchat_examples.py  -  find forecasting conversations in WildChat and export
one as a LaTeX table for the manuscript. Reproducible: the dataset version
(commit hash), all settings and package versions are saved with the results.

Install once:
    python -m pip install --user "datasets>=2.19" huggingface_hub pandas pyarrow

Step 1  search (streams the data; nothing large is downloaded)
    python wildchat_examples.py search
    python wildchat_examples.py search --revision <hash from run_info.json>   # exact rerun

Step 2  read wildchat_examples/candidates.md, pick a conversation, then
    python wildchat_examples.py export --id <conversation_hash>

Outputs (folder wildchat_examples/):
    candidates.md      top candidates in full, for reading
    candidates.jsonl   all candidates, machine-readable
    run_info.json      dataset, revision, settings, counts, versions, date
    example_<id>.tex   LaTeX table of the chosen conversation, code column empty
"""
import argparse, datetime, hashlib, glob, json, os, platform, re, sys

OUT = "wildchat_examples"
DEFAULT_DATASET = "allenai/WildChat-1M"
FIELD_CONV, FIELD_LANG, FIELD_ID = "conversation", "language", "conversation_hash"

# ---------------------------------------------------------------- filters ---
# 1) first user message asks about a real future event
FORECAST = re.compile(
    r"\b(predict(ion)?|forecast|what are (the|my) chances|chances? (of|that)|"
    r"probability (of|that)|\bodds\b|how likely|likelihood|is it likely|"
    r"who (will|is going to) win|will .{1,40} win\b|what will happen|will there be|"
    r"(price|value) of .{1,30} (in|by|next|at the end)|"
    r"(in|by) (the end of )?20(2[4-9]|3\d))", re.I)
# 2) ...and is not code, homework, fiction, gambling or a jailbreak
EXCLUDE = re.compile(
    r"(```|\bdef |import |python|javascript|\bcode\b|script|pinescript|"
    r"machine learning|lstm|neural network|minesweeper|roulette|crash game|"
    r"\bstory\b|chapter|fanfic|novel|roleplay|essay|homework|exercise|"
    r"find the probability|random variable|distribution|\bDAN\b|jailbreak)", re.I)
# 3) later user turns show engagement; used only for ranking
FOLLOWUP = {
    "asks_for_number": r"(give me a (number|percentage|probability)|what('s| is) the (probability|chance|percentage)|in percent|\d+ ?%)",
    "pushes_back":     r"(are you sure|i disagree|that('s| is) not (right|true)|but what about|i don'?t think|really\?|you('re| are) wrong)",
    "own_estimate":    r"(i think|i believe|in my opinion|my guess|i('d| would) say)",
    "asks_evidence":   r"(\bwhy\b|source|evidence|based on what|how do you know)",
    "reformulates":    r"(what if|suppose|assume|let'?s say|hypothetically)",
}
FOLLOWUP_RE = {k: re.compile(v, re.I) for k, v in FOLLOWUP.items()}
MAX_FIRST_MSG_CHARS = 1500
MIN_USER_TURNS = 2


def user_turns(conv):
    return [(m.get("content") or "") for m in conv if m.get("role") == "user"]


def check(record):
    """Return a candidate dict, or None if the conversation does not qualify."""
    if (record.get(FIELD_LANG) or "English") != "English":
        return None
    conv = record.get(FIELD_CONV)
    conv = [] if conv is None else list(conv)  # list (Hugging Face) or array (parquet)
    users = user_turns(conv)
    if len(users) < MIN_USER_TURNS:
        return None
    first = users[0]
    if len(first) > MAX_FIRST_MSG_CHARS or not FORECAST.search(first) or EXCLUDE.search(first):
        return None
    later = " ".join(users[1:])
    signals = [k for k, p in FOLLOWUP_RE.items() if p.search(later)]
    return {
        "id": record.get(FIELD_ID),
        "timestamp": str(record.get("timestamp")),
        "model": record.get("model"),
        "n_user_turns": len(users),
        "signals": signals,
        "score": len(signals) + min(len(users), 6) / 6,
        "conversation": [{"role": m.get("role"), "content": m.get("content")} for m in conv],
    }


# ---------------------------------------------------------------- sources ---
def resolve_revision(dataset, revision):
    if revision:
        return revision
    try:
        from huggingface_hub import HfApi
        return HfApi().dataset_info(dataset).sha
    except Exception as e:  # offline or gated: still runs, but say so
        print(f"Warning: could not resolve dataset revision ({e}); results may not be exactly reproducible.")
        return None


def stream_hf(dataset, revision):
    from datasets import load_dataset
    ds = load_dataset(dataset, split="train", streaming=True, revision=revision)
    yield from ds  # fixed order for a fixed revision (no shuffling)


def read_files(patterns):
    import pandas as pd
    for f in sorted(p for pat in patterns for p in glob.glob(pat)):
        yield from pd.read_parquet(f).to_dict("records")


def file_hashes(patterns):
    out = {}
    for f in sorted(p for pat in patterns for p in glob.glob(pat)):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        out[os.path.basename(f)] = h.hexdigest()
    return out


def versions():
    v = {"python": platform.python_version()}
    for pkg in ("datasets", "huggingface_hub", "pandas", "pyarrow"):
        try:
            v[pkg] = __import__(pkg).__version__
        except Exception:
            v[pkg] = None
    return v


# ---------------------------------------------------------------- search ----
def cmd_search(a):
    os.makedirs(OUT, exist_ok=True)
    if a.files:
        source = {"files": file_hashes(a.files)}
        rows = read_files(a.files)
    else:
        rev = resolve_revision(a.dataset, a.revision)
        source = {"dataset": a.dataset, "revision": rev}
        rows = stream_hf(a.dataset, rev)

    hits, n = [], 0
    for n, r in enumerate(rows, 1):
        h = check(r)
        if h:
            hits.append(h)
        if n % 25000 == 0:
            print(f"scanned {n:,}  candidates {len(hits)}", flush=True)
        if (a.max_rows and n >= a.max_rows) or (a.stop_after and len(hits) >= a.stop_after):
            break

    hits.sort(key=lambda h: (-h["score"], str(h["id"])))  # deterministic order
    with open(os.path.join(OUT, "candidates.jsonl"), "w", encoding="utf-8") as f:
        for h in hits:
            f.write(json.dumps(h, ensure_ascii=False, default=str) + "\n")
    with open(os.path.join(OUT, "candidates.md"), "w", encoding="utf-8") as f:
        f.write(f"# Forecasting conversations: top {min(a.top, len(hits))} of {len(hits)} (scanned {n:,})\n\n")
        for h in hits[:a.top]:
            f.write(f"## {h['id']}\n{h['timestamp']} | {h['model']} | user turns: {h['n_user_turns']} | "
                    f"signals: {', '.join(h['signals']) or 'none'}\n\n")
            for t, m in enumerate(h["conversation"], 1):
                f.write(f"**{t}. {m['role'].upper()}:** {(m['content'] or '').strip()[:1500]}\n\n")
            f.write("---\n\n")
    info = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "settings": {"max_rows": a.max_rows, "stop_after": a.stop_after,
                     "min_user_turns": MIN_USER_TURNS, "max_first_msg_chars": MAX_FIRST_MSG_CHARS,
                     "forecast_regex": FORECAST.pattern, "exclude_regex": EXCLUDE.pattern,
                     "followup_regex": FOLLOWUP},
        "rows_scanned": n, "candidates": len(hits), "versions": versions(),
    }
    with open(os.path.join(OUT, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"done: scanned {n:,}, {len(hits)} candidates -> {OUT}/candidates.md")
    if source.get("revision"):
        print(f"exact rerun: python {os.path.basename(sys.argv[0])} search --revision {source['revision']}")


# ---------------------------------------------------------------- export ----
LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                 "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex(s):
    s = "".join(LATEX_SPECIAL.get(c, c) for c in s)
    return s.encode("ascii", "ignore").decode()  # drop emoji etc. that break pdflatex


def shorten(s, n):
    s = re.sub(r"\s+", " ", (s or "").strip())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " [\\ldots]"


def cmd_export(a):
    path = os.path.join(OUT, "candidates.jsonl")
    with open(path, encoding="utf-8") as f:
        found = [json.loads(l) for l in f if json.loads(l)["id"] == a.id]
    if not found:
        sys.exit(f"id {a.id} not in {path}; run search first")
    conv = found[0]["conversation"]
    lines = [
        "\\begin{table}[h]", "\\small",
        "\\begin{tabular}{p{0.09\\textwidth} p{0.6\\textwidth} p{0.22\\textwidth}}",
        "\\hline", "Speaker & Excerpt & Code \\\\", "\\hline",
    ]
    for m in conv:
        who = "User" if m["role"] == "user" else "LLM"
        excerpt = tex(shorten(m["content"], a.chars)).replace(tex("[\\ldots]"), "[\\ldots]")
        lines.append(f"{who} & ``{excerpt}'' &  \\\\")
    lines += ["\\hline", "\\end{tabular}",
              f"\\caption{{Example of turn-level coding of a forecasting conversation (WildChat, conversation {tex(str(a.id)[:8])}).}}",
              "\\label{tab:coding-example}", "\\end{table}"]
    out = os.path.join(OUT, f"example_{str(a.id)[:12]}.tex")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"written {out}  (fill in the Code column by hand)")


def main():
    if sys.version_info < (3, 9):
        sys.exit(f"This script needs Python 3.9 or newer; you are running {platform.python_version()} "
                 f"({sys.executable}). Install a current Python from python.org and run it with: py -3.12 {os.path.basename(sys.argv[0])} search")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--dataset", default=DEFAULT_DATASET)
    s.add_argument("--revision", help="dataset commit hash for an exact rerun")
    s.add_argument("--files", nargs="+", help="use local parquet files instead of Hugging Face")
    s.add_argument("--max-rows", type=int, default=300000, help="stop after scanning N conversations")
    s.add_argument("--stop-after", type=int, default=50, help="stop after N candidates")
    s.add_argument("--top", type=int, default=30, help="candidates written to candidates.md")
    e = sub.add_parser("export")
    e.add_argument("--id", required=True, help="conversation_hash from candidates.md")
    e.add_argument("--chars", type=int, default=350, help="max characters per turn in the table")
    a = ap.parse_args()
    cmd_search(a) if a.cmd == "search" else cmd_export(a)


if __name__ == "__main__":
    main()
