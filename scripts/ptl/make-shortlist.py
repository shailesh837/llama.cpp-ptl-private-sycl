#!/usr/bin/env python3
"""Write a token-id list for LLAMA_MTP_SHORTLIST from token counts of your own text.

Usage: make-shortlist.py COUNTS.json N OUT.txt
  COUNTS.json  from shortlist-count.py (token frequencies of a corpus of your domain,
               counted with the tokenizer of a running llama-server)
  N            number of token ids to write (e.g. 98304)
The N most frequent tokens are taken; if the corpus has fewer than N different tokens,
the list is filled with the lowest unused ids. One id per line, sorted."""
import json
import sys

counts_file, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
counts = {int(k): v for k, v in json.load(open(counts_file))["counts"].items()}
ids = sorted(counts, key=lambda t: (-counts[t], t))[:n]
have = set(ids)
t = 0
while len(ids) < n:
    if t not in have:
        ids.append(t)
    t += 1
with open(out, "w") as f:
    f.write("\n".join(str(i) for i in sorted(ids)) + "\n")
print(f"{out}: {len(ids)} ids, {len(have)} seen in the corpus")
