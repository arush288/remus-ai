# REMUS local knowledge library

Put UTF-8 `.txt` or `.md` files in this folder. REMUS can index these files locally for retrieval; they are not uploaded.

Use material you wrote, public-domain works, or sources whose licence permits your intended use. Keep the title, source URL, licence, and retrieval date in each file. Do not add private records, paywalled copies, or material that forbids automated reuse.

Build the local index with `python scripts/build_knowledge.py`. The index is stored under `artifacts/` and is ignored by Git.

Retrieval is separate from neural-network training: it lets REMUS find relevant notes at chat time, but does not turn the small demo model into a broadly capable assistant.
