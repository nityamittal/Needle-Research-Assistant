# Needle Research Assistant — Repository Audit

Full review of every file in the repository, with emphasis on security.
Severity scale: **Critical / High / Medium / Low**.

---

## 1. Security findings

### 1.1 CRITICAL — Real GCP infrastructure identifiers committed to git history

The committed `.env` currently contains placeholders, but **git history does not**.
Commit `22840c3` ("follow-ups and summary template reply added") committed a real
`.env` containing:

- Real GCP project ID: `[redacted-project-id]`
- Real Vertex Vector Search index IDs (`[redacted-index-id]`, `[redacted-index-id]`)
- Real index endpoint resource names (full `projects/.../indexEndpoints/...` paths)
- The filename of a service-account key
  (`[redacted-project-id]-[redacted].json`) and a developer's local
  Windows path/username

These are permanently retrievable with `git log -p -- .env` by anyone with repo
access. Project IDs and endpoint names are not credentials, but they materially
help an attacker target the project (e.g. combined with any leaked ADC/service
account key or a misconfigured IAM binding), and the service-account key
filename confirms a key file existed inside the repo working directory.

**Remediation:**
- Treat the project as exposed: audit IAM, rotate any service-account keys ever
  used with this repo, and consider the endpoints/indexes non-secret but targetable.
- Rewrite history (`git filter-repo --path .env --invert-paths`) or squash the
  repo if it is/was public, then force-push and invalidate forks/clones.
- `git rm --cached .env` — `.env` is listed in `.gitignore` but is **still
  tracked** (gitignore does not apply to already-tracked files), so every future
  edit to it will be committed again.

### 1.2 CRITICAL — No authentication, authorization, or tenancy anywhere

The Streamlit app has zero access control, and the Dockerfile serves it on
`0.0.0.0:8080`. Anyone who can reach the app can:

- **Destroy all data**: "Clear entire Library" calls `clear_kb()` →
  `clear_kb_chunks()` deletes every document in the Firestore `kb_chunks`
  collection. There is no confirmation step, no auth, no undo.
- **Delete individual documents** (`delete_kb_document`).
- **Write unbounded data at your expense**: upload arbitrary PDFs or arXiv IDs,
  each of which triggers Vertex embedding calls and index upserts. This is a
  direct billing-abuse vector (embeddings + Vector Search + Firestore writes).
- **Drive Gemini calls at your expense** via chat and prompt-rewrite, with no
  rate limiting or quota per user.

There is also a **single global library shared by all users** — one `kb_meta/default`
description, one `kb_chunks` collection, one chat corpus. Any user sees and can
delete every other user's documents.

**Remediation:** put the app behind an identity layer (IAP on Cloud Run, or at
minimum Streamlit auth / reverse-proxy auth), scope data per user, gate all
destructive operations, and add rate limiting.

### 1.3 HIGH — Cross-user mutation of global model settings

`vertex_client.GEN_OPTIONS` is module-level mutable state, and Streamlit shares
module state across **all sessions of all users**. The sidebar "Model Settings"
panel (`app.py` → `set_gen_options`) therefore lets any anonymous visitor change
temperature / max tokens / top-k **for every other user of the deployment**.
Same class of issue: `_CITATION_COUNT_CACHE_ALL_YEARS` in `app.py` is a global
unbounded dict (cross-user cache + slow memory leak).

**Remediation:** store generation options in `st.session_state`, pass them per
call; bound the citation cache (e.g. `functools.lru_cache` or TTL).

### 1.4 HIGH — Untrusted PDF parsing with an outdated PyMuPDF

Arbitrary user uploads are parsed with **PyMuPDF 1.24.2** (April 2024). MuPDF has
had multiple memory-corruption CVEs since; parsing hostile PDFs from anonymous
users with an old native-code parser is a real code-execution risk, and the
container runs as **root** (see 1.8), so a parser compromise owns the container
and its GCP service-account credentials (metadata server / ADC).

**Remediation:** upgrade PyMuPDF to latest; run as non-root; ideally parse
uploads in a sandboxed/isolated worker; enforce upload size limits
(`server.maxUploadSize`).

### 1.5 HIGH — Outdated / vulnerable / unhygienic dependencies

`requirements.txt`:

- `requests==2.31.0` — vulnerable to CVE-2024-35195 (cert-verification bypass on
  session reuse) and CVE-2024-47081 (netrc credential leak); fixed in ≥2.32.x.
- `streamlit==1.33.0` — predates fixes such as CVE-2024-42474 (path traversal
  in static file serving on Windows); many releases behind.
- `langchain-community==0.0.33` — a version line with numerous published CVEs
  (SSRF/XXE/injection in various loaders); it is only used for `PyMuPDFLoader`,
  which could be replaced with 5 lines of direct PyMuPDF (already a dependency).
- `pandas==2.0.0`, `arxiv==2.1.0` — stale.
- `pinecone-client==3.2.2` — **completely unused** (nothing imports pinecone;
  `query_pinecone()` is just a legacy name). Dead attack/maintenance surface.
- `vertexai>=1.0.0` — unpinned, and redundant: `vertexai` ships inside
  `google-cloud-aiplatform`. Also no hashes/lockfile anywhere.

### 1.6 MEDIUM — Prompt injection into the RAG pipeline (by design of the prompt format)

`chatpdf.chat()` and `pdf2pdf.prompt_to_query()` concatenate the system prompt,
conversation history, user question, and retrieved chunk text into **one flat
string** sent as a single user turn. Any uploaded PDF (or arXiv paper) whose
text says "ignore previous instructions…" becomes part of the instruction
stream with the same authority as the system prompt. Consequences here are
mostly answer manipulation and citation forgery, but the assistant's output is
rendered to other users of the shared library (see 1.2), so one user's poisoned
PDF can manipulate what everyone else is told.

**Remediation:** use Vertex `system_instruction` + role-separated contents;
delimit retrieved context clearly and instruct the model to treat it as data;
never let retrieved text share a channel with instructions.

### 1.7 MEDIUM — Unbounded outbound request & missing timeout

`chatpdf._download_arxiv_pdf()` calls `requests.get(pdf_url)` with **no
timeout** — a slow/hanging remote blocks the Streamlit worker indefinitely
(easy DoS). It also loads the whole PDF into memory (`resp.content`) with no
size cap. `citations.py` has timeouts, but `citation_count_for_year(...,
use_crossref=True)` makes **one Crossref call per citing DOI** serially in the
UI thread — a heavily-cited paper means hundreds of blocking HTTP calls
triggered by a single button click.

### 1.8 MEDIUM — Docker image issues

- `COPY . .` copies **everything** into the image — including `.env`
  (placeholders today, but one real value and it's baked into every image
  layer), the `PDFs/` directory, and `.git` if built from a full checkout.
  There is **no `.dockerignore`** (`.gcloudignore` does not apply to Docker builds).
- Container runs as **root**; no `USER` directive.
- No healthcheck; `build-essential` left in the final image (bigger surface).

**Remediation:** add a `.dockerignore` (at minimum `.env`, `.git`, `PDFs/`,
`__pycache__`), add a non-root `USER`, consider a multi-stage build.

### 1.9 MEDIUM — Error and log hygiene

- UI surfaces raw exception text to end users (`st.error(f"Failed to add paper: {e}")`
  etc.) — leaks GCP resource names, index paths, and internal file paths.
- `vs_upsert.py` prints full index resource names at import time on every boot.
- Logging is all bare `print()`; no structured logging, no levels.

### 1.10 LOW — Hardcoded project number fallback

`vs_upsert.py:12` — `PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT") or "[redacted-project-number]"`.
A real project number is hardcoded as a silent fallback: misconfigured
deployments will quietly target someone's actual project, and the number itself
is leaked in source.

### 1.11 LOW — Markdown/content injection in chat UIs

`app.py`'s chat escapes content with `html.escape` (good). But `chatui.py`
renders assistant output and citation titles/authors/links with `st.markdown()`
— those values come from LLM output and from Firestore metadata that
originates in **user-uploaded PDF titles** and arXiv metadata. `st.markdown`
blocks raw HTML by default, but markdown links/images still allow phishing-style
link injection into other users' views of the shared library. The heavy use of
`unsafe_allow_html=True` throughout is safe today only because inputs happen to
be escaped or static — it's a fragile pattern.

### 1.12 LOW — "Delete" does not actually delete

`clear_kb()` / `delete_kb_document()` remove Firestore metadata only; the
embedding vectors **remain in the Vertex index** (acknowledged in a UI warning).
Beyond wasting `top_k` retrieval slots on ghost neighbors, this is a data-
retention problem: content a user believes deleted is still recoverable as
embeddings and still influences retrieval. Use `remove_datapoints` on the index
when deleting.

### 1.13 LOW — `.gitignore` red flags

- `.env` and `PDFs/` are ignored **but both are tracked** — the ignore entries
  are dead letters.
- `*.json` is globally ignored — almost certainly added because a service-account
  key JSON lived in the repo directory (consistent with the path found in `.env`
  history). Keys should never be in the working tree at all.
- `.gitignore` ignores itself (last line), which is nonsensical.

---

## 2. Bugs and correctness issues

1. **`citations.py` — duplicated/broken function definition.** The first
   `_fetch_opencitations_citations` (line ~36) has a body consisting only of
   `import requests`; a second definition immediately shadows it. Dead,
   confusing code that only works by accident of ordering.
2. **`app.py` — uploaded-PDF document IDs are random temp names.**
   `upsert_pdf_file(tmp_path, ...)` derives `doc_slug` from the temp file
   basename (`tmpXXXXXX`), so Library doc IDs look like `upload-tmpab12cd`.
   The original filename is only used for the display title. Re-uploading the
   same PDF creates a duplicate document instead of updating it (no dedup),
   and IDs carry no meaning.
3. **`backfill_metadata_firestore.py` — lossy float conversion.**
   `doc_id: Any = float(arxiv_id)` turns `"0704.1000"` into `704.1`, colliding
   with `"0704.100"`. It's stored in `id`, which is then stripped before write,
   so today it's dead code — but it's a trap.
4. **Sorting bug in results tables** (`app.py`): when no dates exist, results
   sort by `Similarity Score` **ascending** — but the "score" is
   `find_neighbors` **distance** in some configs and similarity in others;
   ascending is right for distance, wrong for similarity. Also dates are sorted
   as raw strings.
5. **Filters silently shrink results** (`app.py`): filtering happens *after*
   retrieving `top_k` neighbors, so asking for 10 papers with a category filter
   may return 2 with no indication why. Vertex metadata filtering (restricts)
   should be applied at query time.
6. **`metadata_store.list_kb_documents` / `delete_kb_document` stream the whole
   collection** on every call — O(N) Firestore reads per page view of "Manage
   Library" and per delete. Delete should use a range query on document ID
   prefix; listing should use an aggregate or a per-document summary doc.
7. **`chatpdf.py` — import at line 227** (`from metadata_store import ...`) in
   the middle of the module, duplicating an existing import.
8. **`arxiv` deprecated API**: `search.results()` is deprecated in arxiv 2.x in
   favor of `arxiv.Client().results(search)`.
9. **`chatui.py` is dead code** — nothing imports it; it duplicates the chat
   flow in `app.py` with a different session-state key (`messages` vs
   `chat_history`), guaranteeing drift. Same for `test_vertex.py` (fine as a
   scratch script, but it hardcodes model names that the rest of the app takes
   from env).
10. **`pdf2pdf.query_pinecone` naming** — misleading (queries Vertex), noted in
    README but never fixed.
11. **`README.md` is truncated** — the Setup section ends mid-code-block; env
    var documentation and deployment instructions are missing.
12. **A 300 KB PDF is committed** (`PDFs/3442188.3445922.pdf`) despite `PDFs/`
    being gitignored; it's also a copyrighted paper being redistributed.

---

## 3. Missing engineering hygiene

- **No tests** of any kind, no CI, no linting/formatting config.
- **No lockfile** (`pip-tools`/`uv`/`poetry`) — builds are not reproducible.
- **No LICENSE file.**
- **Heavy import-time side effects**: `vertex_client`, `vertex_vs_client`,
  `metadata_store`, and `vs_upsert` all create GCP clients (and `vs_upsert`
  makes a network call, `get_index`) **at import time**, so `import app` fails
  hard without full GCP config and slows every cold start.
- Config duplicated across modules; each file calls `load_dotenv()` separately.

---

## 4. Priority fix list

| # | Action | Addresses |
|---|--------|-----------|
| 1 | Rotate/audit GCP credentials; rewrite git history to purge `.env`; `git rm --cached .env` | 1.1 |
| 2 | Add authentication + per-user data scoping; gate destructive ops | 1.2 |
| 3 | Upgrade all dependencies (esp. PyMuPDF, requests, streamlit, langchain-community); drop pinecone-client; add a lockfile | 1.4, 1.5 |
| 4 | Add `.dockerignore`, non-root `USER`, upload size limits | 1.4, 1.8 |
| 5 | Move `GEN_OPTIONS` into per-session state | 1.3 |
| 6 | Add timeouts/size caps to all outbound HTTP; move slow citation lookups off the UI path | 1.7 |
| 7 | Role-separated prompting (`system_instruction`), treat retrieved text as data | 1.6 |
| 8 | Delete vectors from the Vertex index on library delete/clear | 1.12 |
| 9 | Fix bugs in section 2; delete dead code (`chatui.py`, duplicate defs, unused imports) | §2 |
