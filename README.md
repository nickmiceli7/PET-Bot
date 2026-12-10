# PET code guide

A chat app that points developers and contributors to the right files in the PET repository.
It reads the index that the PET repo's GitHub Action publishes (`chatbot/data/manifest.json` and
`cards.jsonl`) and the files themselves, over HTTPS from the public repo. It does not need a copy of
the PET code, and it picks up new commits by itself (the index reloads every 10 minutes).

## How a question is answered
1. The last 6 messages plus the new question go to the model (`gpt-6-luna` by default).
2. The model calls a `search_codebase` tool with a self-contained query. This is how "what about the
   second option?" becomes a real search. Small talk skips the search.
3. The query is embedded (OpenAI) and searched in memory (Chroma) over the file cards, together with a
   keyword search over paths and symbol names. The best files are fetched at the indexed commit and the
   most relevant parts are picked with the chunker.
4. The model answers from those excerpts and cites files and line numbers. Citations are checked against
   the index; each valid one becomes a GitHub link pinned to the commit.

## Files
    app.py            the Streamlit screen
    engine.py         search, the tool call, answers, access limits (standard library only)
    chunker.py        splits files into pieces with exact line numbers (same file as in the PET indexer)
    test_engine.py    tests with mock OpenAI and GitHub servers: python test_engine.py
    requirements.txt  streamlit, chromadb

## Deploy
1. Create a new GitHub repo (for example `pet-code-guide`) and add these files. Do not add real secrets.
2. Go to share.streamlit.io > Create app. Pick the repo, branch `main`, main file `app.py`.
   Under Advanced settings choose Python 3.12 and paste your secrets (see `.streamlit/secrets.toml.example`).
3. Secrets: `OPENAI_API_KEY` (a dedicated OpenAI project with a monthly spend limit) and `DEV_PASSWORDS`.
4. Open the app and ask a question. The footer shows the index commit, file count and search backend.
   If it says `built-in` instead of `chroma`, Chroma could not start on the host; search still works.

## Access rules
- 3 free questions per browser session.
- A contributor password unlocks more. Put one or several in `DEV_PASSWORDS`, comma separated; delete one to revoke it.
  Five wrong guesses lock the box for that session.
- Daily ceilings across all visitors (defaults: 150 free, 400 with a password) reset at midnight UTC.
  They are kept in the running app, so they reset if the app restarts or sleeps. The OpenAI spend limit is the hard stop.
- Questions are limited to 600 characters; a question that fails is not counted.

## Settings (all optional, in Secrets)
`SOURCE_REPO`, `SOURCE_BRANCH`, `CHAT_MODEL`, `FREE_QUESTIONS`, `DAILY_FREE_CAP`, `DAILY_PASSWORD_CAP`.

## Privacy
Questions and the retrieved code excerpts are sent to OpenAI to produce answers. The code is public.
Do not paste secrets into the chat.
