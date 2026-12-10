"""PET code guide: a Streamlit chat app that points developers to the right files in the PET repository.

Secrets (Streamlit Community Cloud > app settings > Secrets), see .streamlit/secrets.toml.example.
"""
import os

import streamlit as st

import engine

st.set_page_config(page_title="PET code guide", page_icon="🧭", layout="centered")


def load_config():
    m = dict(os.environ)
    try:
        m.update({k: v for k, v in st.secrets.items() if not isinstance(v, dict)})
    except Exception:                      # no secrets file when running locally without one
        pass
    return engine.Config.from_mapping(m)


cfg = load_config()


@st.cache_resource(ttl=600, show_spinner="Loading the code index...")
def get_index():
    return engine.Index.load(cfg)          # refreshed every 10 minutes, so new commits appear without a redeploy


@st.cache_resource
def get_shared():
    return engine.Shared()


EXAMPLES = ["Where is the ATAK plugin entry point?",
            "How does the gateway write evidence hashes to the contract?",
            "How do I set up a TAK server on Windows?"]

ss = st.session_state
gate = engine.Gate(cfg, get_shared())
engine.Gate.init(ss)
ss.setdefault("messages", [])

st.title("PET code guide")
st.caption("Ask where things are in the PET (LinguaLinkLedger) repository. Answers point to the files to open.")

# ---- sidebar: access ----
with st.sidebar:
    st.subheader("Access")
    if ss["unlocked"]:
        st.success("Contributor access: unlimited questions (daily limit applies).")
    else:
        left = gate.free_left(ss)
        st.write(f"**{left}** free question{'s' if left != 1 else ''} left")
        if gate.locked_out(ss):
            st.error("Too many wrong attempts in this session. Reload the page to try again.")
        else:
            with st.form("unlock", clear_on_submit=True):
                pw = st.text_input("Contributor password", type="password")
                go = st.form_submit_button("Unlock")
            if go:
                if gate.try_password(ss, pw):
                    st.rerun()
                else:
                    st.error("That password is not right.")
        st.caption("Working on PET or want to contribute? Contact the maintainers for the password.")
    if st.button("Clear conversation"):
        ss["messages"] = []
        st.rerun()

# ---- load the index ----
try:
    index = get_index()
except engine.ServiceError as e:
    st.error(e.user_message)
    st.stop()
bot = engine.Bot(cfg, index)

# ---- conversation so far ----
for m in ss["messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            st.caption("Files: " + " · ".join(f"[`{p}`]({u})" for p, u in m["sources"]))

question = st.chat_input("Ask about the PET codebase...")
if not ss["messages"] and not question:
    st.write("Try one of these:")
    for i, ex in enumerate(EXAMPLES):
        if st.button(ex, key=f"ex{i}"):
            question = ex

if question:
    with st.chat_message("user"):
        st.markdown(question)
    allowed, msg = gate.check(ss, question)
    if not allowed:
        st.warning(msg)
    else:
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the code..."):
                    ans = bot.answer(question.strip(), ss["messages"])
            except engine.ServiceError as e:
                st.error(e.user_message)
            else:
                gate.record(ss)
                st.markdown(ans.text)
                if ans.sources:
                    st.caption("Files: " + " · ".join(f"[`{p}`]({u})" for p, u in ans.sources))
                ss["messages"] += [{"role": "user", "content": question.strip()},
                                   {"role": "assistant", "content": ans.text, "sources": ans.sources}]
                if not ss["unlocked"]:
                    st.caption(f"{gate.free_left(ss)} free question(s) left.")

st.divider()
st.caption(f"Index: {len(index.files)} files at commit `{index.commit[:7]}` · search: {index.vectors.backend} · "
           f"answers can be wrong, check the linked files.")
