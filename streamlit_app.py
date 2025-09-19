
import streamlit as st
import requests

BASE = st.secrets.get("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(page_title="KG-Guided Personality Demo", page_icon="🧭", layout="centered")

st.title("🧭 KG‑Guided Personality Demo")
st.caption("FastAPI + Streamlit — graph‑guided question flow with adaptive beliefs")

with st.expander("Settings", expanded=False):
    api_base = st.text_input("FastAPI base URL", value=BASE, help="Where your FastAPI app is running")
    if api_base != BASE:
        st.session_state["api_base"] = api_base
    st.write("Tip: Start your API with `uvicorn app:app --reload`")

API = st.session_state.get("api_base", BASE)

st.markdown("---")

# Session creation / reuse
if "session_id" not in st.session_state:
    st.session_state.session_id = None

col1, col2 = st.columns([3,1])
with col1:
    user_id = st.text_input("User ID", value="demo_user")
with col2:
    if st.button("Start / Reset Session", use_container_width=True):
        try:
            r = requests.post(f"{API}/session", json={"user_id": user_id}, timeout=10)
            r.raise_for_status()
            st.session_state.session_id = r.json()["session_id"]
            st.success(f"Session created: {st.session_state.session_id[:8]}…")
        except Exception as e:
            st.error(f"Failed to start session: {e}")

if not st.session_state.session_id:
    st.info("Create a session to begin.")
    st.stop()

st.markdown("### 1) Ask the Next Question")
q_area = st.empty()

def fetch_next_question():
    try:
        r = requests.get(f"{API}/next_question", params={"session_id": st.session_state.session_id}, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as he:
        if he.response is not None and he.response.status_code == 400:
            return {"done": True}
        raise
    except Exception as e:
        st.error(f"Error getting next question: {e}")
        return None

if "pending_q" not in st.session_state:
    st.session_state.pending_q = fetch_next_question()

q = st.session_state.pending_q

if q is None:
    st.stop()

if q.get("done"):
    st.success("No more questions. See your summary below.")
else:
    st.subheader(f"Facet: {q['facet']}")
    st.write(q["text"])

    # Likert buttons
    cols = st.columns(5)
    choices = [1,2,3,4,5]
    clicked = None
    for i, c in enumerate(choices):
        with cols[i]:
            if st.button(str(c), use_container_width=True):
                clicked = c

    if clicked is not None:
        try:
            payload = {
                "session_id": st.session_state.session_id,
                "question_id": q["question_id"],
                "likert_1_to_5": clicked
            }
            r = requests.post(f"{API}/answer", json=payload, timeout=10)
            r.raise_for_status()
            resp = r.json()
            st.success(f"Recorded. New '{resp['facet']}' θ≈{resp['new_theta_mean']}  (var={resp['new_theta_var']})")
            # fetch next
            st.session_state.pending_q = fetch_next_question()
            st.rerun()
        except Exception as e:
            st.error(f"Failed to submit answer: {e}")

st.markdown("---")
st.markdown("### 2) Summary")

try:
    s = requests.get(f"{API}/summary", params={"session_id": st.session_state.session_id}, timeout=10).json()
    cols = st.columns(len(s["facets"]) or 1)
    for i, (facet, stats) in enumerate(s["facets"].items()):
        with cols[i % len(cols)]:
            st.metric(label=f"**{facet}** — mean θ", value=stats["mean"])
            st.caption(f"α={stats['alpha']}  β={stats['beta']}  var={stats['variance']}")
    st.write(f"Asked questions: {', '.join(s['asked']) if s['asked'] else '—'}")
except Exception as e:
    st.error(f"Failed to load summary: {e}")
