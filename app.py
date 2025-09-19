
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import math
import uuid
import random

# ------------------------------
# Domain Model
# ------------------------------

@dataclass
class Question:
    id: str
    base: str
    facet: str
    indicator: str
    difficulty: float   # toy IRT "b"
    discrimination: float  # toy IRT "a"
    direction: int      # +1 normal, -1 reverse keyed

# A tiny seeded "knowledge graph" (facets -> indicators -> questions via weights)
QUESTIONS: Dict[str, Question] = {
    "Q1": Question("Q1", "Do you enjoy lively social events?", "Sociability", "enjoys_large_gatherings", 0.2, 1.1, +1),
    "Q2": Question("Q2", "I prefer working in a quiet space rather than with a group.", "Sociability", "group_activity_preference", 0.4, 0.9, -1),
    "Q3": Question("Q3", "I like to plan my tasks and checklists in advance.", "Orderliness", "planning_and_checklists", 0.3, 1.0, +1),
    "Q4": Question("Q4", "I keep my workspace tidy even when I'm busy.", "Orderliness", "tidy_workspace", 0.6, 1.2, +1),
}

EDGE_W: Dict[Tuple[str, str], float] = {
    ("enjoys_large_gatherings","Q1"): 0.8,
    ("group_activity_preference","Q2"): 0.7,
    ("planning_and_checklists","Q3"): 0.75,
    ("tidy_workspace","Q4"): 0.65,
}

FACETS = ["Sociability","Orderliness"]

# ------------------------------
# Beliefs (Beta priors per facet)
# ------------------------------
class FacetBelief:
    def __init__(self, alpha: float = 1.0, beta: float = 1.0):
        self.alpha = alpha
        self.beta = beta
    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)
    @property
    def var(self) -> float:
        a, b = self.alpha, self.beta
        return (a*b)/(((a+b)**2) * (a+b+1))

def map_likert_to_prob(raw: int, direction: int) -> float:
    raw = max(1, min(5, raw))
    y = (raw - 1) / 4.0
    if direction == -1:
        y = 1.0 - y
    return y

def update_belief(belief: FacetBelief, y: float):
    belief.alpha += y
    belief.beta += (1.0 - y)

def variance_reduction(belief: FacetBelief, y: float) -> float:
    before = belief.var
    a, b = belief.alpha, belief.beta
    # simulate update
    a2 = a + y
    b2 = b + (1.0 - y)
    after = (a2*b2)/(((a2+b2)**2) * (a2+b2+1))
    return max(0.0, before - after)

def score_question(q: Question, theta_est: float, asked: set) -> float:
    if q.id in asked:
        return -1e9
    w = EDGE_W[(q.indicator, q.id)]
    return w * q.discrimination - abs(q.difficulty - theta_est)

def pick_target_facet(beliefs: Dict[str, FacetBelief]) -> str:
    return max(beliefs.keys(), key=lambda f: beliefs[f].var)

def pick_next_question(beliefs: Dict[str, FacetBelief], asked: set) -> Optional[Question]:
    target = pick_target_facet(beliefs)
    theta = beliefs[target].mean
    cand = [q for q in QUESTIONS.values() if q.facet == target and q.id not in asked]
    if not cand:
        cand = [q for q in QUESTIONS.values() if q.id not in asked]
    if not cand:
        return None
    scored = sorted(cand, key=lambda q: score_question(q, theta, asked), reverse=True)
    return scored[0]

def update_edge_weight(q: Question, gain: float, cap: float = 0.2):
    k = (q.indicator, q.id)
    delta = min(cap, 0.5 * gain)
    EDGE_W[k] = min(1.5, EDGE_W[k] + delta)

# ------------------------------
# Session state (in-memory)
# ------------------------------
class Session:
    def __init__(self, user_id: str):
        self.user_id = user_id
        self.asked = set()
        self.beliefs = {f: FacetBelief() for f in FACETS}
        self.log: List[Dict] = []

SESSIONS: Dict[str, Session] = {}

# ------------------------------
# API models
# ------------------------------
class NewSessionReq(BaseModel):
    user_id: str

class NewSessionResp(BaseModel):
    session_id: str

class NextQResp(BaseModel):
    question_id: str
    facet: str
    text: str
    # You can add tone/reading_level from context here

class AnswerReq(BaseModel):
    session_id: str
    question_id: str
    likert_1_to_5: int

class AnswerResp(BaseModel):
    facet: str
    mapped_score: float
    new_theta_mean: float
    new_theta_var: float

class SummaryResp(BaseModel):
    facets: Dict[str, Dict[str, float]]
    asked: List[str]

# ------------------------------
# FastAPI app
# ------------------------------
app = FastAPI(title="KG-Guided Personality App (Minimal)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/session", response_model=NewSessionResp)
def create_session(req: NewSessionReq):
    sid = str(uuid.uuid4())
    SESSIONS[sid] = Session(req.user_id)
    return NewSessionResp(session_id=sid)

@app.get("/next_question", response_model=NextQResp)
def next_question(session_id: str):
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(404, "Session not found")
    q = pick_next_question(sess.beliefs, sess.asked)
    if not q:
        raise HTTPException(400, "No more questions")
    return NextQResp(question_id=q.id, facet=q.facet, text=q.base)

@app.post("/answer", response_model=AnswerResp)
def submit_answer(ans: AnswerReq):
    sess = SESSIONS.get(ans.session_id)
    if not sess:
        raise HTTPException(404, "Session not found")
    q = QUESTIONS.get(ans.question_id)
    if not q:
        raise HTTPException(404, "Question not found")
    if q.id in sess.asked:
        raise HTTPException(400, "Question already answered")
    # map answer
    y = map_likert_to_prob(ans.likert_1_to_5, q.direction)
    gain = variance_reduction(sess.beliefs[q.facet], y)
    update_belief(sess.beliefs[q.facet], y)
    update_edge_weight(q, gain)
    sess.asked.add(q.id)
    sess.log.append({
        "question_id": q.id,
        "facet": q.facet,
        "text": q.base,
        "likert": ans.likert_1_to_5,
        "mapped_y": y,
        "variance_reduction": gain,
        "new_theta": sess.beliefs[q.facet].mean,
        "new_var": sess.beliefs[q.facet].var,
    })
    return AnswerResp(
        facet=q.facet,
        mapped_score=round(y, 3),
        new_theta_mean=round(sess.beliefs[q.facet].mean, 4),
        new_theta_var=round(sess.beliefs[q.facet].var, 6),
    )

@app.get("/summary", response_model=SummaryResp)
def summary(session_id: str):
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(404, "Session not found")
    facets = {f: {
        "alpha": round(sess.beliefs[f].alpha, 3),
        "beta": round(sess.beliefs[f].beta, 3),
        "mean": round(sess.beliefs[f].mean, 4),
        "variance": round(sess.beliefs[f].var, 6),
    } for f in FACETS}
    return SummaryResp(facets=facets, asked=list(sess.asked))

# Optional: a tiny health endpoint
@app.get("/health")
def health():
    return {"ok": True}
