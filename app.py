"""
AI Based Startup Idea Validator with Market Analysis Assistance
Agents: Idea Extractor -> Web Search Agent (Tavily) -> Validation Analyst
Orchestrator runs them in order.
"""
import json
import re

import requests
import streamlit as st
from google import genai

st.set_page_config(page_title="Startup Idea Validator", page_icon="🚀", layout="wide")

GEMINI_KEY = st.secrets.get("GEMINI_API_KEY", "")
TAVILY_KEY = st.secrets.get("TAVILY_API_KEY", "")
MODEL = st.secrets.get("GEMINI_MODEL", "gemini-2.5-flash")


def call_llm(prompt: str, as_json: bool = False) -> str:
    client = genai.Client(api_key=GEMINI_KEY)
    config = {"response_mime_type": "application/json"} if as_json else None
    resp = client.models.generate_content(model=MODEL, contents=prompt, config=config)
    return resp.text


def parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    return json.loads(text)


# ---------------- Agent 1: Idea Extractor ----------------
def idea_extractor_agent(idea: str) -> dict:
    prompt = f"""Extract structured information from this startup idea.
Return ONLY JSON with keys:
problem, target_customer, solution, industry, business_model,
keywords (list of 5 short search keywords).

Startup idea: {idea}"""
    return parse_json(call_llm(prompt, as_json=True))


# ---------------- Agent 2: Web Search Agent ----------------
def tavily_search(query: str, max_results: int = 5) -> dict:
    r = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {TAVILY_KEY}"},
        json={"query": query, "max_results": max_results, "include_answer": True},
        timeout=40,
    )
    r.raise_for_status()
    return r.json()


def web_search_agent(info: dict) -> dict:
    industry = info.get("industry", "")
    kw = " ".join(info.get("keywords", [])[:3])
    queries = {
        "competitors": f"top competitors startups {kw} {industry}",
        "market_size": f"{industry} market size growth rate 2026",
        "trends": f"{industry} industry trends challenges {kw}",
    }
    return {name: tavily_search(q) for name, q in queries.items()}


# ---------------- Agent 3: Validation Analyst ----------------
def analyst_agent(idea: str, info: dict, research: dict) -> dict:
    digest = {}
    for name, res in research.items():
        digest[name] = {
            "summary": res.get("answer"),
            "sources": [
                {"title": x["title"], "snippet": x["content"][:400], "url": x["url"]}
                for x in res.get("results", [])
            ],
        }
    prompt = f"""You are a startup validation analyst. Using the idea details and
the live web research below, produce an honest validation report.
Return ONLY JSON with keys:
score (integer 0-100),
verdict (one of "Go", "Pivot", "No-Go"),
summary (2-3 sentences),
competitors (list of objects: name, what_they_do, weakness),
market (object: size, growth, trends - strings),
swot (object with lists: strengths, weaknesses, opportunities, threats),
risks (list of strings),
next_steps (list of 5 strings).
Only use facts present in the research; say "not found" if missing.

IDEA: {idea}
STRUCTURED: {json.dumps(info)}
RESEARCH: {json.dumps(digest)}"""
    return parse_json(call_llm(prompt, as_json=True))


# ---------------- Orchestrator ----------------
def orchestrator(idea: str, status):
    status.write("🧠 Agent 1: Extracting idea details...")
    info = idea_extractor_agent(idea)
    status.write("🔎 Agent 2: Searching web for competitors & market data...")
    research = web_search_agent(info)
    status.write("📊 Agent 3: Analysing and scoring...")
    report = analyst_agent(idea, info, research)
    return info, research, report


# ---------------- UI ----------------
st.title("🚀 AI Based Startup Idea Validator")
st.caption("With Market Analysis Assistance | Multi-agent: Extractor → Web Search → Analyst")

if not GEMINI_KEY or not TAVILY_KEY:
    st.error("API keys missing. Add GEMINI_API_KEY and TAVILY_API_KEY in Secrets.")
    st.stop()

idea = st.text_area(
    "Describe your startup idea",
    height=140,
    placeholder="e.g. An AI-powered meal planning app for gym-goers in India...",
)

if st.button("Validate Idea", type="primary") and idea.strip():
    try:
        with st.status("Running agents...", expanded=True) as status:
            info, research, report = orchestrator(idea, status)
            status.update(label="Done!", state="complete")
    except Exception as e:
        st.error(f"Something failed: {e}")
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("Validation Score", f"{report.get('score', '-')}/100")
    c2.metric("Verdict", report.get("verdict", "-"))
    c3.metric("Industry", info.get("industry", "-"))
    st.info(report.get("summary", ""))

    t1, t2, t3, t4, t5 = st.tabs(
        ["Extracted Idea", "Competitors", "Market", "SWOT & Risks", "Sources"]
    )
    with t1:
        st.json(info)
    with t2:
        for c in report.get("competitors", []):
            st.markdown(
                f"**{c.get('name')}** - {c.get('what_they_do')}  \n"
                f"*Weakness:* {c.get('weakness')}"
            )
    with t3:
        m = report.get("market", {})
        st.write("**Size:**", m.get("size"))
        st.write("**Growth:**", m.get("growth"))
        st.write("**Trends:**", m.get("trends"))
    with t4:
        swot = report.get("swot", {})
        cols = st.columns(4)
        for col, key in zip(cols, ["strengths", "weaknesses", "opportunities", "threats"]):
            col.subheader(key.title())
            for item in swot.get(key, []):
                col.write(f"- {item}")
        st.subheader("Risks")
        for r in report.get("risks", []):
            st.write(f"- {r}")
        st.subheader("Next Steps")
        for i, s in enumerate(report.get("next_steps", []), 1):
            st.write(f"{i}. {s}")
    with t5:
        for name, res in research.items():
            st.subheader(name.replace("_", " ").title())
            for x in res.get("results", []):
                st.markdown(f"- [{x['title']}]({x['url']})")
