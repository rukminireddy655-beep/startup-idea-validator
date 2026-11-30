"""
AI Based Startup Idea Validator with Market Analysis Assistance

Agents:
1. Idea Extractor
2. Web Search Agent (Tavily)
3. Validation Analyst

Orchestrator runs all agents in sequence.
"""

import json
import re
import time

import requests
import streamlit as st
from google import genai


# ---------------- APP CONFIGURATION ----------------

st.set_page_config(
    page_title="Startup Idea Validator",
    page_icon="🚀",
    layout="wide"
)


# ---------------- API CONFIGURATION ----------------

GEMINI_KEY = st.secrets.get("GEMINI_API_KEY", "")
TAVILY_KEY = st.secrets.get("TAVILY_API_KEY", "")

MODEL = st.secrets.get(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

FALLBACK_MODELS = [
    MODEL,
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite"
]


# ---------------- GEMINI CLIENT ----------------

def call_llm(prompt: str, as_json: bool = False) -> str:

    client = genai.Client(api_key=GEMINI_KEY)

    config = (
        {"response_mime_type": "application/json"}
        if as_json else None
    )

    tried_models = set()
    errors = []

    for model in FALLBACK_MODELS:

        if model in tried_models:
            continue

        tried_models.add(model)

        for attempt in range(2):

            try:

                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config
                )

                if not response.text:
                    raise Exception("Gemini returned an empty response.")

                return response.text

            except Exception as e:

                error = str(e)
                error_lower = error.lower()

                temporary_errors = [
                    "503",
                    "unavailable",
                    "high demand",
                    "429",
                    "resource_exhausted",
                    "500",
                    "internal",
                    "404",
                    "not_found",
                    "model"
                ]

                if any(x in error_lower for x in temporary_errors):

                    errors.append(
                        f"{model}: {error}"
                    )

                    if attempt == 0:
                        time.sleep(2)
                        continue

                    break

                raise

    raise Exception(
        "All Gemini models failed. Please try again later.\n"
        + "\n".join(errors)
    )


# ---------------- JSON PARSER ----------------

def parse_json(text: str) -> dict:

    text = text.strip()

    text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text,
        flags=re.IGNORECASE
    ).strip()

    try:
        return json.loads(text)

    except json.JSONDecodeError:

        start = text.find("{")
        end = text.rfind("}")

        if start != -1 and end != -1:
            return json.loads(text[start:end + 1])

        raise Exception("Invalid JSON response from Gemini.")


# ---------------- AGENT 1: IDEA EXTRACTOR ----------------

def idea_extractor_agent(idea: str) -> dict:

    prompt = f"""
    Extract structured information from this startup idea.

    Return ONLY valid JSON with these keys:

    problem,
    target_customer,
    solution,
    industry,
    business_model,
    keywords (list of 5 short search keywords).

    Startup idea:
    {idea}
    """

    response = call_llm(
        prompt,
        as_json=True
    )

    return parse_json(response)


# ---------------- AGENT 2: TAVILY WEB SEARCH ----------------

def tavily_search(query: str, max_results: int = 5) -> dict:

    response = requests.post(
        "https://api.tavily.com/search",

        headers={
            "Authorization": f"Bearer {TAVILY_KEY}"
        },

        json={
            "query": query,
            "max_results": max_results,
            "include_answer": True
        },

        timeout=40
    )

    response.raise_for_status()

    return response.json()


# ---------------- WEB SEARCH AGENT ----------------

def web_search_agent(info: dict) -> dict:

    industry = info.get("industry", "")

    keywords = " ".join(
        info.get("keywords", [])[:3]
    )

    queries = {

        "competitors":
        f"top competitors startups {keywords} {industry}",

        "market_size":
        f"{industry} market size and growth rate 2026",

        "trends":
        f"{industry} industry trends challenges {keywords}"

    }

    research = {}

    for name, query in queries.items():

        research[name] = tavily_search(query)

    return research


# ---------------- AGENT 3: VALIDATION ANALYST ----------------

def analyst_agent(
    idea: str,
    info: dict,
    research: dict
) -> dict:

    digest = {}

    for name, result in research.items():

        digest[name] = {

            "summary": result.get("answer"),

            "sources": [

                {
                    "title": item.get("title", ""),
                    "snippet": item.get("content", "")[:400],
                    "url": item.get("url", "")
                }

                for item in result.get("results", [])

            ]
        }

    prompt = f"""
    You are an expert startup validation analyst.

    Analyze the startup idea using the extracted information
    and live web research.

    Return ONLY valid JSON with these keys:

    score (integer from 0 to 100),

    verdict (one of Go, Pivot, No-Go),

    summary (2-3 sentences),

    competitors (
        list of objects:
        name,
        what_they_do,
        weakness
    ),

    market (
        size,
        growth,
        trends
    ),

    swot (
        strengths (list),
        weaknesses (list),
        opportunities (list),
        threats (list)
    ),

    risks (list of strings),

    next_steps (list of 5 strings).

    IMPORTANT:
    - Give an honest validation.
    - Use available research facts.
    - Do not invent market statistics.
    - If information is missing, write "not found".
    - Do not present assumptions as verified facts.

    STARTUP IDEA:
    {idea}

    STRUCTURED INFORMATION:
    {json.dumps(info)}

    WEB RESEARCH:
    {json.dumps(digest)}
    """

    response = call_llm(
        prompt,
        as_json=True
    )

    return parse_json(response)


# ---------------- ORCHESTRATOR ----------------

def orchestrator(idea: str, status):

    status.write(
        "🧠 Agent 1: Extracting startup idea details..."
    )

    info = idea_extractor_agent(idea)

    status.write(
        "🔎 Agent 2: Searching competitors and market data..."
    )

    research = web_search_agent(info)

    status.write(
        "📊 Agent 3: Analysing and validating startup idea..."
    )

    report = analyst_agent(
        idea,
        info,
        research
    )

    return info, research, report


# ---------------- USER INTERFACE ----------------

st.title(
    "🚀 AI Based Startup Idea Validator"
)

st.caption(
    "Market Analysis Assistance | "
    "Multi-Agent AI System: "
    "Idea Extractor → Web Search → Validation Analyst"
)


# ---------------- API KEY CHECK ----------------

if not GEMINI_KEY or not TAVILY_KEY:

    st.error(
        "API keys missing. "
        "Please add GEMINI_API_KEY and "
        "TAVILY_API_KEY in Streamlit Secrets."
    )

    st.stop()


# ---------------- STARTUP IDEA INPUT ----------------

idea = st.text_area(

    "Describe your startup idea",

    height=140,

    placeholder=(
        "Example: An AI-powered meal planning "
        "application for college students..."
    )
)


# ---------------- VALIDATE BUTTON ----------------

if st.button(
    "Validate Idea",
    type="primary"
):

    if not idea.strip():

        st.warning(
            "Please enter a startup idea first."
        )

    else:

        try:

            with st.status(
                "Running AI Agents...",
                expanded=True
            ) as status:

                info, research, report = orchestrator(
                    idea,
                    status
                )

                status.update(
                    label="Validation Completed!",
                    state="complete"
                )

        except Exception as e:

            st.error(
                f"Something failed: {e}"
            )

            st.stop()


        # ---------------- RESULTS ----------------

        st.success(
            "Startup idea analysis completed successfully!"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Validation Score",
            f"{report.get('score', '-')}/100"
        )

        c2.metric(
            "Verdict",
            report.get("verdict", "-")
        )

        c3.metric(
            "Industry",
            info.get("industry", "-")
        )

        st.info(
            report.get("summary", "")
        )


        # ---------------- RESULT TABS ----------------

        t1, t2, t3, t4, t5 = st.tabs(

            [
                "Extracted Idea",
                "Competitors",
                "Market Analysis",
                "SWOT & Risks",
                "Sources"
            ]

        )


        # ---------------- TAB 1 ----------------

        with t1:

            st.subheader(
                "Extracted Startup Information"
            )

            st.json(info)


        # ---------------- TAB 2 ----------------

        with t2:

            st.subheader(
                "Competitor Analysis"
            )

            for competitor in report.get(
                "competitors", []
            ):

                st.markdown(
                    f"### {competitor.get('name', 'Unknown')}"
                )

                st.write(
                    competitor.get("what_they_do", "")
                )

                st.write(
                    "**Weakness:**",
                    competitor.get("weakness", "")
                )


        # ---------------- TAB 3 ----------------

        with t3:

            st.subheader(
                "Market Analysis"
            )

            market = report.get(
                "market", {}
            )

            st.write(
                "**Market Size:**",
                market.get("size", "Not found")
            )

            st.write(
                "**Market Growth:**",
                market.get("growth", "Not found")
            )

            st.write(
                "**Industry Trends:**",
                market.get("trends", "Not found")
            )


        # ---------------- TAB 4 ----------------

        with t4:

            st.subheader(
                "SWOT Analysis"
            )

            swot = report.get(
                "swot", {}
            )

            cols = st.columns(4)

            categories = [
                "strengths",
                "weaknesses",
                "opportunities",
                "threats"
            ]

            for col, category in zip(
                cols,
                categories
            ):

                col.subheader(
                    category.title()
                )

                for item in swot.get(
                    category, []
                ):

                    col.write(
                        f"- {item}"
                    )


            st.subheader(
                "Risks"
            )

            for risk in report.get(
                "risks", []
            ):

                st.write(
                    f"- {risk}"
                )


            st.subheader(
                "Recommended Next Steps"
            )

            for i, step in enumerate(
                report.get("next_steps", []),
                1
            ):

                st.write(
                    f"{i}. {step}"
                )


        # ---------------- TAB 5 ----------------

        with t5:

            st.subheader(
                "Web Research Sources"
            )

            for name, result in research.items():

                st.markdown(
                    f"### {name.replace('_', ' ').title()}"
                )

                for item in result.get(
                    "results", []
                ):

                    title = item.get(
                        "title", "Source"
                    )

                    url = item.get(
                        "url", ""
                    )

                    if url.startswith(
                        ("https://", "http://")
                    ):

                        st.markdown(
                            f"- [{title}]({url})"
                        )

                    else:

                        st.write(title)


        # ---------------- FOOTER ----------------

        st.divider()

        st.caption(
            "AI Based Startup Idea Validator | "
            "Powered by Gemini AI and Tavily Search"
        )
