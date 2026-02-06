import streamlit as st
import os
from crewai import Agent, Task, Crew, LLM
from serpapi import GoogleSearch

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(page_title="AI News Analyst", layout="centered")
st.title("📰 AI-Powered Daily News Analyst")
st.write("Built with CrewAI + Groq + SerpAPI")

# ----------------------------
# Load API Keys (Streamlit Secrets)
# ----------------------------
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
os.environ["SERPAPI_API_KEY"] = st.secrets["SERPAPI_API_KEY"]

# ----------------------------
# LLM Setup
# ----------------------------
llm = LLM(
    model="llama-3.3-70b-versatile",
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1"
)

# ----------------------------
# Fetch News Function
# ----------------------------
def fetch_latest_news(query: str):
    params = {
        "engine": "google",
        "q": query,
        "tbm": "nws",
        "num": 5,
        "api_key": os.environ["SERPAPI_API_KEY"],
    }

    search = GoogleSearch(params)
    results = search.get_dict()

    articles = []
    for r in results.get("news_results", [])[:3]:
        articles.append(f"- {r['title']} ({r['link']})")

    return "\n".join(articles)

# ----------------------------
# User Input
# ----------------------------
query = st.text_input(
    "Enter a topic to get latest news",
    value="OpenAI latest updates"
)

if st.button("Generate Daily News Report 🚀"):
    with st.spinner("Fetching news and analyzing with AI agents..."):
        news_links = fetch_latest_news(query)

        if not news_links:
            st.error("No news articles found.")
            st.stop()

        # ----------------------------
        # Agents
        # ----------------------------
        news_analyst = Agent(
            role="News Analyst Agent",
            goal="Summarize each news article in one clear factual line",
            backstory="You summarize only what the title suggests. No assumptions.",
            llm=llm,
            verbose=False
        )

        verifier_agent = Agent(
            role="Verification Agent",
            goal="Verify that summaries are accurate and not hallucinated",
            backstory="Ensure summaries stay grounded in titles.",
            llm=llm,
            verbose=False
        )

        news_writer = Agent(
            role="Daily News Writer",
            goal="Write a short newsletter-style report",
            backstory="You write a clean professional daily digest.",
            llm=llm,
            verbose=False
        )

        # ----------------------------
        # Tasks
        # ----------------------------
        summarize_task = Task(
            description=f"""
These are the latest news articles:

{news_links}

Write a 1-line factual summary for each article.
""",
            expected_output="3 bullet summaries",
            agent=news_analyst
        )

        verify_task = Task(
            description="""
Verify the summaries for factual correctness.
Remove hallucinations.
""",
            expected_output="Verified summaries",
            agent=verifier_agent
        )

        write_report_task = Task(
            description="""
Create a newsletter-style daily report:

- Headline
- 3 key updates
- Closing line
""",
            expected_output="Daily news digest",
            agent=news_writer
        )

        # ----------------------------
        # Crew
        # ----------------------------
        crew = Crew(
            agents=[news_analyst, verifier_agent, news_writer],
            tasks=[summarize_task, verify_task, write_report_task],
            verbose=False
        )

        final_result = crew.kickoff()

    # ----------------------------
    # Output
    # ----------------------------
    st.subheader("🗞️ Daily News Report")
    st.write(final_result)
