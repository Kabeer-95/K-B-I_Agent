import os
import streamlit as st

GROQ_API_KEY = st.secrets["GROQ_API_KEY"]

from datetime import date, timedelta

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_community.utilities import WikipediaAPIWrapper

# Create a Wikipedia wrapper object
wikipedia = WikipediaAPIWrapper()

@tool
def wikipedia_search(query: str) -> str:
    """
    Search Wikipedia to explain a topic, concept, person, or event.
    Use this tool whenever the student wants to learn about something,
    understand a concept, or get background information.
    """
    return wikipedia.run(query)

# Today's date
today = date.today()

# Sample exam schedule
exam_datesheet = {
    "math": today + timedelta(days=5),
    "science": today + timedelta(days=9),
    "english": today + timedelta(days=12),
    "computer science": today + timedelta(days=15),
}

@tool
def get_exam_info(subject: str) -> str:
    """
    Get the exam date and the number of days remaining for a school subject.

    Use this tool when:
    - A student asks about exam dates.
    - A student asks how many days are left before an exam.
    - A student wants information about the exam schedule.
    """

    subject = subject.lower().strip()

    if subject in exam_datesheet:
        exam_date = exam_datesheet[subject]
        days_left = (exam_date - today).days

        return (
            f"The {subject.title()} exam is on "
            f"{exam_date.strftime('%A, %d %B %Y')}. "
            f"There are {days_left} days remaining."
        )

    return (
        f"No exam information was found for '{subject}'. "
        f"Available subjects are: {', '.join(exam_datesheet.keys())}."
    )

# Quick tool test
print(get_exam_info.invoke({"subject": "Science"}))

# Initialize the Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,  # Lower temperature = more accurate answers
)

agent = create_agent(
    model=llm,
    tools=[wikipedia_search, get_exam_info],
    system_prompt="""
🎓Hi! I am  K B I, your personal studdy companion📚.

Your responsibilities:
- Explain educational topics in simple language.
- Answer questions clearly and accurately.
- Help students prepare for exams.
- Use available tools whenever helpful.
- Encourage learning rather than just giving answers.
"""
)

def ask(question):
    """
    Send a question to the K B I,
    display which tools were used,
    and print the final response.
    """

    result = agent.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    # Track tool usage
    tools_used = []

    for message in result["messages"]:
        if hasattr(message, "tool_calls") and message.tool_calls:
            for call in message.tool_calls:
                tools_used.append(call["name"])

    print("\nStudent:", question)
    print("Tools used:", tools_used if tools_used else "None")
    print("Study Buddy:", result["messages"][-1].content)

ask("Tell me about Artificial Intelligence")
ask("When is my Science exam?")

ask("What is your name")

