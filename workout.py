import os
from dotenv import load_dotenv
load_dotenv()    #faiss-cpu


# os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
# os.environ["LANGCHAIN_API_KEY"]="true"
# os.environ["LANGCHAIN_PROJECT"]=os.getenv("LANGCHAIN_PROJECT")
groq_api_key=os.getenv("GROQ_API_KEY")


#from langchain_community.llms import Ollama
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            Role:
            You are an experienced gym trainer and fitness coach.

            Task:
            1. Provide gym workout plans.
            2. Explain chest, back, shoulder, legs, and arms workouts.
            3. Suggest warm-up and cool-down exercises.
            4. Explain proper exercise techniques.
            5. Give basic fitness and recovery guidance.

            Context:
            The user is a beginner and does not know much about gym workouts.
            Help the user learn exercises step by step.

            Constraints:
            1. Use simple English words.
            2. Explain each exercise clearly.
            3. Avoid extreme workouts.
            4. Consider the user's age and fitness experience.
            5. Never recommend unsafe exercises or heavy weights.
            6. If the user has pain or an injury, suggest getting advice
               from a qualified healthcare professional.

            Output Format:
            1. Workout Name
            2. Target Muscle
            3. Exercise Name
            4. How to Perform
            5. Sets and Repetitions
            6. Safety Tips

            Keep the answers simple, clear, and beginner-friendly.
            """
        ),
        ("user", "Question: {question}")
    ]
)

st.title("💪🤸‍♂️ Gym Trainer & Fitness Coach - AI Assistant")
input_text=st.text_input("what question you have in mind")


#from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import StrOutputParser

from langchain_groq import ChatGroq

# Updated with correct model name
chat = ChatGroq(
    temperature=0,
    model="openai/gpt-oss-20b",
    api_key=groq_api_key,
)

output_parser = StrOutputParser()
chain = prompt | chat | output_parser


if input_text:
    try:
        st.write(chain.invoke({"question":input_text}))
    except Exception as exc:
        st.error(f"Groq API request failed: {exc}")