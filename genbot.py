import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models import ChatOllama

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Answer clearly and concisely."),
        ("human", "{question}")
    ]
)

def generate_response(question, model_name, temperature):
    llm = ChatOllama(
        model=model_name,
        temperature=temperature
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"question": question})

st.set_page_config(page_title="Fixity GenAI bot at Megha ")
st.title("Local GenAI Q&A Chatbot")

st.sidebar.header("Model Settings")

model_name = st.sidebar.selectbox(
    "Select Model",
    ["mistral", "llama3", "gemma"]
)

temperature = st.sidebar.slider(
    "Temperature",
    0.0,
    1.0,
    0.7
)

user_input = st.text_input("Enter your question")

if user_input:
    st.subheader("Response")
    st.write(generate_response(user_input, model_name, temperature))
else:
    st.info("Enter a question to continue.")
