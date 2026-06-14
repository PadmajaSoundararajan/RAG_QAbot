
import os
import uuid
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# LangGraph and Langchain imports
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from config import config

load_dotenv()

# --- Streamlit UI Setup (Must be the first Streamlit command) ---
st.set_page_config(page_title="Academic QA", layout="centered")

# --- Configuration and Initialization ---

# Validate GROQ_API_KEY is present and non-empty
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.error(
        "GROQ_API_KEY is not set. Please add it to your .env file and restart the app."
    )
    st.stop()


# Initialize embeddings model — cached so it only loads once per session
@st.cache_resource
def get_embeddings_model():
    """Caches the HuggingFaceEmbeddings model."""
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)


# Initialize Chroma vector store — cached so it only loads once per session
@st.cache_resource
def get_vector_store():
    """Caches the Chroma vector store."""
    embed_func = get_embeddings_model()
    try:
        return Chroma(
            persist_directory=config.CHROMA_PERSIST_DIRECTORY,
            embedding_function=embed_func,
        )
    except Exception as e:
        st.error(
            f"Error loading ChromaDB. Make sure '{config.CHROMA_PERSIST_DIRECTORY}' "
            f"exists and is populated by running `ingest.py` first. Error: {e}"
        )
        st.stop()


# Initialize the ChatGroq model — cached so it only loads once per session
@st.cache_resource
def get_chat_model():
    """Caches the ChatGroq model."""
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.0,  # Lower temperature for more consistent answers
        max_tokens=400,
    )


# Build and compile the LangGraph workflow — cached so it only compiles once
@st.cache_resource
def get_langgraph_app():
    """Caches and compiles the LangGraph workflow."""
    workflow = StateGraph(state_schema=MessagesState)
    workflow.add_node("model", call_model)
    workflow.add_edge(START, "model")

    # Add simple in-memory checkpointer for conversation history
    memory = MemorySaver()
    compiled_app = workflow.compile(checkpointer=memory)
    return compiled_app


# Define the LangGraph node function
def call_model(state: MessagesState):
    """
    This function defines the 'model' node in the LangGraph workflow.
    It takes the current state (conversation messages) and invokes the LLM.
    """
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Each user message will include retrieved context followed by the actual question. "
        "Use the provided context to answer the question accurately. "
        "If the answer is not in the context, say that you don't know. "
        "Keep answers concise — three sentences maximum."
    )
    # Prepend the system message to the current conversation history
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    llm = get_chat_model()
    response = llm.invoke(messages)
    return {"messages": response}


# Load cached resources
vectordb = get_vector_store()
langgraph_app = get_langgraph_app()

# --- Streamlit UI Setup ---

st.title("💬 Academic QA")

# Initialize session state for messages and thread ID
if "messages" not in st.session_state:
    st.session_state.messages = []  # Stores all messages for display
if "thread_id" not in st.session_state:
    # Generate a unique thread ID per browser session for isolated conversation history
    st.session_state.thread_id = str(uuid.uuid4())

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Chat Input and Logic ---

if prompt := st.chat_input("Ask any question..."):
    # Add user message to chat history and display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # 1. Retrieve context for the current user question
                docs = vectordb.similarity_search_with_score(prompt, k=3)
                _docs = pd.DataFrame(
                    [
                        (
                            prompt,
                            doc[0].page_content,
                            doc[0].metadata.get("source"),
                            doc[0].metadata.get("page"),
                            doc[1],
                        )
                        for doc in docs
                    ],
                    columns=["query", "paragraph", "document", "page_number", "relevant_score"],
                )
                current_context = "\n\n".join(_docs["paragraph"])

                # 2. Construct the HumanMessage for the current turn, including context
                # This message will be appended to the existing conversation history by LangGraph
                current_turn_message = HumanMessage(
                    content=f"Context: {current_context}\n\nQuestion: {prompt}"
                )

                # 3. Invoke the LangGraph app with the new message and the session-unique thread_id
                # LangGraph's checkpointer handles loading previous state and appending this message.
                run_config = {"configurable": {"thread_id": st.session_state.thread_id}}
                result = langgraph_app.invoke(
                    {"messages": [current_turn_message]},
                    config=run_config,
                )

                # Get the AI's response (the last AIMessage in the result)
                ai_response = result["messages"][-1].content

                # Extract source document and page numbers
                source_document = (
                    _docs["document"][0]
                    if not _docs.empty and "document" in _docs.columns
                    else "N/A"
                )
                # Get unique top 3 page numbers and convert to string
                top_three_page_numbers = (
                    _docs["page_number"].drop_duplicates().head(3).astype(str).tolist()
                )
                page_numbers_str = (
                    ", ".join(top_three_page_numbers) if top_three_page_numbers else "N/A"
                )

                # Format the final response with Markdown for better display
                final_response = (
                    f"{ai_response}\n\n"
                    f"**Source Document**: {source_document}\n"
                    f"**Reference Page Numbers**: {page_numbers_str}"
                )

                st.markdown(final_response)

                # Add AI response to chat history
                st.session_state.messages.append(
                    {"role": "assistant", "content": final_response}
                )

            except Exception as e:
                st.error(f"An error occurred while processing your request: {e}")
                st.session_state.messages.append(
                    {"role": "assistant", "content": "I encountered an error. Please try again."}
                )

# To run this Streamlit app:
# 1. Ensure you have a `.env` file with your GROQ_API_KEY set.
# 2. Run ingest.py first to build the vector store: `uv run ingest.py`
# 3. Launch the app: `uv run streamlit run app.py`
