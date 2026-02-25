import streamlit as st 
from rag import get_rag_pipeline

# Page config
st.set_page_config(page_title="RAG Chat Bot", layout="wide")

st.title("📚 RAG Chat Bot")
st.markdown("Querying Class 10 Social Studies (History) chapters.")

# Initialize RAG pipeline with caching
@st.cache_resource
def load_rag():
    return get_rag_pipeline()

# 2. Initialize Summarizer (Functional)
rag = load_rag()

user_question = st.text_input("Ask a question about the history chapters:")

if st.button("Get Answer"):
    if user_question:
        with st.spinner("Retrieving relevant information..."):
            results = rag.search(user_question, top_k=1)
        
        if results:
            st.subheader("Results:")
            for i, res in enumerate(results):
                with st.expander(f"Source {i+1} (Match Score: {res['score']:.2f})"):
                    st.write(res['content'])
                    st.caption(f"Metadata: {res['metadata']}")
        else:
            st.warning("No relevant information found.")
    else:
        st.error("Please enter a question.")

