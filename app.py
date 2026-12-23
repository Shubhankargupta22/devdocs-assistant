"""Step 4: the web page.

Usage: streamlit run app.py
"""
import streamlit as st

from answer import answer
from search import Searcher

st.set_page_config(page_title="DevDocs Assistant")
st.title("DevDocs Assistant")
st.caption("Answers Git questions from the Pro Git book, with page numbers.")

searcher = st.cache_resource(Searcher)()     # load the model only once

question = st.text_input("Your question", placeholder="How do I undo the last commit?")
if question.strip():
    with st.spinner("Searching the book..."):
        text, pages, chunks = answer(question, searcher)

    if text is None:
        st.warning("Ollama did not answer. Showing only the passages that were found.")
    else:
        st.markdown(text)
        if pages:
            st.info("Source: Pro Git, page " + ", ".join(map(str, pages)))

    st.subheader("Passages found")
    for n, chunk in enumerate(chunks, start=1):
        with st.expander(f"[{n}] Page {chunk['page']}", expanded=text is None):
            st.code(chunk["text"], language=None)
