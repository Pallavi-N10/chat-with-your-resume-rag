import streamlit as st
from rag import extract_text, split_text, create_vector_store, search
from sentence_transformers import SentenceTransformer, util

# load embedding model for ranking answers
model = SentenceTransformer("all-MiniLM-L6-v2")

st.title("Chat With Your Resume")

resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

if resume_file:

    text = extract_text(resume_file)

    chunks = split_text(text)

    index, embeddings = create_vector_store(chunks)

    st.success("Resume processed! Ask questions.")

    question = st.text_input("Ask something about your resume")

    if question:

        results = search(question, chunks, index)

        st.subheader("Answer")

        if results:

            # embed question
            q_emb = model.encode(question, convert_to_tensor=True)

            best_chunk = None
            best_score = -1

            # find most relevant chunk
            for chunk in results:
                c_emb = model.encode(chunk, convert_to_tensor=True)
                score = util.cos_sim(q_emb, c_emb)

                if score > best_score:
                    best_score = score
                    best_chunk = chunk

            st.write(best_chunk)

        else:
            st.write("No relevant information found in the resume.")