import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import ollama


# =============================
# PAGE SETUP
# =============================

st.set_page_config(
    page_title="AI PDF Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI PDF Knowledge Assistant")
st.write("Upload a PDF and ask questions about its contents.")


# =============================
# LOAD EMBEDDING MODEL
# =============================

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()


# =============================
# EXTRACT PDF TEXT
# =============================

def extract_text(pdf_file):

    reader = PdfReader(pdf_file)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text, len(reader.pages)


# =============================
# CHUNK TEXT
# =============================

def chunk_text(
    text,
    chunk_size=800,
    overlap=100
):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# =============================
# RETRIEVAL
# =============================

def retrieve(
    question,
    chunks,
    embeddings,
    top_k=3
):

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True
    )

    similarities = cosine_similarity(
        question_embedding,
        embeddings
    )[0]

    indices = similarities.argsort()[::-1][:top_k]

    results = []

    for index in indices:

        results.append({
            "chunk": chunks[index],
            "score": float(similarities[index]),
            "index": int(index)
        })

    return results


# =============================
# PDF UPLOAD
# =============================

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


if uploaded_file is not None:

    st.success(
        f"Uploaded: {uploaded_file.name}"
    )

    # =============================
    # EXTRACT
    # =============================

    with st.spinner("Extracting PDF text..."):

        text, page_count = extract_text(
            uploaded_file
        )

    if not text.strip():

        st.error(
            "No readable text was found in this PDF."
        )

        st.stop()

    st.write(
        f"📄 Pages: {page_count}"
    )

    st.write(
        f"📝 Characters extracted: {len(text):,}"
    )


    # =============================
    # CHUNKING
    # =============================

    with st.spinner(
        "Splitting document into chunks..."
    ):

        chunks = chunk_text(text)

    st.success(
        f"Created {len(chunks)} chunks."
    )


    # =============================
    # EMBEDDINGS
    # =============================

    with st.spinner(
        "Creating embeddings..."
    ):

        embeddings = model.encode(
            chunks,
            convert_to_numpy=True
        )

    st.success(
        "Document embeddings created."
    )


    # =============================
    # QUESTION
    # =============================

    question = st.chat_input(
        "Ask a question about the document..."
    )


    # IMPORTANT:
    # Everything involving "results"
    # must be INSIDE this block.

    if question:

        # =============================
        # SHOW USER QUESTION
        # =============================

        st.chat_message(
            "user"
        ).write(question)


        # =============================
        # RETRIEVE
        # =============================

        with st.spinner(
            "Searching the document..."
        ):

            results = retrieve(
                question,
                chunks,
                embeddings,
                top_k=3
            )


        # =============================
        # DISPLAY SOURCES
        # =============================

        st.subheader(
            "🔎 Retrieved Sources"
        )

        for i, result in enumerate(results):

            with st.expander(
                f"Source {i + 1} "
                f"(similarity: {result['score']:.3f})"
            ):

                st.write(
                    result["chunk"]
                )


        # =============================
        # BUILD CONTEXT
        # =============================

        context = "\n\n".join(
            result["chunk"]
            for result in results
        )


        # =============================
        # RAG PROMPT
        # =============================

        prompt = f"""
You are a PDF knowledge assistant.

Answer the user's question ONLY using
the document context provided below.

RULES:

1. Use only the provided document context.
2. Do not use outside knowledge.
3. Do not invent information.
4. If the answer is not available in the
   document context, say:

"The information is not available
in the provided document."

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""


        # =============================
        # LLM GENERATION
        # =============================

        st.subheader("🤖 Answer")

        try:

            with st.spinner(
                "Generating answer..."
            ):

                response = ollama.chat(
                    model="llama3.2:latest",
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ]
                )

            answer = response[
                "message"
            ][
                "content"
            ]

            st.chat_message(
                "assistant"
            ).write(answer)


        except Exception as e:

            st.error(
                f"Could not generate answer: {e}"
            )