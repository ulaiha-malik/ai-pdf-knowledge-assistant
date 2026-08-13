import streamlit as st
from pypdf import PdfReader

st.set_page_config(
    page_title="AI PDF Knowledge Assistant",
    page_icon="📚"
)

st.title("📚 AI PDF Knowledge Assistant")
st.write("Upload a PDF and ask questions about its contents.")

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    st.subheader("Document")

    st.write(f"**File:** {uploaded_file.name}")

    try:
        reader = PdfReader(uploaded_file)

        if len(reader.pages) == 0:
            st.error("The PDF contains no pages.")
        else:
            text = ""

            for page in reader.pages:
                page_text = page.extract_text()

                if page_text:
                    text += page_text + "\n"

            if not text.strip():
                st.error(
                    "No readable text was found in this PDF."
                )
            else:
                st.success("PDF loaded successfully!")

                st.write(
                    f"Pages: {len(reader.pages)}"
                )

                st.write(
                    f"Characters extracted: {len(text)}"
                )

                with st.expander("Preview extracted text"):
                    st.write(text[:5000])

    except Exception as e:
        st.error(f"Could not read the PDF: {e}")