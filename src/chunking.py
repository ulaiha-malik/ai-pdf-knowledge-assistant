
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk.strip())

        start += chunk_size - overlap

    return chunks
if __name__ == "__main__":

    text = """
    This is a sample document.
    It contains information about company policies.
    Employees have different types of leave.
    """

    chunks = chunk_text(text, chunk_size=50, overlap=10)

    for i, chunk in enumerate(chunks):
        print(f"\n--- Chunk {i + 1} ---")
        print(chunk)