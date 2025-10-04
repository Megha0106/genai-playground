from transformers import pipeline
from sentence_transformers import SentenceTransformer
import PyPDF2
import numpy as np
import faiss

# 1. Load models
embeddingModel = SentenceTransformer('all-MiniLM-L6-v2')
llm = pipeline(
    "text-generation",
    model="distilgpt2",
    max_new_tokens=150  
)
 

# 2. Load PDF
def load_pdf(filePath):
    print(f"Loading PDF file from {filePath}...")
    text = ""
    with open(filePath, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    print(f"Loaded {len(text)} characters from {filePath}")
    return text

# 3. Chunk text
def chunk_text(text, chunk_size=400, overlap=80):
    print("Chunking text...")
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    print(f"Created {len(chunks)} chunks")
    return chunks

# 4. Build FAISS index
def build_faiss_index(chunks, embeddingModel):
    print("Generating embeddings and building FAISS index...")
    embeddings = embeddingModel.encode(chunks)  # convert chunks to vectors (numerical representation)
    embeddings = np.array(embeddings).astype('float32') # FAISS requires float32
    
    #create the FAISS index to store the vectors. IndexFlatL2 is a simple index that performs exact search using L2 distance (built in index)
    #each vector has dimension embeddings.shape[1]. So create an index that will store vectors of that dimension
    index = faiss.IndexFlatL2(embeddings.shape[1]) 
    # add the vectors to the index
    index.add(embeddings)
    print(f"FAISS index built with {index.ntotal} vectors")
    return index, embeddings

# 5. Search top-3 chunks
def search_chunks(query, index, chunks, embeddingModel, top_k=3):
    #convert the query to a vector
    query_vec = embeddingModel.encode([query]).astype('float32')
    #search the index for the top 3 most similar vectors to the query vector
    distances, indices = index.search(query_vec, top_k)
    #retrieve the corresponding chunks using the indices
    retrieved = [chunks[i] for i in indices[0]]
    return retrieved

# 6. Generate answer
def query_file(query, index, chunks, embeddingModel, llm):
    # retrieve top-3 chunks
    retrieved_chunks = search_chunks(query, index, chunks, embeddingModel)
    # create a prompt with the retrieved chunks as context
    retrieved_text = " ".join(retrieved_chunks)
    prompt = f"Context: {retrieved_text}\n\nQuestion: {query}\nAnswer:"
    # generate an answer using the LLM
    ans = llm(prompt)[0]['generated_text']
    return ans

# 7. Main
if __name__ == "__main__":
    filePath = "271_AI Lect Notes.pdf"  
    text = load_pdf(filePath)
    chunks = chunk_text(text)

    index, embeddings = build_faiss_index(chunks, embeddingModel)

    print("\n Ready! Ask me something about your file (type 'exit' to quit):")
    while True:
        q = input(">> ")
        if q.lower() in ["exit", "quit"]:
            break
        ans = query_file(q, index, chunks, embeddingModel, llm)
        print("\n", ans, "\n")
