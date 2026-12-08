
#set up the api key

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

pdf_path = r"C:\Users\kanak\Downloads\RAG\sample.pdf"
loader = PyPDFLoader(pdf_path)
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=3
)

full_text = " ".join([doc.page_content for doc in documents])
chunks = splitter.split_text(full_text)
print(f"Total chunks created: {len(chunks)}")

embedding_model = HuggingFaceEmbeddings()
db = FAISS.from_texts(chunks, embedding_model)

while True:
    query = input("\nEnter your query (or type 'exit' to quit): ")
    if query.lower() == "exit":
        break

    results = db.similarity_search(query)
    print("\nBest Match:")
    print(results[0].page_content)