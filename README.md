# rag
## rag algorithim using hugging face embedding

rag is a technique that enhances the capabilities of llms by combining the information retrival with text generation

instead of replying on pre trained Knowledge , RAG fetch the relevant data from external source and use it to generate source and use it to generate more accurate responses

## Packages

streamit
python-dotenv
google-generativeai
PyPDF2

langchain # core frameworks
langchain-community # extra integration
faiss-cpu # fast vector database to store the embedded data
langchain-huggingface # connect huggingface models to perform embedding
langchain-text-splitters # to split the data into smaller chunks
sentence-transformers # pre-trained models to convert chunks into vectors
langchain-core # to handle documents ,chain of data etc....