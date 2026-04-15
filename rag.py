import streamlit as st 
import os
from PyPDF2 import PdfReader

from dotenv  import load_dotenv
load_dotenv()

import google.generativeai as genai

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
key=os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=key)

model = genai.GenerativeModel("gemini-2.5-flash-lite")     
def load_embeddings():
    return HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
with st.spinner("Loading embedding model..."):
 embedding_model=load_embeddings()

st.set_page_config(page_title="RAG Demo", page_icon=":robot_face:")

st.title(":red[RAG Assistant using Embedding and LLMs ]֎🇦🇮")
st.subheader(" :blue[Your intelligent assistant for PDF documents]🤖🧠🇦🇮👾")
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
if uploaded_file :
    # Read the PDF file
    pdf_reader = PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()

    if text.strip():
        #remove and ensuers that the text is not empty
        Doc=Document(page_content=text, metadata={"source": uploaded_file.name})
        # to get cotnent from the document 
        splitter=CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        # max character in a chunk is 1000 and the overlap between chunks is 200
        # the relationship between the chunks is maintained by the overlap
        chunks=splitter.split_documents([Doc])
        #split the document into chunks
        text=[i.page_content for i in chunks]
        #to get data as list of smaller chunks
        
        vector_db=FAISS.from_texts(text, embedding_model)
        retrive=vector_db.as_retriever()
        st.success("File uploaded and processed successfully!")
        
        query=st.text_input("Ask a question about the document:")
        if query:
            with st.chat_message('human'):
                with st.spinner("analyzing the document and generating response..."):
                 relevant_data=retrive.invoke(query)   
                 #invoke the embedding model to get the relevant data from the document based on the query
                content='\n\n'.join([i.page_content for i in relevant_data])
                prompt=f'''
                you are  an AI expert.Use the generated content
                {content} to answer the query {query}. If you are sure with the answer,
                say"I have no content related to this question.Please ask relevant query to answer"
                
                Result in bullet points '''
                
                response=model.generate_content(prompt)
                
                st.markdown('## :green[Results 🚨]')
                st.write(response.text)
                
    else:
         st.warning("The uploaded PDF does not contain any text. Please upload a valid PDF file.")
                   