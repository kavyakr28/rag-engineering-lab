from pypdf import PdfReader 
import chromadb
from google import genai
import os
from dotenv import load_dotenv
import time
import streamlit as st
from rank_bm25 import BM25Okapi

#define embedding function

load_dotenv()
api_key = "api_key"
clients=genai.Client(api_key='AIzaSyClkeO_PEgWl7hsMJQGnN380KhRghWwU7o')
MODEL_ID = "gemini-embedding-2"

#extract the document
#loop them through enum to index each page number across pages
#create a list of dictionaries and add them

#implement multi-doc ingestion

# doc_pages = []

# for docs in os.listdir('docs/'):
#     # print("doc name :",docs)
#     doc_pages.append({"source_file":docs,"pages":PdfReader(f"docs/{docs}").pages})

# doc_list=[]

# for text in doc_pages:
#     for i,t in enumerate(text["pages"]):
#         doc_list.append({"page_number":i,"page_data":t.extract_text(),"source_file":text["source_file"]})
# print(doc_list)

#loop through the dict in doc_list (page_data)
#split each dict's page_data by "\n\n"
#add split data to chunked doc list as {pg_no,chunk}
#make sure the page numbers are preserved across chunks

# chunked_docs=[]
# for x in doc_list:
#     chunks=[]
#     chunks=x['page_data'].split('\n\n')
#     for d in chunks:
#         if d.strip():
#             chunked_docs.append({"page_number":x['page_number'],"chunks":d,"source_file":x["source_file"]})

# print(chunked_docs)

#import chromadb
#define storage
#create collection
#add the rag data to the collection
#print results
#documents = chunked data
#metadata = page numbers,source files
#ids = index for db

client = chromadb.PersistentClient(path = "./chromadb")
collection = client.get_or_create_collection(name="house_hold")
exisitng_ids = collection.get()["ids"]

chunked_doc_list = []
doc=[]
metadata = []
ids=[]
for ind,text in enumerate(chunked_docs):
    unique_id = f"{text['source_file']}_chunk_{ind}"
    if unique_id not in exisitng_ids:
        doc.append(text['chunks'])
        metadata.append({"source_page":text['page_number'],"source_file":text['source_file']})
        ids.append(f"{text['source_file']}_chunk_{ind}")
        # chunked_doc_list.append({"id":ind,"doc":text['chunks'],"metadata":text['page_number']})
# print(chunked_doc_list)




if len(doc)>0:
    #embedding the chunks in code

    embedd=[]

    for emb in doc:
        print("Embedding in progess...")
        em_doc=clients.models.embed_content(model=MODEL_ID,contents=emb)
        embedd.append(em_doc.embeddings[0].values)
        time.sleep(5)
    # print(embedd)


    collection.add(embeddings=embedd,
                   documents=doc,
                   metadatas=metadata,
                   ids=ids)   
else:
    print("No new chunks to add")


#Keyword score retrieval
#implement BM25
#tokenizing -split the doc(chunks) into tokens
#Initializing - intialize the bm25 with the token corpus
#Scoring - score against the tokenized_query .get_scores(tokenized_query)

chunk_token = []

collect = collection.get()["documents"]
chunk_ids = collection.get()['ids']
for x in collect:
    chunk_token.append(x.lower().split())


bm25 = BM25Okapi(chunk_token)

def ask_assistant(query_text:str)->str:
    #semantic embed
    query_emb = clients.models.embed_content(model=MODEL_ID,contents=query_text)
    #keyword score
    keyword_score = bm25.get_scores(query_text.lower().split())
    # print("********keyword Score **********")
    # print(keyword_score)
    # print("*************************")

    ky_score = []
    for x,y in zip(keyword_score,chunk_ids):
        ky_score.append((x,y))
    ky_score.sort(reverse = True)

    # print("key score pairs : ", ky_score)
    rrf_score = {}
    for index,(x,y) in enumerate(ky_score):
        rank = 1+index
        rrf_score[y] = rrf_score.get(y, 0.0) + 1/(60+rank)
    # print("Sparse embeddind")
    # print("rrf scores: ",rrf_score.items())


    #implement Reciprocal Rank fusion

    results = collection.query(
        query_embeddings=query_emb.embeddings[0].values,
        n_results=len(collect),
        include=['documents','metadatas','distances']
        )
    # print("******Results***********")
    # print(results)
    # print("***************************************")
    # print(results['metadatas'][0])
    # print("***************************************")
    # print(results['documents'][0])

    for index, y in enumerate (results["ids"][0]):
        rank = 1+index
        rrf_score[y] = rrf_score.get(y,0.0) + 1/(60+rank)
    # print("Vector embeddind")
    # print("rrf : ", rrf_score.items())

    sort_rrf = sorted(rrf_score.items() ,key=lambda x:x[1], reverse=True)
    # print("Sorted scores" , sort_rrf)

    top_5 = [y for y,x in sort_rrf[:5] ]

    # print("Top 5 values : ", top_5)

    winning_chunks = collection.get(ids=top_5)

    # print("winning_chunks : ",winning_chunks)

    found_context = []
    for x,y in zip(winning_chunks["documents"],winning_chunks["metadatas"]):
        found_context.append(f"Source File:{y.get("source_file")} , source page :{y.get("source_page")} , data: {x}")

    system_prompt = f""" Role : You are a household assistant who helps answer queries about user manuals for the purchased products.
                          The User Query is \" {query_text} \" and the found context for it is \" {found_context} \"
                          Only answer the question from the above found context.
                          Do not hallucinate
                          Do not invent answers
                          Always ground your answers to the above found context
                         At the end of the Result, provide citations accordingly to the above found context"""

    generate_ans = clients.models.generate_content(model='gemini-3.8-flash',contents=system_prompt)

    print(generate_ans.text)
    return generate_ans.text
ask_assistant("Explain safety and handling in airpods")

st.title("HouseHold Assistant")
query_text = st.text_input("How can I help you ?")
if st.button("Ask"):
    if query_text.strip():
        with st.spinner("Searching docs..."):
            response = ask_assistant(query_text)
            st.write(response)
    else:
        st.warning("Ask your question please")




