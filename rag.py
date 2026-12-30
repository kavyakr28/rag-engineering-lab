import json
# import requests
from google import genai
import os
from enum import Enum

#Open Router
# api_key = "Insert api key"
# url = "https://openrouter.ai/api/v1/embeddings"

#google
api_key = "Insert api key"
client = genai.Client(api_key=api_key)
MODEL_ID = "gemini-embedding-2"

def model_req(embed_data):
    #open router
    # header={
    #     # "Authorization":f"Bearer {api_key}",
    #     "x-goog-api-key":{api_key},
    #     "content_type":"application/json"
    #     }
    # payload = {
    #         # "model":"nvidia/nemotron-3-embed-1b:free",
    #         "model":"text-embedding-3-small",
    #         "input": embed_data
    #     }
    # response = requests.post(url,headers=header,json=payload)
    # print(response.json())
    # vector = response.json()["data"][0]["embedding"]

    #google
    response = client.models.embed_content(model=MODEL_ID,contents=embed_data)
    vector= response.embeddings[0].values
    print(vector)
    return vector

if os.path.exists('vector_db11.json') and os.path.getsize('vector_db11.json') > 0:
     print("Data already chunked")
     pass

else:  
    with open('rag_data.txt','r',encoding='utf-8') as file:
        doc = file.read()

    chunk = doc.split("\n\n")
    vector_db={}
    i=0
    for x in chunk:
        text=x
        vector_db[i]={
            "text":text,
            "vector":model_req(f"title: none | text: {x}")
        }
        i=i+1

    with open('vector_db11.json','w',encoding='utf-8') as vector_file:
        json.dump(vector_db,vector_file,indent=4)
    print("Vector DB created successfully")

user_query = "How deep is pacific ocean?" #How big is the sun, and how hot is its core?
query_vector =  model_req(f"task: question answering | query: {user_query}")
# query_vector = [12,0.22,0.14]
# print(query_vector)

keywords = user_query.translate(str.maketrans("","","?/,")).split(" ")
# print(keywords)

stop_words = ["the", "is", "at","on","a","was","how","and","its"]

found_context = []

chunk ={}
with open('vector_db11.json','r',encoding='utf-8') as x:
    chunk = json.load(x)
# print(chunk["0"['text']])
# print(len(chunk))
# highest_score =0.7
tup_val=()
scored_chunks=[]

for x in chunk:
    coss=0
    keyword_score =0
    vector_val=chunk[x]["vector"]
    text_val = chunk[x]["text"]

    #keyword Search
    chunk_split = text_val.lower().translate(str.maketrans("","",",/?*&@!.")).split(" ")
    for kk in keywords:
        
        if kk.lower() not in stop_words and kk.lower() in chunk_split:
            keyword_score +=0.05
    # print("keyword score : ",keyword_score)

    #Vector Search
    for a,b in zip(query_vector,vector_val):
        coss+=a*b
    tup_val=(coss+keyword_score,chunk[x]["text"])
    scored_chunks.append(tup_val)       
    # print(coss)
    # print(tup_val)
# print(found_context)
# print(scored_chunks)
scored_chunks.sort(reverse=True)
k=3
for b in range(k):
    found_context.append(scored_chunks[b][1])
# print(found_context)

#Re-ranker
fval = {}
for index,text in enumerate(found_context):
    fval[index] = text


rerank_prompt = f"""The Query is about \" {user_query} \" and the found context is {fval},
                    Judge the 3 chunks in found_context and return relevant index numbers separated by a comma (e.g., 0, 1) and nothing else.
                    If none of the chunks are relevant, return None."""
rerank_ans = client.models.generate_content(model = "gemini-3.7-flash", contents =rerank_prompt)
# print(rerank_ans.text)
routput = []
if(rerank_ans.text.strip() == "None"):
    routput = "None"
elif(len(rerank_ans.text.strip())>1):
    rtext =rerank_ans.text.split(",")
    for r in rtext:
        ival = int(r.strip())
        routput.append(fval[ival])
    print(routput)
else:
    routput = fval[int(rerank_ans.text.strip())]

if(routput == "None"):
    print("Based on the provided context, there is no information available to answer")
else:

    system_prompt = f"""The Query is about \" {user_query} \" and the found context is \"{routput}\". 
                        Only anwswer the user's question from the provided context. 
                        Don't invent new answers. 
                        Don't use Web search.
                        Don't hallucinate
                        The answer must be Grounded to provided context"""
    
    response_ans = client.models.generate_content(model = "gemini-3.7-flash", contents =system_prompt)
    print(response_ans.text)