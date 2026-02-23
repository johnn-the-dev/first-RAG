import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableBranch
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

loader = PyPDFLoader("patch_notes.pdf")
data = loader.load()
print(len(data))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100,
)

splits = text_splitter.split_documents(data)
print(len(splits))

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_storage = FAISS.from_documents(splits, embeddings)
retriever = vector_storage.as_retriever(search_kwargs={"k": 15})

model = ChatGroq(temperature=0.3, model="openai/gpt-oss-120b")

rephrase_template = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)

rephrase_prompt = ChatPromptTemplate.from_messages([
    ("system", rephrase_template),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

rephrase_chain = rephrase_prompt | model | StrOutputParser()

def get_retrieved_docs(input_data):
    if not input_data.get("chat_history"):
        return retriever.invoke(input_data["input"])
    else:
        q = rephrase_chain.invoke(input_data)
        return retriever.invoke(q)

qa_system_prompt = """
You are a League of Legends coach. There was a new update. You read the update. You answer questions given to you based on information given in the patch notes.
If the answer to a question isn't in the patch notes, you don't lie, you just answer: 'Said information is not in the patch notes.'.
If answer includes listing anything e.g. champions, items, or making a table, output said answer in json format. 
List name of said entity, what change is happening, and specific information of the nerf.
Context (Patch Notes):
{context}
"""

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    RunnablePassthrough.assign(
        context=lambda x: format_docs(get_retrieved_docs(x))
    )
    | qa_prompt
    | model
    | StrOutputParser()
)

store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)

session_id = "user_1"
while True:
    q = input("\nQuestion: ")
    if q in ["exit", "quit"]: 
        break
    res = conversational_rag_chain.invoke(
        {"input": q},
        config={"configurable": {"session_id": session_id}}
    )
    print(res)