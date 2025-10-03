from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore

load_dotenv()



documents = [
    Document(
        page_content="Soccer is the world's most popular sport, played and watched by millions globally.",
        metadata={"source": "team-sports-doc"},
    ),
    Document(
        page_content="Basketball requires speed, agility, and teamwork, making it one of the most fast-paced sports.",
        metadata={"source": "team-sports-doc"},
    ),
    Document(
        page_content="Tennis is a racquet sport that can be played individually or in doubles on various surfaces.",
        metadata={"source": "individual-sports-doc"},
    ),
    Document(
        page_content="Running is a versatile sport that improves endurance and can be practiced almost anywhere.",
        metadata={"source": "individual-sports-doc"},
    ),
]


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200, add_start_index=True
)
all_splits = text_splitter.split_documents(documents=documents)

print(len(all_splits))


embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vector_store = InMemoryVectorStore(embeddings)

index = vector_store.add_documents(documents=all_splits)

results = vector_store.similarity_search(
    "endurance"
)

print(results[0])