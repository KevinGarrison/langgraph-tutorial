from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()



prompt = ChatPromptTemplate.from_template("Translate to French: {text}")
llm = init_chat_model(model="gpt-5", model_provider="openai")
parser = StrOutputParser()

chain = prompt | llm | parser

result = chain.invoke({"text": "Good morning"})
print(result)
