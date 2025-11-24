from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv

load_dotenv()

model1=ChatOllama(
    model="llama3.2",   
)
model2=ChatGoogleGenerativeAI(model='gemini-2.5-pro')

prompt1 = PromptTemplate(
    template="You are a helpful assistant. Take these messy instructions and extract the main constraints and ingredients as a bulleted list:\n\nInstructions: {text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="You are a professional chef. Create a detailed recipe based on these specific requirements:\n\n{extracted_points}",
    input_variables=["extracted_points"]
)


parser= StrOutputParser()

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

result= chain.invoke("I want to make a cake with chocolate and strawberries but I also want it to be vegan and gluten-free.")

print(result)