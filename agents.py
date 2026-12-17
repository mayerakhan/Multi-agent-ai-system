from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pathlib import Path
from tools import web_search , scrape_url
import os
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set in the environment or .env file.")

# model setup
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=gemini_api_key,
)

#   1st agent
def build_search_agent():
    return create_agent(
        model = llm,
        tools  =[web_search]
    )
# 2nd agent it will fetch more info through the beautiful soap

def build_reader_agent():
    return create_agent(
        model= llm,
        tools = [scrape_url]
    )
#in create_agennt parsing and all is automatic
writer_prompt = ChatPromptTemplate.from_messages ([
     ("system", "you are an expert writer .write clear, structured and insightful reports"),
     ("human", """write a detailed research report on the topic below.
   TOPIC: {topic}
   Research Gathered:
   {research}
structure the report as:
-introduction
-key findings(minimum 3 well explained points)
-conclusion
-sources (list all the urls found in the research)

Be detailed , factual and professional.""")
])
writer_chain = writer_prompt|llm| StrOutputParser()

#critic chain
critic_prompt = ChatPromptTemplate.from_messages([
   ( "system", "you are a sharp and constructive research critic . be honest and specific"),
    ("human","""review the research report and evaluate it strictly .
      REPORT:
     {report}
      Respond in this exact format:
      Score:X/10      
      Strengths:
    -...
      Area of Improvements:
    ...
      One Line Verdict: 
     ....""")
])         
critic_chain = critic_prompt|llm|StrOutputParser()