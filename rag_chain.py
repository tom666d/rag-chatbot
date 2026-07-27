from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

class RAGChain:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.llm = self.get_llm()

    def get_llm(self):
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        deployment = os.getenv("OPENAI_DEPLOYMENT")

        if not all([api_key, base_url, deployment]):
            raise ValueError("Missing one or more environment variables.")

        return ChatOpenAI(
            openai_api_key=api_key,
            base_url=base_url,
            model=deployment,
            temperature=0,
            max_tokens=2000
        )

    def create_chain(self):
        prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}

Question: {question}

Answer:"""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        # Modern LangChain 1.x LCEL chain (replaces deprecated RetrievalQA)
        chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | PROMPT
            | self.llm
            | StrOutputParser()
        )

        return chain