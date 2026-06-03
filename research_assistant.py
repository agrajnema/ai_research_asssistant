import shutil

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from datetime import datetime
import json
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda


load_dotenv()



####### DataModels
class ResearchResponse(BaseModel):
    """ Structured response model for research assistant answers """
    answer: str = Field(description="The answer to the research question")
    confidence: float = Field(description="The confidence score of the answer, between 0 and 1")
    sources: List[str] = Field(description="A list of sources used to generate the answer")
    key_quotes: Optional[List[str]] = Field(default=None, description="A list of key quotes from the sources that support the answer")
    follow_up_questions: Optional[List[str]] = Field(default=None, description="A list of follow-up questions for further research based on the answer")


class ResearchAssistant:
    """ Research Assistant with document ingestion and retrieval """
    
    def __init__(
            self, 
            persist_directory: str = "./research_db", 
            chunk_size: int = 1000, 
            chunk_overlap: int = 200
        ):
        self.persist_directory = persist_directory
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.llm = GoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.7)
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, 
            chunk_overlap=chunk_overlap, 
            separators=["\n\n", "\n", " ", ""]
        )
        self.vector_store = Chroma(
            persist_directory=persist_directory, 
            embedding_function=self.embeddings, 
            collection_name="research_docs"
        )

        #Adding memory
        self.session_store: Dict[str, InMemoryChatMessageHistory] = {}  # For session-based interactions

    def add_documents(self, documents:List[Document], source_name: Optional[str] = None):
        """ Ingests documents into the vector store with optional source metadata """
        
        # Tag with source name
        for doc in documents:
            if source_name:
                doc.metadata["source"] = source_name

        #Split into chunks
        chunks = self.splitter.split_documents(documents)

        # Timestamp for when the document was indexed
        for chunk in chunks:
            chunk.metadata["indexed_at"] = datetime.now().isoformat()

        # Store in vector database
        self.vector_store.add_documents(chunks)

        print(f"Added {len(chunks)} chunks to the vector store from {len(documents)} original documents.")
        return len(chunks)

    
    def add_text(self, text: str, source: str, metadata: Optional[Dict] = None) -> int:
        """ Convenience method to add raw text as a document with optional metadata """
        doc = Document(page_content=text, metadata={"source": source, **(metadata or {})})
        return self.add_documents([doc])
    
    def add_texts(self, texts: List[str], source: str) -> int:
        """ Convenience method to add multiple raw texts as documents from the same source """
        documents = [Document(page_content=text, metadata={"source": source}) for text in texts]  
        return self.add_documents(documents)

    def get_document_count(self) -> int:
        """ Returns the total number of documents in the vector store """
        return self.vector_store._collection.count(
        )
    
    def list_sources(self) -> List[str]:
        """ Lists unique sources of documents in the vector store """
        results = self.vector_store._collection.get()
        sources = set()
        for metadata in results["metadatas"]:
            if metadata and "source" in metadata:
                sources.add(metadata["source"])
        return list(sources)

    def _build_retriever(self, k: int = 4, use_multi_query: bool = False):
        """ Internal method to build a retriever with specified number of results """

        base_retriever = self.vector_store.as_retriever(search_kwargs={"k": k}, search_type="similarity")
        if not use_multi_query:
            return base_retriever
        
        return MultiQueryRetriever.from_llm(retriever=base_retriever, llm = self.llm)


    def _format_docs_for_context(self, docs: List[Document]) -> str:
        """ Formats retrieved documents into a string context for the LLM """
        formatted_docs = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source", "Unknown Source")
            content = doc.page_content
            formatted_docs.append(f"Document {i+1} - Source: {source}\nContent: {content}")
        return "\n\n".join(formatted_docs)
    
    def _get_session_history(self, session_id: str) -> BaseChatMessageHistory:
        """ Retrieves or creates a chat history for a given session ID """
        if session_id not in self.session_store:
            self.session_store[session_id] = InMemoryChatMessageHistory()
        return self.session_store[session_id]

    def _get_session_history_human_readable(self, session_id: str) -> List:
        """ Returns the chat history for a given session ID as a list of message objects """
        history = self._get_session_history(session_id)
        return history.messages

    def clear_session_history(self, session_id: str):
        """ Clears the chat history for a given session ID """
        if session_id in self.session_store:
            self.session_store[session_id].clear()

    def ask(self, question: str, session_id: str = "default_session", use_multi_query: bool = False) -> ResearchResponse:
        """ Main method to ask a research question and get a structured response """

        history = self._get_session_history(session_id)  # For simplicity, using a default session
        retriever = self._build_retriever(use_multi_query= use_multi_query)  # Using multi-query retriever for better results
        retrieved_docs = retriever.invoke(question)

        if not retrieved_docs:
            return ResearchResponse(
                answer="I'm sorry, I couldn't find any relevant information to answer your question.",
                confidence=0.0,
                sources=[]
            )

        context = self._format_docs_for_context(retrieved_docs)

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a research assistant. Use the provided context ONLY to answer the question. Be concise and provide sources. Rate your confidence: high, medium, or low.

Context:
{context}

Respond with a JSON object containing: answer (string), confidence (0-1), sources (list), key_quotes (list), follow_up_questions (list)"""),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}")
        ])

        parser = JsonOutputParser(pydantic_object=ResearchResponse)
        chain = prompt | self.llm | parser
        response = chain.invoke({"history": history.messages[-10:], "context": context, "question": question})

        history.add_message(HumanMessage(content=question))
        history.add_message(AIMessage(content=response.get("answer", str(response))))

        return ResearchResponse(
            answer=response.get("answer", ""),
            confidence=float(response.get("confidence", 0.5)),
            sources=response.get("sources", [doc.metadata.get("source", "Unknown Source") for doc in retrieved_docs]),
            key_quotes=response.get("key_quotes", [doc.page_content[:100] + "..." for doc in retrieved_docs[:3]]),
            follow_up_questions=response.get("follow_up_questions", ["What are the limitations of this information?", "Can you provide more details on this topic?"])
        )
if __name__ == "__main__":

    shutil.rmtree("./research_db", ignore_errors=True)  # Clear existing vector store for demo purposes
    assistant = ResearchAssistant()
    
    assistant.add_text(
        text="Langgraph is a powerful framework for building applications that can reason over complex data and perform multi-step computations. It provides a flexible and modular architecture that allows developers to easily integrate various components such as retrievers, compressors, and LLMs. With Langgraph, you can create sophisticated retrieval systems that can handle large volumes of data and provide accurate and relevant results. Whether you're building a search engine, a question-answering system, or any other application that requires advanced retrieval capabilities, Langgraph has you covered.",
        source="Langgraph Essay"
    )

    assistant.add_text(
        text="Chroma is an open-source vector database that provides efficient storage and retrieval of high-dimensional vectors. It is designed to work seamlessly with various embedding models and offers powerful similarity search capabilities. With Chroma, you can easily build applications that require fast and accurate retrieval of relevant information based on vector representations.",
        source="Chroma Overview"
    )

    assistant.add_text(
        text="Multi-agent systems are systems composed of multiple interacting agents that can be either software-based or physical entities. These agents can collaborate, compete, or coexist to achieve individual or collective goals. Multi-agent systems are used in various domains such as robotics, distributed AI, and complex simulations. They enable the development of intelligent systems that can adapt to dynamic environments and solve complex problems through cooperation and coordination. Langraph can be used to build multi-agent systems by providing the necessary tools and components for reasoning, retrieval, and interaction between agents.",
        source="Multi Agent Systems"
    )

    print(f"Total chunks indexed: {assistant.get_document_count()}")
    print(f"Sources in vector store: {assistant.list_sources()}")

    import os

    print(f"Files in vector store directory: {os.listdir('./research_db')}")
    print("This data survives a restart")


    print("\nAsking a research question...\n")

    # q1 = "What is Langgraph and how does it work?"
    # print(f"\nQuestion 1: {q1}\n")
    # response = assistant.ask(q1)
    # print(f"\nAssistant: {response}\n")


    # q2 = "What can we do with it?"
    # print(f"\nQuestion 2: {q2}\n")
    # response = assistant.ask(q2)
    # print(f"\nAssistant: {response}\n")

    # q3 = "How does Chroma fit into this?"
    # print(f"\nQuestion 3: {q3}\n")
    # response = assistant.ask(q3)
    # print(f"\nAssistant: {response}\n")


    # session_id = "demo_session"
    # for i, msg in enumerate(assistant._get_session_history_human_readable(session_id)):
    #     role = "User" if isinstance(msg, HumanMessage) else "Assistant"
    #     content = msg["content"][:120] + "..." if len(msg["content"]) > 120 else msg["content"]
    #     print(f"{role} Message {i+1}: {content}")

    # q4 = "What did we discuss so far?"
    # print(f"\nUser (demo): {q4}\n")
    # response = assistant.ask(q4, session_id=session_id)
    # print(f"\nAssistant: {response}\n")

    # print(f"User (new_user)")
    # response = assistant.ask(q4, session_id="new_user")
    # print(f"\nAssistant: {response}\n")

    
    q5 = "What is Langgraph and how does it work?"
    print(f"\nMulti Query Question: {q5}\n")
    response = assistant.ask(q5, use_multi_query=True, session_id="multi_query_session").sources
    print(f"\nSources retrieved with Multi-Query Retriever: {response}\n")

    shutil.rmtree("./research_db", ignore_errors=True)  # Clean up after demo