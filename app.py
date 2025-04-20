
import os
import streamlit as st
import time
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from dotenv import load_dotenv
from pydantic import BaseModel, Field
# Load environment variables from .env file
load_dotenv()

# LangChain imports - wrapped in try/except to handle import errors gracefully
try:
    from langchain_core.messages import HumanMessage, AIMessage
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI
    from langchain_community.tools.tavily_search import TavilySearchResults
    from langchain.schema import Document
except ImportError as e:
    st.error(f"Error importing required packages: {e}. Please install required packages with:")
    st.code("pip install langchain langchain-openai python-dotenv tavily-python streamlit")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="AI Research Agent System",
    page_icon="🔍",
    layout="wide"
)

# Get API keys from environment variables
openai_api_key = os.getenv("OPENAI_API_KEY", "")
tavily_api_key = os.getenv("TAVILY_API_KEY", "")

# Sidebar with API key status
with st.sidebar:
    st.title("API Configuration")
    
    # Display API key status
    if openai_api_key:
        st.success("✅ OpenAI API Key loaded from .env file")
    else:
        st.error("❌ OpenAI API Key not found in .env file")
        
    if tavily_api_key:
        st.success("✅ Tavily API Key loaded from .env file")
    else:
        st.error("❌ Tavily API Key not found in .env file")
    
    st.markdown("---")
    st.markdown("""
    ## About This App
    
    This application uses a multi-agent AI system to perform deep research on any topic:
    
    1. **Coordination Agent** - Plans the research strategy
    2. **Research Agent** - Searches the web using Tavily API
    3. **Synthesis Agent** - Drafts answers from collected data
    4. **Finalization Agent** - Polishes the final response
    
    Enter your research query and let the agents do the work!
    """)
    st.markdown("---")
    st.markdown("""
    ### How to use this application:

    1. Create a `.env` file in the same directory as this script with:
    ```
    OPENAI_API_KEY=your_openai_key_here
    TAVILY_API_KEY=your_tavily_key_here
    ```
    2. Type your research question in the text area
    3. Click "Start Research" and wait for the AI agents to gather and process information
    4. Review the final answer, research plan, and source information in the tabs

    For best results, ask specific research questions rather than general topics.
    """)

# Main app
st.title("🔍 Deep Research AI Agentic System")
st.write("Enter a research query and the AI agents will gather and synthesize information from the web.")

# Define the state schema
class AgentState(BaseModel):
    query: str = Field(description="The original research query")
    research_plan: List[str] = Field(default_factory=list, description="Research plan with sub-questions")
    search_results: List[Dict[str, Any]] = Field(default_factory=list, description="Collected search results")
    extracted_info: List[Dict[str, str]] = Field(default_factory=list, description="Extracted information from search results")
    draft_answer: str = Field(default="", description="Draft answer to the query")
    final_answer: str = Field(default="", description="Final answer to the query")
    current_step: str = Field(default="start", description="Current step in the research process")
    errors: List[str] = Field(default_factory=list, description="Errors encountered during the process")
    iteration_count: int = Field(default=0, description="Count of iterations through the graph")

# Function to extract relevant information from search results
def extract_relevant_info(search_results: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Extract and structure relevant information from search results."""
    extracted_info = []
    
    for result in search_results:
        extracted = {
            "title": result.get("title", ""),
            "content": result.get("content", ""),
            "url": result.get("url", ""),
            "relevance_score": result.get("score", 0),
            "extracted_at": datetime.now().isoformat()
        }
        extracted_info.append(extracted)
        
    return extracted_info

# Check if API keys are available
def are_api_keys_set():
    return openai_api_key != "" and tavily_api_key != ""

# Fixed research processing function
def process_research_query(query: str):
    """Process a research query using a sequential workflow."""
    result = {
        "query": query,
        "research_plan": [],
        "extracted_info": [],
        "final_answer": "",
        "errors": []
    }
    
    try:
        # 1. Planning phase with coordination agent
        coordination_llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0, api_key=openai_api_key)
        planning_messages = [
            ("system", """You are a research coordination agent. Your job is to break down a research query into 
            a structured plan with specific sub-questions that will help answer the main query comprehensively.
            Create 3-5 focused sub-questions that will guide the research process."""),
            ("human", f"Create a research plan for the query: {query}")
        ]
        planning_prompt = ChatPromptTemplate.from_messages(planning_messages)
        
        # Fixed: Invoke the chain properly
        planning_chain = planning_prompt | coordination_llm
        planning_response = planning_chain.invoke({})
        plan_text = planning_response.content
        
        plan_lines = [line.strip() for line in plan_text.split("\n") if line.strip()]
        research_plan = [line for line in plan_lines if line.startswith(("- ", "1. ", "2. ", "3. ", "4. ", "5. "))]
        
        if not research_plan:
            research_plan = [query]  # Fallback to the original query
            
        result["research_plan"] = research_plan
        
        # 2. Research phase with Tavily search
        tavily_tool = TavilySearchResults(max_results=5, api_key=tavily_api_key)
        all_search_results = []
        
        for question in research_plan:
            try:
                search_result = tavily_tool.invoke({"query": question})
                all_search_results.extend(search_result)
            except Exception as e:
                result["errors"].append(f"Error searching for '{question}': {str(e)}")
                
        # 3. Extract information from search results
        extracted_info = extract_relevant_info(all_search_results)
        result["extracted_info"] = extracted_info
        
        # 4. Draft answer with synthesis agent
        synthesis_llm = ChatOpenAI(model="gpt-4-turbo", temperature=0.2, api_key=openai_api_key)
        
        # Create a context from the extracted information
        context = ""
        for i, info in enumerate(extracted_info, 1):
            context += f"\nSource {i}: {info['title']}\n"
            context += f"URL: {info['url']}\n"
            context += f"Content: {info['content']}\n"
            context += f"Relevance: {info['relevance_score']}\n"
            context += "-" * 40 + "\n"
        
        synthesis_messages = [
            ("system", """You are a synthesis agent responsible for creating comprehensive research answers.
            Based on the provided information sources, draft a detailed, well-structured answer to the research query.
            Include relevant facts, figures, and insights from the sources.
            Structure your answer with clear sections and bullet points where appropriate.
            Cite sources using the source number in brackets like [Source 1] where appropriate."""),
            ("human", f"""Research Query: {query}
            
            Information Sources:
            {context}
            
            Draft a comprehensive answer to the research query based on these sources.""")
        ]
        synthesis_prompt = ChatPromptTemplate.from_messages(synthesis_messages)
        
        # Fixed: Invoke the chain properly
        synthesis_chain = synthesis_prompt | synthesis_llm
        draft_response = synthesis_chain.invoke({})
        draft_answer = draft_response.content
        
        # 5. Finalize answer
        finalize_messages = [
            ("system", """You are a finalization agent responsible for polishing research answers.
            Review the draft answer and improve it by:
            1. Ensuring logical flow and coherence
            2. Checking factual consistency
            3. Adding any missing critical information
            4. Improving readability and structure
            5. Adding a brief executive summary at the beginning"""),
            ("human", f"""Original Query: {query}
            
            Draft Answer:
            {draft_answer}
            
            Please review and finalize this research answer.""")
        ]
        finalize_prompt = ChatPromptTemplate.from_messages(finalize_messages)
        
        # Fixed: Invoke the chain properly
        finalize_chain = finalize_prompt | synthesis_llm
        final_response = finalize_chain.invoke({})
        result["final_answer"] = final_response.content
        
    except Exception as e:
        import traceback
        result["errors"].append(f"Error in research process: {str(e)}")
        result["errors"].append(traceback.format_exc())
        
    return result

# Streamlit app interface
query = st.text_area("Research Query", height=100, placeholder="Enter your research question here...")

if st.button("Start Research", type="primary", disabled=not are_api_keys_set()):
    if not are_api_keys_set():
        st.error("Please add your API keys to the .env file first!")
    else:
        with st.spinner("Initiating research process..."):
            try:
                # Create progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Research process steps
                status_text.text("Planning research approach...")
                progress_bar.progress(10)
                time.sleep(1)
                
                status_text.text("Breaking down query into sub-questions...")
                progress_bar.progress(20)
                time.sleep(1)
                
                status_text.text("Searching web for information...")
                progress_bar.progress(40)
                time.sleep(2)
                
                status_text.text("Extracting relevant data from sources...")
                progress_bar.progress(60)
                time.sleep(1)
                
                status_text.text("Synthesizing information into draft answer...")
                progress_bar.progress(80)
                time.sleep(1)
                
                status_text.text("Finalizing comprehensive response...")
                progress_bar.progress(90)
                
                # Run the research process
                result = process_research_query(query)
                
                progress_bar.progress(100)
                status_text.text("Research complete!")
                
                # Display results in tabs
                tab1, tab2, tab3 = st.tabs(["Final Answer", "Research Plan", "Source Information"])
                
                with tab1:
                    st.markdown("## Research Results")
                    st.markdown(result["final_answer"])
                    
                with tab2:
                    st.markdown("## Research Plan")
                    for i, question in enumerate(result["research_plan"], 1):
                        st.markdown(f"**{i}.** {question}")
                
                with tab3:
                    st.markdown("## Source Information")
                    st.markdown(f"**Number of sources used:** {len(result['extracted_info'])}")
                    
                    # Display the source information in expandable sections
                    for i, info in enumerate(result["extracted_info"], 1):
                        with st.expander(f"Source {i}: {info['title']}"):
                            st.markdown(f"**URL:** {info['url']}")
                            st.markdown(f"**Relevance Score:** {info['relevance_score']}")
                            st.markdown("**Content:**")
                            st.markdown(info['content'])
                    
                    # Display any errors
                    if result["errors"]:
                        st.error("Errors encountered during research:")
                        for error in result["errors"]:
                            st.error(f"- {error}")
                
            except Exception as e:
                st.error(f"Error running research system: {str(e)}")
                import traceback
                st.error(traceback.format_exc())
else:
    if not are_api_keys_set():
        st.info("⚠️ Please add your OpenAI and Tavily API keys to the .env file before starting research")

# Add instructions at the bottom
# st.markdown("---")
# st.markdown("""
# ### How to use this application:

# 1. Create a `.env` file in the same directory as this script with:
#    ```
#    OPENAI_API_KEY=your_openai_key_here
#    TAVILY_API_KEY=your_tavily_key_here
#    ```
# 2. Type your research question in the text area
# 3. Click "Start Research" and wait for the AI agents to gather and process information
# 4. Review the final answer, research plan, and source information in the tabs

# For best results, ask specific research questions rather than general topics.
# """)