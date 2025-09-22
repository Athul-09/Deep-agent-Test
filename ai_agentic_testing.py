# import asyncio
# import re
# import os
# import json
# import logging
# import shutil
# from time import time
# from typing import Optional, Dict, List, TypedDict, Annotated
# from langchain_ollama import ChatOllama
# from uncurl import parse_context
# import aiohttp
# import ast
# from dotenv import load_dotenv
# from langgraph.graph import StateGraph, END
# from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.tools import tool
# from langgraph.checkpoint.memory import MemorySaver

# load_dotenv()

# # Configure logging with UTF-8 encoding
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s',
#     handlers=[
#         logging.StreamHandler(),
#         logging.FileHandler("agentic_test_generator.log", encoding='utf-8')
#     ]
# )
# logger = logging.getLogger(__name__)

# # Optional GPU monitoring - will skip if not available
# try:
#     import pynvml
#     GPU_MONITORING = True
# except ImportError:
#     GPU_MONITORING = False
#     logger.warning("GPU monitoring disabled - install nvidia-ml-py for GPU monitoring")

# MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
# OLLAMA_HOST = os.getenv("BASE_URL", "http://127.0.0.1:11434")

# # GPU monitoring functions
# def get_gpu_memory_info():
#     """Get detailed GPU memory usage information"""
#     if not GPU_MONITORING:
#         return {"error": "GPU monitoring not available"}
    
#     try:
#         pynvml.nvmlInit()
#         device_count = pynvml.nvmlDeviceGetCount()
       
#         if device_count == 0:
#             return {"error": "No NVIDIA GPUs found"}
       
#         mem_info = []
#         for i in range(device_count):
#             handle = pynvml.nvmlDeviceGetHandleByIndex(i)
#             info = pynvml.nvmlDeviceGetMemoryInfo(handle)
#             device_name = pynvml.nvmlDeviceGetName(handle)
           
#             mem_info.append({
#                 "device_id": i,
#                 "device_name": device_name.decode('utf-8') if isinstance(device_name, bytes) else device_name,
#                 "total_mb": info.total / (1024 ** 2),
#                 "used_mb": info.used / (1024 ** 2),
#                 "free_mb": info.free / (1024 ** 2),
#                 "utilization": info.used / info.total * 100
#             })
       
#         pynvml.nvmlShutdown()
#         return mem_info
       
#     except Exception as e:
#         return {"error": f"GPU monitoring error: {str(e)}"}

# def log_gpu_status():
#     """Log current GPU memory status"""
#     if not GPU_MONITORING:
#         logger.info("GPU monitoring disabled")
#         return
        
#     try:
#         gpu_info = get_gpu_memory_info()
       
#         if "error" in gpu_info:
#             logger.warning(f"GPU monitoring failed: {gpu_info['error']}")
#             return
       
#         for gpu in gpu_info:
#             logger.info(
#                 f"GPU {gpu['device_id']} ({gpu['device_name']}): "
#                 f"{gpu['used_mb']:.1f}MB/{gpu['total_mb']:.1f}MB used "
#                 f"({gpu['utilization']:.1f}% utilization)"
#             )
           
#     except Exception as e:
#         logger.error(f"GPU status logging failed: {str(e)}")

# # State for the agent graph
# class TestGeneratorState(TypedDict):
#     curl_command: str
#     parsed_metadata: Optional[Dict]
#     api_analysis: Optional[Dict]
#     test_strategies: List[Dict]
#     generated_tests: Optional[str]
#     validation_results: Optional[Dict]
#     messages: List
#     iteration_count: int
#     max_iterations: int

# # Initialize LLM with better error handling
# try:
#     llm = ChatOllama(base_url=OLLAMA_HOST, model=MODEL_NAME, temperature=0.1, top_p=0.9)
#     logger.info(f"Initialized LLM: {MODEL_NAME} at {OLLAMA_HOST}")
# except Exception as e:
#     logger.error(f"Failed to initialize LLM: {str(e)}")
#     raise

# # Tools for the agents
# @tool
# def parse_curl_command(curl_command: str) -> Dict:
#     """Parse cURL command and extract metadata."""
#     try:
#         curl_command = curl_command.replace("--location", '')
#         curl_context = parse_context(curl_command)
#     except Exception as e:
#         logger.error(f"cURL parsing failed: {str(e)}")
#         return {"error": f"Failed to parse cURL: {str(e)}"}

#     method = curl_context.method.upper() if curl_context.method else "GET"
#     headers = dict(curl_context.headers) if curl_context.headers else {}
    
#     # Extract authentication info
#     header_keys = [k.lower() for k in headers.keys()]
#     has_access_token = "accesstoken" in header_keys or "authorization" in header_keys
#     has_refresh_token = "refreshtoken" in header_keys
    
#     # Analyze body
#     has_json_body = False
#     body_content = None
#     if hasattr(curl_context, 'data') and curl_context.data:
#         content_type = headers.get("Content-Type", "").lower()
#         if "application/json" in content_type:
#             has_json_body = True
#         else:
#             data_str = str(curl_context.data).strip()
#             if (data_str.startswith('{') and data_str.endswith('}')) or \
#                (data_str.startswith('[') and data_str.endswith(']')):
#                 has_json_body = True
#         body_content = curl_context.data

#     # Extract query parameters from URL if present
#     query_params = {}
#     try:
#         from urllib.parse import urlparse, parse_qs
#         parsed_url = urlparse(curl_context.url)
#         if parsed_url.query:
#             query_params = {k: v[0] if len(v) == 1 else v for k, v in parse_qs(parsed_url.query).items()}
#     except Exception as e:
#         logger.warning(f"Failed to parse query parameters: {str(e)}")

#     return {
#         "url": curl_context.url,
#         "method": method,
#         "headers": headers,
#         "body": body_content,
#         "has_access_token": has_access_token,
#         "has_refresh_token": has_refresh_token,
#         "has_json_body": has_json_body,
#         "query_params": query_params
#     }

# @tool
# def analyze_api_endpoint(metadata: Dict) -> Dict:
#     """Analyze API endpoint to determine testing strategies."""
#     analysis = {
#         "endpoint_type": "unknown",
#         "requires_auth": metadata.get("has_access_token", False) or metadata.get("has_refresh_token", False),
#         "has_body": metadata.get("has_json_body", False),
#         "method": metadata.get("method", "GET"),
#         "potential_vulnerabilities": [],
#         "test_categories": []
#     }
    
#     # Determine endpoint type
#     url = metadata.get("url", "").lower()
#     if any(x in url for x in ['/login', '/auth', '/token']):
#         analysis["endpoint_type"] = "authentication"
#     elif any(x in url for x in ['/user', '/profile']):
#         analysis["endpoint_type"] = "user_management"
#     elif any(x in url for x in ['/api/v', '/v1/', '/v2/']):
#         analysis["endpoint_type"] = "api"
    
#     # Identify test categories based on method and features
#     if analysis["method"] in ["POST", "PUT", "PATCH"]:
#         analysis["test_categories"].extend(["positive_creation", "negative_validation", "security_injection"])
#         if analysis["has_body"]:
#             analysis["test_categories"].extend(["malformed_payload", "missing_fields", "type_validation"])
    
#     if analysis["requires_auth"]:
#         analysis["test_categories"].extend(["auth_missing", "auth_invalid", "auth_expired"])
    
#     # Always add these categories
#     analysis["test_categories"].extend(["method_not_allowed", "content_type_validation"])
    
#     return analysis

# @tool
# def validate_test_code(code: str) -> Dict:
#     """Validate generated test code for syntax and completeness."""
#     validation_results = {
#         "syntax_valid": False,
#         "has_required_imports": False,
#         "has_test_class": False,
#         "test_functions_count": 0,
#         "missing_elements": [],
#         "suggestions": []
#     }
    
#     try:
#         # Parse the code
#         tree = ast.parse(code)
#         validation_results["syntax_valid"] = True
        
#         # Check for required imports
#         required_imports = ["requests", "pytest", "os", "json"]
#         imports_found = []
        
#         for node in ast.walk(tree):
#             if isinstance(node, ast.Import):
#                 for alias in node.names:
#                     imports_found.append(alias.name)
#             elif isinstance(node, ast.ImportFrom):
#                 if node.module:
#                     imports_found.append(node.module)
        
#         missing_imports = [imp for imp in required_imports if imp not in imports_found]
#         validation_results["has_required_imports"] = len(missing_imports) == 0
#         if missing_imports:
#             validation_results["missing_elements"].extend(missing_imports)
        
#         # Check for test class and functions
#         for node in ast.walk(tree):
#             if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
#                 validation_results["has_test_class"] = True
#             elif isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
#                 validation_results["test_functions_count"] += 1
        
#         if not validation_results["has_test_class"]:
#             validation_results["missing_elements"].append("test_class")
        
#         if validation_results["test_functions_count"] == 0:
#             validation_results["missing_elements"].append("test_functions")
        
#     except SyntaxError as e:
#         validation_results["syntax_valid"] = False
#         validation_results["suggestions"].append(f"Syntax error: {str(e)}")
    
#     return validation_results

# # Agent functions
# async def curl_parser_agent(state: TestGeneratorState) -> TestGeneratorState:
#     """Agent responsible for parsing cURL commands."""
#     logger.info("🔍 Parsing cURL command...")
    
#     parsed_result = parse_curl_command.invoke({"curl_command": state["curl_command"]})
    
#     if "error" in parsed_result:
#         state["messages"].append(AIMessage(content=f"Failed to parse cURL: {parsed_result['error']}"))
#         return state
    
#     state["parsed_metadata"] = parsed_result
#     state["messages"].append(AIMessage(content="✅ Successfully parsed cURL command"))
#     logger.info(f"Parsed metadata: {json.dumps(parsed_result, indent=2)}")
#     return state

# async def api_analyzer_agent(state: TestGeneratorState) -> TestGeneratorState:
#     """Agent responsible for analyzing API characteristics."""
#     logger.info("🎯 Analyzing API endpoint...")
    
#     if not state["parsed_metadata"]:
#         state["messages"].append(AIMessage(content="❌ No parsed metadata available for analysis"))
#         return state
    
#     analysis_result = analyze_api_endpoint.invoke({"metadata": state["parsed_metadata"]})
#     state["api_analysis"] = analysis_result
    
#     # Generate intelligent test strategies based on analysis
#     strategies = []
    
#     for category in analysis_result["test_categories"]:
#         if category == "positive_creation":
#             strategies.append({
#                 "type": "positive",
#                 "status_code": [200, 201],
#                 "description": "Valid request with all required parameters",
#                 "priority": "high"
#             })
#         elif category == "auth_missing":
#             strategies.append({
#                 "type": "negative",
#                 "status_code": [401],
#                 "description": "Request without authentication tokens",
#                 "priority": "high"
#             })
#         elif category == "malformed_payload":
#             strategies.append({
#                 "type": "negative",
#                 "status_code": [400],
#                 "description": "Request with malformed JSON payload",
#                 "priority": "medium"
#             })
#         elif category == "method_not_allowed":
#             strategies.append({
#                 "type": "negative",
#                 "status_code": [405],
#                 "description": "Request with incorrect HTTP method",
#                 "priority": "low"
#             })
    
#     state["test_strategies"] = strategies
#     state["messages"].append(AIMessage(content=f"✅ Analyzed endpoint: {analysis_result['endpoint_type']} with {len(strategies)} test strategies"))
#     logger.info(f"Generated {len(strategies)} test strategies")
#     return state

# async def test_generator_agent(state: TestGeneratorState) -> TestGeneratorState:
#     """Agent responsible for generating test code."""
#     logger.info("🧪 Generating test code...")
    
#     if not state["api_analysis"] or not state["test_strategies"]:
#         error_msg = "❌ Missing analysis data for test generation"
#         state["messages"].append(AIMessage(content=error_msg))
#         logger.error(error_msg)
#         return state
    
#     # Create intelligent prompt based on analysis
#     system_prompt = """You are an expert QA automation engineer. Generate comprehensive pytest test code based on the API analysis and test strategies provided.

# CRITICAL REQUIREMENTS:
# 1. Generate ONLY executable Python code - no explanations, no markdown
# 2. Include ALL necessary imports at the top
# 3. Use pytest class-based structure with TestAPI class
# 4. Implement each test strategy as a separate test method
# 5. Use proper assertions and error handling
# 6. Use environment variables for sensitive data with os.getenv()
# 7. Return ONLY the Python code, nothing else

# Required structure:
# - Import statements first
# - TestAPI class
# - test_* methods for each strategy
# - Proper HTTP status code assertions"""
    
#     human_prompt = f"""Generate pytest code for:

# URL: {state['parsed_metadata']['url']}
# Method: {state['parsed_metadata']['method']}
# Headers: {json.dumps(state['parsed_metadata']['headers'], indent=2)}
# Body: {state['parsed_metadata']['body']}
# Requires Auth: {state['api_analysis']['requires_auth']}

# Test Strategies to implement:
# {json.dumps(state['test_strategies'], indent=2)}

# Generate complete working pytest code with proper test methods like test_200_valid_request, test_401_no_auth, etc.
# RETURN ONLY PYTHON CODE - NO MARKDOWN, NO EXPLANATIONS."""
    
#     try:
#         messages = [
#             SystemMessage(content=system_prompt),
#             HumanMessage(content=human_prompt)
#         ]
        
#         logger.info("Sending request to LLM...")
#         response = await llm.ainvoke(messages)
        
#         if not response or not response.content:
#             error_msg = "❌ LLM returned empty response"
#             state["messages"].append(AIMessage(content=error_msg))
#             logger.error(error_msg)
#             return state
        
#         code = response.content.strip()
#         logger.info(f"LLM response length: {len(code)} characters")
#         logger.debug(f"Raw LLM response: {code[:200]}...")
        
#         # Clean up code blocks if present
#         if "```python" in code:
#             code = code.split("```python")[1].split("```")[0].strip()
#         elif "```" in code:
#             code = code.replace("```", "").strip()
        
#         if not code:
#             error_msg = "❌ No valid code found in LLM response"
#             state["messages"].append(AIMessage(content=error_msg))
#             logger.error(error_msg)
#             return state
        
#         state["generated_tests"] = code
#         state["messages"].append(AIMessage(content="✅ Generated test code successfully"))
#         logger.info("Test code generated successfully")
        
#     except Exception as e:
#         error_msg = f"❌ Test generation failed: {str(e)}"
#         state["messages"].append(AIMessage(content=error_msg))
#         logger.error(error_msg, exc_info=True)
    
#     return state

# async def validation_agent(state: TestGeneratorState) -> TestGeneratorState:
#     """Agent responsible for validating generated test code."""
#     logger.info("✅ Validating generated test code...")
    
#     if not state["generated_tests"]:
#         error_msg = "❌ No test code to validate"
#         state["messages"].append(AIMessage(content=error_msg))
#         logger.error(error_msg)
#         return state
    
#     validation_result = validate_test_code.invoke({"code": state["generated_tests"]})
#     state["validation_results"] = validation_result
    
#     if validation_result["syntax_valid"] and len(validation_result["missing_elements"]) == 0:
#         state["messages"].append(AIMessage(content="✅ Test code validation passed"))
#         logger.info("Validation passed successfully")
#     else:
#         issues = ", ".join(validation_result["missing_elements"])
#         state["messages"].append(AIMessage(content=f"⚠️ Validation issues found: {issues}"))
#         logger.warning(f"Validation issues: {issues}")
    
#     return state

# async def refinement_agent(state: TestGeneratorState) -> TestGeneratorState:
#     """Agent responsible for refining test code based on validation results."""
#     logger.info("🔧 Refining test code...")
    
#     if not state["validation_results"] or not state["generated_tests"]:
#         return state
    
#     validation = state["validation_results"]
    
#     # If validation passed, no refinement needed
#     if validation["syntax_valid"] and len(validation["missing_elements"]) == 0:
#         return state
    
#     # Generate refinement prompt
#     refinement_prompt = f"""Fix the following Python code issues:

# Issues found:
# - Missing elements: {validation.get('missing_elements', [])}
# - Suggestions: {validation.get('suggestions', [])}

# Current code:
# {state['generated_tests']}

# Fix all issues and return the corrected complete Python code. RETURN ONLY PYTHON CODE."""
    
#     try:
#         response = await llm.ainvoke([HumanMessage(content=refinement_prompt)])
#         refined_code = response.content.strip()
        
#         # Clean up code blocks
#         if "```python" in refined_code:
#             refined_code = refined_code.split("```python")[1].split("```")[0].strip()
#         elif "```" in refined_code:
#             refined_code = refined_code.replace("```", "").strip()
        
#         state["generated_tests"] = refined_code
#         state["messages"].append(AIMessage(content="🔧 Test code refined"))
#         logger.info("Test code refined successfully")
        
#     except Exception as e:
#         error_msg = f"❌ Refinement failed: {str(e)}"
#         state["messages"].append(AIMessage(content=error_msg))
#         logger.error(error_msg)
    
#     return state

# def should_continue(state: TestGeneratorState) -> str:
#     """Determine if the workflow should continue or end."""
#     if state["iteration_count"] >= state["max_iterations"]:
#         logger.info("Max iterations reached, ending workflow")
#         return END
    
#     if not state["validation_results"]:
#         logger.info("No validation results, ending workflow")
#         return END
    
#     validation = state["validation_results"]
#     if validation["syntax_valid"] and len(validation["missing_elements"]) == 0:
#         logger.info("Validation passed, ending workflow")
#         return END
    
#     # If we have issues and haven't exceeded max iterations, try to refine
#     state["iteration_count"] += 1
#     logger.info(f"Validation issues found, proceeding to refinement (iteration {state['iteration_count']})")
#     return "refine"

# # Build the workflow graph
# def create_test_generator_workflow():
#     workflow = StateGraph(TestGeneratorState)
    
#     # Add nodes
#     workflow.add_node("parse", curl_parser_agent)
#     workflow.add_node("analyze", api_analyzer_agent)
#     workflow.add_node("generate", test_generator_agent)
#     workflow.add_node("validate", validation_agent)
#     workflow.add_node("refine", refinement_agent)
    
#     # Add edges
#     workflow.set_entry_point("parse")
#     workflow.add_edge("parse", "analyze")
#     workflow.add_edge("analyze", "generate")
#     workflow.add_edge("generate", "validate")
    
#     # Add conditional edges
#     workflow.add_conditional_edges(
#         "validate",
#         should_continue,
#         {
#             END: END,
#             "refine": "refine"
#         }
#     )
    
#     workflow.add_conditional_edges(
#         "refine", 
#         should_continue,
#         {
#             END: END,
#             "refine": "validate"  # After refinement, go back to validation
#         }
#     )
    
#     # Compile the workflow
#     memory = MemorySaver()
#     app = workflow.compile(checkpointer=memory)
#     return app

# # Utility functions
# def save_code_to_file(code: str, filename: str) -> bool:
#     """Save generated code to file."""
#     try:
#         os.makedirs(os.path.dirname(filename), exist_ok=True)
#         with open(filename, "w", encoding="utf-8") as f:
#             f.write(code)
#         logger.info(f"Saved test code to {filename}")
#         return True
#     except IOError as e:
#         logger.error(f"File save failed: {str(e)}")
#         return False

# def write_env_file(file_path: str, env_vars: Dict[str, str]):
#     """Write environment variables to .env file."""
#     with open(file_path, 'w') as f:
#         for key, value in env_vars.items():
#             f.write(f"{key}={value}\n")

# def generate_readme(readme_path: str):
#     """Generate README file."""
#     readme_content = """# API Test Automation (Generated by Agentic System)

# ## Installation

# ```bash
# pip install requests
# pip install pytest
# pip install python-dotenv
# ```

# ## Environment Setup

# 1. Copy `.env` file and update with your actual tokens
# 2. Run tests: `pytest -v`

# ## Test Structure

# Tests are automatically generated using an agentic approach that:
# - Analyzes your API endpoint
# - Determines appropriate test strategies
# - Generates comprehensive test scenarios
# - Validates and refines the test code

# """
#     with open(readme_path, 'w') as f:
#         f.write(readme_content)

# async def main(curl_command: str, output_dir: str = "generated_tests"):
#     """Main function to run the agentic test generator."""
#     # Setup output directory
#     if os.path.exists(output_dir):
#         shutil.rmtree(output_dir)
#     os.makedirs(output_dir, exist_ok=True)
    
#     # Create environment file
#     env_data = {
#         "ACCESS_TOKEN": "your_access_token_here",
#         "REFRESH_TOKEN": "your_refresh_token_here"
#     }
#     write_env_file(f"{output_dir}/.env", env_data)
#     generate_readme(f"{output_dir}/README.md")
    
#     # Log GPU status if available
#     log_gpu_status()
    
#     # Test LLM connection first
#     try:
#         logger.info("Testing LLM connection...")
#         test_response = await llm.ainvoke([HumanMessage(content="Hello, are you working?")])
#         logger.info(f"LLM connection test successful: {test_response.content[:50]}...")
#     except Exception as e:
#         logger.error(f"LLM connection test failed: {str(e)}")
#         print(f"Error: Cannot connect to LLM at {OLLAMA_HOST}. Please check if Ollama is running and accessible.")
#         return
    
#     # Initialize the workflow
#     app = create_test_generator_workflow()
    
#     # Initial state
#     initial_state = TestGeneratorState(
#         curl_command=curl_command,
#         parsed_metadata=None,
#         api_analysis=None,
#         test_strategies=[],
#         generated_tests=None,
#         validation_results=None,
#         messages=[],
#         iteration_count=0,
#         max_iterations=3
#     )
    
#     logger.info("Starting agentic test generation...")
#     start_time = time()
    
#     try:
#         # Run the workflow
#         final_state = await app.ainvoke(
#             initial_state,
#             config={"configurable": {"thread_id": "test_generation_session"}}
#         )
        
#         # Save the results
#         if final_state["generated_tests"]:
#             output_file = os.path.join(output_dir, "pytest_scenarios.py")
#             success = save_code_to_file(final_state["generated_tests"], output_file)
            
#             if success:
#                 logger.info(f"Test generation completed in {time() - start_time:.2f}s")
#                 logger.info(f"Output saved to: {output_file}")
                
#                 # Print summary
#                 print("\n" + "="*50)
#                 print("AGENTIC TEST GENERATION COMPLETE")
#                 print("="*50)
                
#                 for message in final_state["messages"]:
#                     print(f"  {message.content}")
                
#                 if final_state["validation_results"]:
#                     val = final_state["validation_results"]
#                     print(f"\nFinal validation:")
#                     print(f"  - Syntax valid: {val['syntax_valid']}")
#                     print(f"  - Test functions: {val['test_functions_count']}")
#                     print(f"  - Missing elements: {val['missing_elements']}")
                
#                 print(f"\nFiles generated in '{output_dir}':")
#                 print(f"  - pytest_scenarios.py (main test file)")
#                 print(f"  - .env (environment variables)")
#                 print(f"  - README.md (instructions)")
                
#             else:
#                 logger.error("Failed to save generated test code")
#         else:
#             logger.error("No test code was generated")
#             print("\nError: No test code was generated. Check the logs for details.")
            
#             # Print debug info
#             if final_state.get("messages"):
#                 print("\nAgent messages:")
#                 for msg in final_state["messages"]:
#                     print(f"  - {msg.content}")
            
#     except Exception as e:
#         logger.error(f"Workflow execution failed: {str(e)}", exc_info=True)
#         print(f"\nError: Workflow execution failed: {str(e)}")
#         raise

# # Example usage
# if __name__ == "__main__":
#     # Example cURL command
#     example_curl = """curl -X POST 'https://api.example.com/users' \
# -H 'Content-Type: application/json' \
# -H 'Authorization: Bearer your-token' \
# -d '{"name": {"value":"John Doe","descrption":"it should be letters only no numbers","required":"true"}, "email": "john@example.com"}'"""
    
#     asyncio.run(main(example_curl))
#BELOW WITH FIELD SPECIFIC TEST CASES 

import asyncio
import re
import os
import json
import logging
import shutil
from time import time
from typing import Optional, Dict, List, TypedDict, Annotated
from langchain_ollama import ChatOllama
from uncurl import parse_context
import aiohttp
import ast
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# Configure logging with UTF-8 encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("agentic_test_generator.log", encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

# Optional GPU monitoring - will skip if not available
try:
    import pynvml
    GPU_MONITORING = True
except ImportError:
    GPU_MONITORING = False
    logger.warning("GPU monitoring disabled - install nvidia-ml-py for GPU monitoring")

MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
OLLAMA_HOST = os.getenv("BASE_URL", "http://127.0.0.1:11434")

# GPU monitoring functions
def get_gpu_memory_info():
    """Get detailed GPU memory usage information"""
    if not GPU_MONITORING:
        return {"error": "GPU monitoring not available"}
    
    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
       
        if device_count == 0:
            return {"error": "No NVIDIA GPUs found"}
       
        mem_info = []
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            device_name = pynvml.nvmlDeviceGetName(handle)
           
            mem_info.append({
                "device_id": i,
                "device_name": device_name.decode('utf-8') if isinstance(device_name, bytes) else device_name,
                "total_mb": info.total / (1024 ** 2),
                "used_mb": info.used / (1024 ** 2),
                "free_mb": info.free / (1024 ** 2),
                "utilization": info.used / info.total * 100
            })
       
        pynvml.nvmlShutdown()
        return mem_info
       
    except Exception as e:
        return {"error": f"GPU monitoring error: {str(e)}"}

def log_gpu_status():
    """Log current GPU memory status"""
    if not GPU_MONITORING:
        logger.info("GPU monitoring disabled")
        return
        
    try:
        gpu_info = get_gpu_memory_info()
       
        if "error" in gpu_info:
            logger.warning(f"GPU monitoring failed: {gpu_info['error']}")
            return
       
        for gpu in gpu_info:
            logger.info(
                f"GPU {gpu['device_id']} ({gpu['device_name']}): "
                f"{gpu['used_mb']:.1f}MB/{gpu['total_mb']:.1f}MB used "
                f"({gpu['utilization']:.1f}% utilization)"
            )
           
    except Exception as e:
        logger.error(f"GPU status logging failed: {str(e)}")

# State for the agent graph
class TestGeneratorState(TypedDict):
    curl_command: str
    parsed_metadata: Optional[Dict]
    field_analysis: Optional[Dict]  # NEW: Field-specific analysis
    api_analysis: Optional[Dict]
    test_strategies: List[Dict]
    generated_tests: Optional[str]
    validation_results: Optional[Dict]
    messages: List
    iteration_count: int
    max_iterations: int

# Initialize LLM with better error handling
try:
    llm = ChatOllama(base_url=OLLAMA_HOST, model=MODEL_NAME, temperature=0.1, top_p=0.9)
    logger.info(f"Initialized LLM: {MODEL_NAME} at {OLLAMA_HOST}")
except Exception as e:
    logger.error(f"Failed to initialize LLM: {str(e)}")
    raise

# Tools for the agents
@tool
def parse_curl_command(curl_command: str) -> Dict:
    """Parse cURL command and extract metadata."""
    try:
        curl_command = curl_command.replace("--location", '')
        curl_context = parse_context(curl_command)
    except Exception as e:
        logger.error(f"cURL parsing failed: {str(e)}")
        return {"error": f"Failed to parse cURL: {str(e)}"}

    method = curl_context.method.upper() if curl_context.method else "GET"
    headers = dict(curl_context.headers) if curl_context.headers else {}
    
    # Extract authentication info
    header_keys = [k.lower() for k in headers.keys()]
    has_access_token = "accesstoken" in header_keys or "authorization" in header_keys
    has_refresh_token = "refreshtoken" in header_keys
    
    # Analyze body
    has_json_body = False
    body_content = None
    parsed_body = None
    if hasattr(curl_context, 'data') and curl_context.data:
        content_type = headers.get("Content-Type", "").lower()
        if "application/json" in content_type:
            has_json_body = True
        else:
            data_str = str(curl_context.data).strip()
            if (data_str.startswith('{') and data_str.endswith('}')) or \
               (data_str.startswith('[') and data_str.endswith(']')):
                has_json_body = True
        
        body_content = curl_context.data
        
        # Try to parse JSON body for field analysis
        try:
            if isinstance(body_content, str):
                parsed_body = json.loads(body_content)
            elif hasattr(body_content, 'decode'):
                parsed_body = json.loads(body_content.decode())
            else:
                parsed_body = body_content
        except (json.JSONDecodeError, AttributeError):
            logger.warning("Failed to parse body as JSON for field analysis")
            parsed_body = None

    # Extract query parameters from URL if present
    query_params = {}
    try:
        from urllib.parse import urlparse, parse_qs
        parsed_url = urlparse(curl_context.url)
        if parsed_url.query:
            query_params = {k: v[0] if len(v) == 1 else v for k, v in parse_qs(parsed_url.query).items()}
    except Exception as e:
        logger.warning(f"Failed to parse query parameters: {str(e)}")

    return {
        "url": curl_context.url,
        "method": method,
        "headers": headers,
        "body": body_content,
        "parsed_body": parsed_body,  # NEW: Parsed JSON body
        "has_access_token": has_access_token,
        "has_refresh_token": has_refresh_token,
        "has_json_body": has_json_body,
        "query_params": query_params
    }

@tool
def analyze_field_validations(parsed_body: Dict) -> Dict:
    """NEW: Analyze field validations and descriptions from JSON body."""
    if not parsed_body:
        return {"fields": []}
    
    field_analysis = {"fields": []}
    
    def analyze_field(field_name, field_data, parent_path=""):
        field_info = {
            "name": field_name,
            "full_path": f"{parent_path}.{field_name}" if parent_path else field_name,
            "validation_rules": [],
            "test_cases": []
        }
        
        if isinstance(field_data, dict):
            # Check for validation metadata
            value = field_data.get("value")
            description = field_data.get("description") or field_data.get("descrption")  # Handle typo
            required = field_data.get("required")
            
            field_info["value"] = value
            field_info["description"] = description
            field_info["required"] = str(required).lower() == "true" if required else False
            
            # Extract validation rules from description
            if description:
                desc_lower = description.lower()
                
                # Letters only validation
                if "letters only" in desc_lower or "alphabetic" in desc_lower:
                    field_info["validation_rules"].append("letters_only")
                    field_info["test_cases"].extend([
                        {"type": "negative", "value": "John123", "expected_error": "should contain letters only"},
                        {"type": "negative", "value": "John@Doe", "expected_error": "should contain letters only"},
                        {"type": "negative", "value": "123", "expected_error": "should contain letters only"},
                        {"type": "positive", "value": "John Doe", "description": "valid letters only"}
                    ])
                
                # Numbers only validation
                if "numbers only" in desc_lower or "numeric" in desc_lower:
                    field_info["validation_rules"].append("numbers_only")
                    field_info["test_cases"].extend([
                        {"type": "negative", "value": "abc123", "expected_error": "should contain numbers only"},
                        {"type": "positive", "value": "12345", "description": "valid numbers only"}
                    ])
                
                # Email validation
                if "email" in desc_lower:
                    field_info["validation_rules"].append("email_format")
                    field_info["test_cases"].extend([
                        {"type": "negative", "value": "invalid-email", "expected_error": "invalid email format"},
                        {"type": "negative", "value": "test@", "expected_error": "invalid email format"},
                        {"type": "positive", "value": "valid@example.com", "description": "valid email"}
                    ])
                
                # Length validations
                if "min" in desc_lower and "length" in desc_lower:
                    min_match = re.search(r'min(?:imum)?\s*(?:length\s*)?(?:is\s*)?(\d+)', desc_lower)
                    if min_match:
                        min_len = int(min_match.group(1))
                        field_info["validation_rules"].append(f"min_length_{min_len}")
                        field_info["test_cases"].extend([
                            {"type": "negative", "value": "x" * (min_len - 1), "expected_error": f"minimum length {min_len}"},
                            {"type": "positive", "value": "x" * min_len, "description": f"valid minimum length"}
                        ])
                
                if "max" in desc_lower and "length" in desc_lower:
                    max_match = re.search(r'max(?:imum)?\s*(?:length\s*)?(?:is\s*)?(\d+)', desc_lower)
                    if max_match:
                        max_len = int(max_match.group(1))
                        field_info["validation_rules"].append(f"max_length_{max_len}")
                        field_info["test_cases"].extend([
                            {"type": "negative", "value": "x" * (max_len + 1), "expected_error": f"maximum length {max_len}"},
                            {"type": "positive", "value": "x" * max_len, "description": f"valid maximum length"}
                        ])
            
            # Required field tests
            if field_info["required"]:
                field_info["test_cases"].extend([
                    {"type": "negative", "value": None, "expected_error": "field is required"},
                    {"type": "negative", "value": "", "expected_error": "field is required"}
                ])
            
            # Recursively analyze nested objects
            for key, val in field_data.items():
                if key not in ["value", "description", "descrption", "required"] and isinstance(val, dict):
                    nested_field = analyze_field(key, val, field_info["full_path"])
                    field_analysis["fields"].append(nested_field)
        
        elif isinstance(field_data, str) and field_name == "email":
            # Handle direct email field
            field_info["value"] = field_data
            field_info["validation_rules"].append("email_format")
            field_info["test_cases"].extend([
                {"type": "negative", "value": "invalid-email", "expected_error": "invalid email format"},
                {"type": "positive", "value": "valid@example.com", "description": "valid email"}
            ])
        
        return field_info
    
    # Analyze top-level fields
    for field_name, field_data in parsed_body.items():
        field_info = analyze_field(field_name, field_data)
        field_analysis["fields"].append(field_info)
    
    return field_analysis

@tool
def analyze_api_endpoint(metadata: Dict) -> Dict:
    """Analyze API endpoint to determine testing strategies."""
    analysis = {
        "endpoint_type": "unknown",
        "requires_auth": metadata.get("has_access_token", False) or metadata.get("has_refresh_token", False),
        "has_body": metadata.get("has_json_body", False),
        "method": metadata.get("method", "GET"),
        "potential_vulnerabilities": [],
        "test_categories": []
    }
    
    # Determine endpoint type
    url = metadata.get("url", "").lower()
    if any(x in url for x in ['/login', '/auth', '/token']):
        analysis["endpoint_type"] = "authentication"
    elif any(x in url for x in ['/user', '/profile']):
        analysis["endpoint_type"] = "user_management"
    elif any(x in url for x in ['/api/v', '/v1/', '/v2/']):
        analysis["endpoint_type"] = "api"
    
    # Identify test categories based on method and features
    if analysis["method"] in ["POST", "PUT", "PATCH"]:
        analysis["test_categories"].extend(["positive_creation", "negative_validation", "security_injection"])
        if analysis["has_body"]:
            analysis["test_categories"].extend(["malformed_payload", "missing_fields", "type_validation"])
    
    if analysis["requires_auth"]:
        analysis["test_categories"].extend(["auth_missing", "auth_invalid", "auth_expired"])
    
    # Always add these categories
    analysis["test_categories"].extend(["method_not_allowed", "content_type_validation"])
    
    return analysis

@tool
def validate_test_code(code: str) -> Dict:
    """Validate generated test code for syntax and completeness."""
    validation_results = {
        "syntax_valid": False,
        "has_required_imports": False,
        "has_test_class": False,
        "test_functions_count": 0,
        "missing_elements": [],
        "suggestions": []
    }
    
    try:
        # Parse the code
        tree = ast.parse(code)
        validation_results["syntax_valid"] = True
        
        # Check for required imports
        required_imports = ["requests", "pytest", "os", "json"]
        imports_found = []
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports_found.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports_found.append(node.module)
        
        missing_imports = [imp for imp in required_imports if imp not in imports_found]
        validation_results["has_required_imports"] = len(missing_imports) == 0
        if missing_imports:
            validation_results["missing_elements"].extend(missing_imports)
        
        # Check for test class and functions
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                validation_results["has_test_class"] = True
            elif isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                validation_results["test_functions_count"] += 1
        
        if not validation_results["has_test_class"]:
            validation_results["missing_elements"].append("test_class")
        
        if validation_results["test_functions_count"] == 0:
            validation_results["missing_elements"].append("test_functions")
        
    except SyntaxError as e:
        validation_results["syntax_valid"] = False
        validation_results["suggestions"].append(f"Syntax error: {str(e)}")
    
    return validation_results

# Agent functions
async def curl_parser_agent(state: TestGeneratorState) -> TestGeneratorState:
    """Agent responsible for parsing cURL commands."""
    logger.info("🔍 Parsing cURL command...")
    
    parsed_result = parse_curl_command.invoke({"curl_command": state["curl_command"]})
    
    if "error" in parsed_result:
        state["messages"].append(AIMessage(content=f"Failed to parse cURL: {parsed_result['error']}"))
        return state
    
    state["parsed_metadata"] = parsed_result
    state["messages"].append(AIMessage(content="✅ Successfully parsed cURL command"))
    logger.info(f"Parsed metadata: {json.dumps(parsed_result, indent=2)}")
    return state

async def field_analyzer_agent(state: TestGeneratorState) -> TestGeneratorState:
    """NEW: Agent responsible for analyzing field validations."""
    logger.info("🔍 Analyzing field validations...")
    
    if not state["parsed_metadata"] or not state["parsed_metadata"].get("parsed_body"):
        state["messages"].append(AIMessage(content="⚠️ No JSON body found for field analysis"))
        state["field_analysis"] = {"fields": []}
        return state
    
    field_analysis = analyze_field_validations.invoke({
        "parsed_body": state["parsed_metadata"]["parsed_body"]
    })
    
    state["field_analysis"] = field_analysis
    
    total_test_cases = sum(len(field.get("test_cases", [])) for field in field_analysis["fields"])
    state["messages"].append(AIMessage(content=f"✅ Analyzed {len(field_analysis['fields'])} fields with {total_test_cases} validation test cases"))
    logger.info(f"Field analysis: {json.dumps(field_analysis, indent=2)}")
    return state

async def api_analyzer_agent(state: TestGeneratorState) -> TestGeneratorState:
    """Agent responsible for analyzing API characteristics."""
    logger.info("🎯 Analyzing API endpoint...")
    
    if not state["parsed_metadata"]:
        state["messages"].append(AIMessage(content="❌ No parsed metadata available for analysis"))
        return state
    
    analysis_result = analyze_api_endpoint.invoke({"metadata": state["parsed_metadata"]})
    state["api_analysis"] = analysis_result
    
    # Generate intelligent test strategies based on analysis
    strategies = []
    
    for category in analysis_result["test_categories"]:
        if category == "positive_creation":
            strategies.append({
                "type": "positive",
                "status_code": [200, 201],
                "description": "Valid request with all required parameters",
                "priority": "high"
            })
        elif category == "auth_missing":
            strategies.append({
                "type": "negative",
                "status_code": [401],
                "description": "Request without authentication tokens",
                "priority": "high"
            })
        elif category == "malformed_payload":
            strategies.append({
                "type": "negative",
                "status_code": [400],
                "description": "Request with malformed JSON payload",
                "priority": "medium"
            })
        elif category == "method_not_allowed":
            strategies.append({
                "type": "negative",
                "status_code": [405],
                "description": "Request with incorrect HTTP method",
                "priority": "low"
            })
    
    # Add field-specific strategies
    if state.get("field_analysis") and state["field_analysis"]["fields"]:
        strategies.append({
            "type": "field_validation",
            "status_code": [400, 422],
            "description": "Field validation tests based on descriptions and requirements",
            "priority": "high"
        })
    
    state["test_strategies"] = strategies
    state["messages"].append(AIMessage(content=f"✅ Analyzed endpoint: {analysis_result['endpoint_type']} with {len(strategies)} test strategies"))
    logger.info(f"Generated {len(strategies)} test strategies")
    return state

async def test_generator_agent(state: TestGeneratorState) -> TestGeneratorState:
    """Agent responsible for generating test code."""
    logger.info("🧪 Generating test code...")
    
    if not state["api_analysis"] or not state["test_strategies"]:
        error_msg = "❌ Missing analysis data for test generation"
        state["messages"].append(AIMessage(content=error_msg))
        logger.error(error_msg)
        return state
    
    # Create intelligent prompt based on analysis
    system_prompt = """You are an expert QA automation engineer. Generate comprehensive pytest test code based on the API analysis, test strategies, and field validation rules provided.

CRITICAL REQUIREMENTS:
1. Generate ONLY executable Python code - no explanations, no markdown
2. Include ALL necessary imports at the top
3. Use pytest class-based structure with TestAPI class
4. Implement each test strategy as a separate test method
5. Generate specific field validation tests based on the field analysis
6. Use proper assertions and error handling
7. Use environment variables for sensitive data with os.getenv()
8. Return ONLY the Python code, nothing else

Required structure:
- Import statements first
- TestAPI class
- test_* methods for each strategy AND field validation
- Proper HTTP status code assertions
- Field-specific validation tests with descriptive names

For field validation tests, create methods like:
- test_field_name_letters_only_validation()
- test_field_name_required_validation()
- test_field_name_email_format_validation()
etc."""
    
    # Build detailed field information for the prompt
    field_details = ""
    if state.get("field_analysis") and state["field_analysis"]["fields"]:
        field_details = "\n\nFIELD VALIDATION DETAILS:\n"
        for field in state["field_analysis"]["fields"]:
            field_details += f"\nField: {field['name']}\n"
            field_details += f"  - Required: {field.get('required', False)}\n"
            field_details += f"  - Description: {field.get('description', 'N/A')}\n"
            field_details += f"  - Validation Rules: {field.get('validation_rules', [])}\n"
            field_details += f"  - Test Cases: {json.dumps(field.get('test_cases', []), indent=4)}\n"
    
    human_prompt = f"""Generate pytest code for:

URL: {state['parsed_metadata']['url']}
Method: {state['parsed_metadata']['method']}
Headers: {json.dumps(state['parsed_metadata']['headers'], indent=2)}
Body: {json.dumps(state['parsed_metadata']['parsed_body'], indent=2)}
Requires Auth: {state['api_analysis']['requires_auth']}

Test Strategies to implement:
{json.dumps(state['test_strategies'], indent=2)}

{field_details}

Generate complete working pytest code with:
1. Basic API test methods (test_200_valid_request, test_401_no_auth, etc.)
2. Field validation test methods for each field's validation rules
3. Proper test data variations for positive and negative cases
4. Clear assertion messages

RETURN ONLY PYTHON CODE - NO MARKDOWN, NO EXPLANATIONS."""
    
    try:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ]
        
        logger.info("Sending request to LLM...")
        response = await llm.ainvoke(messages)
        
        if not response or not response.content:
            error_msg = "❌ LLM returned empty response"
            state["messages"].append(AIMessage(content=error_msg))
            logger.error(error_msg)
            return state
        
        code = response.content.strip()
        logger.info(f"LLM response length: {len(code)} characters")
        logger.debug(f"Raw LLM response: {code[:200]}...")
        
        # Clean up code blocks if present
        if "```python" in code:
            code = code.split("```python")[1].split("```")[0].strip()
        elif "```" in code:
            code = code.replace("```", "").strip()
        
        if not code:
            error_msg = "❌ No valid code found in LLM response"
            state["messages"].append(AIMessage(content=error_msg))
            logger.error(error_msg)
            return state
        
        state["generated_tests"] = code
        state["messages"].append(AIMessage(content="✅ Generated test code with field validations successfully"))
        logger.info("Test code generated successfully")
        
    except Exception as e:
        error_msg = f"❌ Test generation failed: {str(e)}"
        state["messages"].append(AIMessage(content=error_msg))
        logger.error(error_msg, exc_info=True)
    
    return state

async def validation_agent(state: TestGeneratorState) -> TestGeneratorState:
    """Agent responsible for validating generated test code."""
    logger.info("✅ Validating generated test code...")
    
    if not state["generated_tests"]:
        error_msg = "❌ No test code to validate"
        state["messages"].append(AIMessage(content=error_msg))
        logger.error(error_msg)
        return state
    
    validation_result = validate_test_code.invoke({"code": state["generated_tests"]})
    state["validation_results"] = validation_result
    
    if validation_result["syntax_valid"] and len(validation_result["missing_elements"]) == 0:
        state["messages"].append(AIMessage(content="✅ Test code validation passed"))
        logger.info("Validation passed successfully")
    else:
        issues = ", ".join(validation_result["missing_elements"])
        state["messages"].append(AIMessage(content=f"⚠️ Validation issues found: {issues}"))
        logger.warning(f"Validation issues: {issues}")
    
    return state

async def refinement_agent(state: TestGeneratorState) -> TestGeneratorState:
    """Agent responsible for refining test code based on validation results."""
    logger.info("🔧 Refining test code...")
    
    if not state["validation_results"] or not state["generated_tests"]:
        return state
    
    validation = state["validation_results"]
    
    # If validation passed, no refinement needed
    if validation["syntax_valid"] and len(validation["missing_elements"]) == 0:
        return state
    
    # Generate refinement prompt
    refinement_prompt = f"""Fix the following Python code issues:

Issues found:
- Missing elements: {validation.get('missing_elements', [])}
- Suggestions: {validation.get('suggestions', [])}

Current code:
{state['generated_tests']}

Fix all issues and return the corrected complete Python code. RETURN ONLY PYTHON CODE."""
    
    try:
        response = await llm.ainvoke([HumanMessage(content=refinement_prompt)])
        refined_code = response.content.strip()
        
        # Clean up code blocks
        if "```python" in refined_code:
            refined_code = refined_code.split("```python")[1].split("```")[0].strip()
        elif "```" in refined_code:
            refined_code = refined_code.replace("```", "").strip()
        
        state["generated_tests"] = refined_code
        state["messages"].append(AIMessage(content="🔧 Test code refined"))
        logger.info("Test code refined successfully")
        
    except Exception as e:
        error_msg = f"❌ Refinement failed: {str(e)}"
        state["messages"].append(AIMessage(content=error_msg))
        logger.error(error_msg)
    
    return state

def should_continue(state: TestGeneratorState) -> str:
    """Determine if the workflow should continue or end."""
    if state["iteration_count"] >= state["max_iterations"]:
        logger.info("Max iterations reached, ending workflow")
        return END
    
    if not state["validation_results"]:
        logger.info("No validation results, ending workflow")
        return END
    
    validation = state["validation_results"]
    if validation["syntax_valid"] and len(validation["missing_elements"]) == 0:
        logger.info("Validation passed, ending workflow")
        return END
    
    # If we have issues and haven't exceeded max iterations, try to refine
    state["iteration_count"] += 1
    logger.info(f"Validation issues found, proceeding to refinement (iteration {state['iteration_count']})")
    return "refine"

# Build the workflow graph
def create_test_generator_workflow():
    workflow = StateGraph(TestGeneratorState)
    
    # Add nodes
    workflow.add_node("parse", curl_parser_agent)
    workflow.add_node("field_analyze", field_analyzer_agent)  # NEW: Field analysis
    workflow.add_node("analyze", api_analyzer_agent)
    workflow.add_node("generate", test_generator_agent)
    workflow.add_node("validate", validation_agent)
    workflow.add_node("refine", refinement_agent)
    
    # Add edges
    workflow.set_entry_point("parse")
    workflow.add_edge("parse", "field_analyze")  # NEW: Add field analysis step
    workflow.add_edge("field_analyze", "analyze")
    workflow.add_edge("analyze", "generate")
    workflow.add_edge("generate", "validate")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "validate",
        should_continue,
        {
            END: END,
            "refine": "refine"
        }
    )
    
    workflow.add_conditional_edges(
        "refine", 
        should_continue,
        {
            END: END,
            "refine": "validate"  # After refinement, go back to validation
        }
    )
    
    # Compile the workflow
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    return app

# Utility functions
def save_code_to_file(code: str, filename: str) -> bool:
    """Save generated code to file."""
    try:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w", encoding="utf-8") as f:
            f.write(code)
        logger.info(f"Saved test code to {filename}")
        return True
    except IOError as e:
        logger.error(f"File save failed: {str(e)}")
        return False

def write_env_file(file_path: str, env_vars: Dict[str, str]):
    """Write environment variables to .env file."""
    with open(file_path, 'w') as f:
        for key, value in env_vars.items():
            f.write(f"{key}={value}\n")

def generate_readme(readme_path: str):
    """Generate README file."""
    readme_content = """# API Test Automation (Generated by Agentic System)

## Installation

```bash
pip install requests
pip install pytest
pip install python-dotenv
```

## Environment Setup

1. Copy `.env` file and update with your actual tokens
2. Run tests: `pytest -v`

## Test Structure

Tests are automatically generated using an agentic approach that:
- Analyzes your API endpoint
- Determines appropriate test strategies
- **Analyzes field validation rules from JSON body descriptions**
- Generates comprehensive test scenarios including field-specific validations
- Validates and refines the test code

## Field Validation Features

The system now automatically detects and generates tests for:
- Required field validations
- Data type validations (letters only, numbers only, email format)
- Length validations (min/max length)
- Custom validation rules from field descriptions

"""
    with open(readme_path, 'w') as f:
        f.write(readme_content)

async def main(curl_command: str, output_dir: str = "generated_tests"):
    """Main function to run the agentic test generator."""
    # Setup output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Create environment file
    env_data = {
        "ACCESS_TOKEN": "your_access_token_here",
        "REFRESH_TOKEN": "your_refresh_token_here"
    }
    write_env_file(f"{output_dir}/.env", env_data)
    generate_readme(f"{output_dir}/README.md")
    
    # Log GPU status if available
    log_gpu_status()
    
    # Test LLM connection first
    try:
        logger.info("Testing LLM connection...")
        test_response = await llm.ainvoke([HumanMessage(content="Hello, are you working?")])
        logger.info(f"LLM connection test successful: {test_response.content[:50]}...")
    except Exception as e:
        logger.error(f"LLM connection test failed: {str(e)}")
        print(f"Error: Cannot connect to LLM at {OLLAMA_HOST}. Please check if Ollama is running and accessible.")
        return
    
    # Initialize the workflow
    app = create_test_generator_workflow()
    
    # Initial state
    initial_state = TestGeneratorState(
        curl_command=curl_command,
        parsed_metadata=None,
        field_analysis=None,  # NEW: Field analysis state
        api_analysis=None,
        test_strategies=[],
        generated_tests=None,
        validation_results=None,
        messages=[],
        iteration_count=0,
        max_iterations=3
    )
    
    logger.info("Starting agentic test generation with field validation analysis...")
    start_time = time()
    
    try:
        # Run the workflow
        final_state = await app.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": "test_generation_session"}}
        )
        
        # Save the results
        if final_state["generated_tests"]:
            output_file = os.path.join(output_dir, "pytest_scenarios.py")
            success = save_code_to_file(final_state["generated_tests"], output_file)
            
            if success:
                logger.info(f"Test generation completed in {time() - start_time:.2f}s")
                logger.info(f"Output saved to: {output_file}")
                
                # Print summary
                print("\n" + "="*60)
                print("AGENTIC TEST GENERATION COMPLETE WITH FIELD VALIDATIONS")
                print("="*60)
                
                for message in final_state["messages"]:
                    print(f"  {message.content}")
                
                # Print field analysis summary
                if final_state.get("field_analysis") and final_state["field_analysis"]["fields"]:
                    print(f"\nField Analysis Summary:")
                    for field in final_state["field_analysis"]["fields"]:
                        print(f"  - {field['name']}: {len(field.get('test_cases', []))} validation tests")
                        if field.get('validation_rules'):
                            print(f"    Rules: {', '.join(field['validation_rules'])}")
                
                if final_state["validation_results"]:
                    val = final_state["validation_results"]
                    print(f"\nFinal validation:")
                    print(f"  - Syntax valid: {val['syntax_valid']}")
                    print(f"  - Test functions: {val['test_functions_count']}")
                    print(f"  - Missing elements: {val['missing_elements']}")
                
                print(f"\nFiles generated in '{output_dir}':")
                print(f"  - pytest_scenarios.py (main test file with field validations)")
                print(f"  - .env (environment variables)")
                print(f"  - README.md (instructions)")
                
            else:
                logger.error("Failed to save generated test code")
        else:
            logger.error("No test code was generated")
            print("\nError: No test code was generated. Check the logs for details.")
            
            # Print debug info
            if final_state.get("messages"):
                print("\nAgent messages:")
                for msg in final_state["messages"]:
                    print(f"  - {msg.content}")
            
    except Exception as e:
        logger.error(f"Workflow execution failed: {str(e)}", exc_info=True)
        print(f"\nError: Workflow execution failed: {str(e)}")
        raise

# Example usage
if __name__ == "__main__":
    # Example cURL command with field validation metadata
    example_curl = """curl -X POST 'https://api.example.com/users' \
-H 'Content-Type: application/json' \
-H 'Authorization: Bearer your-token' \
-d '{"name": {"value":"John Doe","descrption":"it should be letters only no numbers","required":"true"}, "email": {"value":"john@example.com","descrption":"valid email format required","required":"true"}, "age": {"value":25,"descrption":"minimum age is 18, maximum is 100","required":"false"}, "phone": {"value":"1234567890","descrption":"numbers only, minimum length 10","required":"false"}}'"""
    
    asyncio.run(main(example_curl))