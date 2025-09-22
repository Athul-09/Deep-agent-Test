import os
import json
from deepagents import create_deep_agent
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage


# ✅ Local Ollama model (Qwen Coder)
llm = ChatOllama(model="qwen2.5-coder:7b", temperature=0.1)


# ---------- Tool: parse curl ----------
@tool("parse_curl")
def parse_curl(curl_command: str):
    """Parses a curl command into structured details (method, url, headers, data)."""
    import shlex, json
    tokens = shlex.split(curl_command)

    # Default method
    method = "POST" if "-X" not in tokens else tokens[tokens.index("-X") + 1]

    # Extract URL
    url = [t for t in tokens if t.startswith("http")][0] if any(t.startswith("http") for t in tokens) else ""

    headers, data = {}, {}

    for i, t in enumerate(tokens):
        if t in ["-H", "--header", "--headers"] and i + 1 < len(tokens):
            key_val = tokens[i + 1]
            if ":" in key_val:
                key, val = key_val.split(":", 1)
                headers[key.strip()] = val.strip()
            else:
                # Handle --headers application/json style
                headers["Content-Type"] = key_val
        if t in ["-d", "--data", "--data-raw"] and i + 1 < len(tokens):
            try:
                data = json.loads(tokens[i + 1])
            except Exception:
                data = tokens[i + 1]

    return {"method": method, "url": url, "headers": headers, "data": data}


# ---------- Subagents with better prompts ----------
parser_agent = {
    "name": "parser-agent",
    "description": "Parses curl commands into structured details.",
    "prompt": "You are a parser. Extract method, url, headers, and data from a curl command and return structured JSON.",
    "tools": ["parse_curl"],
}

generator_agent = {
    "name": "generator-agent",
    "description": "Generates complete pytest test functions from parsed curl command.",
    "prompt": """You are an expert Python test generator. When given a parsed API request, you must generate a complete Python test file.

The input will contain:
- method: HTTP method (GET, POST, etc.)
- url: The API endpoint URL
- headers: Dictionary of HTTP headers
- data: Request payload (dictionary or string)

You MUST generate a complete Python file with these EXACT 4 test functions:

1. test_valid_200: Send the exact request as given, assert status_code == 200
2. test_invalid_400_extra_field: Add an extra field "extra_field": "unexpected" to the data, assert status_code == 400
3. test_method_not_allowed_405: Use wrong HTTP method (GET if original was POST, POST if original was GET), assert status_code == 405
4. test_invalid_content_type_406: Change Content-Type header to "image/jpeg", assert status_code == 406

Requirements:
- Import pytest, requests, and json at the top
- Define BASE_URL, HEADERS, and DATA as constants from the input
- Each test must use proper assertions
- Use requests.post() or requests.get() appropriately
- For JSON data, use json parameter in requests

Output format:
```python
[Your complete Python code here]
```

Remember: Output ONLY the Python code inside a code block. No explanations before or after.""",
    "tools": []
}

critic_agent = {
    "name": "critic-agent",
    "description": "Reviews and ensures the generated pytest code is complete and correct.",
    "prompt": """You are a Python code reviewer specializing in pytest tests.

Review the provided Python code and ensure:
1. It has all required imports (pytest, requests, json)
2. It defines BASE_URL, HEADERS, and DATA constants
3. It has EXACTLY these 4 test functions:
   - test_valid_200
   - test_invalid_400_extra_field
   - test_method_not_allowed_405
   - test_invalid_content_type_406
4. Each test function uses assertions correctly
5. The code is syntactically valid Python

If the code is correct, return it as-is.
If the code needs fixes, return the corrected version.

Output format:
```python
[The complete, corrected Python code]
```

Output ONLY the Python code inside a code block. No explanations.""",
    "tools": []
}


# ---------- Create the deep agent ----------
agent = create_deep_agent(
    tools=[parse_curl],
    instructions="Process curl commands to generate pytest test files.",
    subagents=[parser_agent, generator_agent, critic_agent],
    model=llm,
)


# ---------- Helper functions ----------
def extract_code_from_response(text: str) -> str:
    """Extract Python code from markdown code blocks."""
    if not text:
        return ""
    
    # Find code between ```python and ```
    if "```python" in text:
        parts = text.split("```python")
        if len(parts) > 1:
            code = parts[1].split("```")[0]
            return code.strip()
    
    # Find code between ``` and ```
    if "```" in text:
        parts = text.split("```")
        for i, part in enumerate(parts):
            if i % 2 == 1:  # Odd indices are code blocks
                # Check if it looks like Python code
                if "import" in part or "def " in part:
                    return part.strip()
    
    return text.strip()


def get_ai_content_from_messages(messages):
    """Extract the last AI message content from a message list."""
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                return msg.content
            elif isinstance(msg, dict) and msg.get('role') == 'assistant' and msg.get('content'):
                return msg['content']
    return ""


def invoke_subagent_directly(subagent_name: str, prompt: str, model=None):
    """Directly invoke a subagent with a specific prompt."""
    if model is None:
        model = llm
    
    # Find the subagent configuration
    subagent_config = None
    for sa in [parser_agent, generator_agent, critic_agent]:
        if sa['name'] == subagent_name:
            subagent_config = sa
            break
    
    if not subagent_config:
        raise ValueError(f"Subagent {subagent_name} not found")
    
    # Combine the subagent's system prompt with the user prompt
    full_prompt = f"{subagent_config['prompt']}\n\nUser request:\n{prompt}"
    
    # Invoke the model directly
    response = model.invoke(full_prompt)
    
    if hasattr(response, 'content'):
        return response.content
    return str(response)


if __name__ == "__main__":
    curl_cmd = """curl https://sample-api.com/ --headers application/json --headers "Access-Token: qsyzpabxpan" --data '{"name":"Athul", "email":"athul@xfactr.com"}'"""

    print("📝 Original curl command:")
    print(curl_cmd)
    print("\n" + "="*60 + "\n")

    # Step 1: Parse the curl command
    parsed = parse_curl.invoke(curl_cmd)
    print("🔎 Parsed result:")
    print(json.dumps(parsed, indent=2))
    print("\n" + "="*60 + "\n")

    # Step 2: Generate pytest code using the generator agent
    print("🔧 Generating pytest code...")
    
    # Format the request for the generator
    generation_request = f"""Generate pytest test code for this parsed API request:

{json.dumps(parsed, indent=2)}

Remember to create exactly 4 test functions as specified in your instructions."""

    try:
        # Method 1: Try invoking through the agent with proper message structure
        generator_response = agent.invoke({
            "messages": [HumanMessage(content=generation_request)],
            "subagent": "generator-agent"
        })
        
        # Extract content from the response
        if isinstance(generator_response, dict) and 'messages' in generator_response:
            generated_content = get_ai_content_from_messages(generator_response['messages'])
        else:
            generated_content = str(generator_response)
            
    except Exception as e:
        print(f"Agent invocation failed: {e}, trying direct invocation...")
        # Method 2: Fallback to direct invocation
        generated_content = invoke_subagent_directly("generator-agent", generation_request)
    
    print("Raw generator output (first 500 chars):")
    print(generated_content[:500] + "..." if len(generated_content) > 500 else generated_content)
    print("\n" + "="*60 + "\n")
    
    # Extract the Python code
    generated_code = extract_code_from_response(generated_content)
    
    if not generated_code or "import" not in generated_code:
        # If no valid code found, try a more direct prompt
        print("⚠️ No valid code found, trying with more explicit prompt...")
        
        explicit_prompt = f"""Given this API request:
URL: {parsed['url']}
Method: {parsed['method']}
Headers: {json.dumps(parsed['headers'])}
Data: {json.dumps(parsed['data'])}

Generate a Python file with these exact 4 pytest test functions:
1. test_valid_200 - sends the request exactly as given, expects 200
2. test_invalid_400_extra_field - adds "extra_field": "unexpected" to data, expects 400
3. test_method_not_allowed_405 - uses GET instead of POST, expects 405
4. test_invalid_content_type_406 - changes Content-Type to "image/jpeg", expects 406

Start your response with ```python and end with ```"""
        
        generated_content = invoke_subagent_directly("generator-agent", explicit_prompt)
        generated_code = extract_code_from_response(generated_content)
    
    print("📝 Extracted code length:", len(generated_code), "characters")
    
    # Step 3: Review the code with the critic agent
    print("\n🔍 Reviewing generated code with critic agent...")
    
    critic_request = f"""Review this pytest code and ensure it has all 4 required test functions:

```python
{generated_code}
```"""
    
    try:
        # Try through agent first
        critic_response = agent.invoke({
            "messages": [HumanMessage(content=critic_request)],
            "subagent": "critic-agent"
        })
        
        if isinstance(critic_response, dict) and 'messages' in critic_response:
            critic_content = get_ai_content_from_messages(critic_response['messages'])
        else:
            critic_content = str(critic_response)
            
    except Exception as e:
        print(f"Critic agent failed: {e}, trying direct invocation...")
        critic_content = invoke_subagent_directly("critic-agent", critic_request)
    
    # Extract the final code
    final_code = extract_code_from_response(critic_content)
    
    # If critic didn't return valid code, use the generated code
    if not final_code or "import" not in final_code:
        print("⚠️ Critic didn't return valid code, using generated code")
        final_code = generated_code
    
    # Step 4: Save the final code
    os.makedirs("tests", exist_ok=True)
    output_path = "tests/test_api.py"
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_code)
    
    print(f"\n✅ Test file generated at {output_path}")
    print("\n" + "="*60 + "\n")
    print("📄 Final test file content:")
    print(final_code)
    
    # Validate that all 4 test functions exist
    print("\n" + "="*60 + "\n")
    print("✔️ Validation:")
    required_tests = ["test_valid_200", "test_invalid_400_extra_field", 
                      "test_method_not_allowed_405", "test_invalid_content_type_406"]
    for test_name in required_tests:
        if f"def {test_name}" in final_code:
            print(f"  ✅ {test_name} found")
        else:
            print(f"  ❌ {test_name} missing")