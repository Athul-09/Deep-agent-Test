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
        if t in ["-d", "--data", "--data-raw", "--data-binary"] and i + 1 < len(tokens):
            data_value = tokens[i + 1]
            # Handle file references like "@image.jpg"
            if data_value.startswith("@"):
                data = {"file_reference": data_value}
            else:
                try:
                    data = json.loads(data_value)
                except Exception:
                    data = data_value

    return {"method": method, "url": url, "headers": headers, "data": data}


# ---------- Tool: analyze request type ----------
@tool("analyze_request_type")
def analyze_request_type(parsed_request: dict):
    """Analyzes the request type and suggests appropriate test scenarios."""
    headers = parsed_request.get('headers', {})
    data = parsed_request.get('data', {})
    method = parsed_request.get('method', 'GET')
    
    # Determine content type
    content_type = headers.get('Content-Type', '').lower()
    has_file_upload = isinstance(data, dict) and 'file_reference' in data
    
    if not content_type:
        # Try to infer from data
        if isinstance(data, dict) and 'file_reference' not in data:
            content_type = 'application/json'
        elif isinstance(data, str) and data.strip().startswith('{'):
            content_type = 'application/json'
        elif has_file_upload:
            content_type = 'multipart/form-data'
        else:
            content_type = 'text/plain'
    
    # Define test scenarios based on content type and method
    scenarios = {
        'valid_success': {
            'name': 'test_valid_success',
            'description': 'Valid request should succeed',
            'expected_status': 200 if method in ['GET', 'POST', 'PUT'] else 204,
            'modifications': {}
        }
    }
    
    # Content-type specific scenarios
    if 'json' in content_type:
        scenarios.update({
            'invalid_extra_field': {
                'name': 'test_invalid_extra_field',
                'description': 'Extra field should cause validation error',
                'expected_status': 400,
                'modifications': {'add_field': {'extra_field': 'unexpected'}}
            },
            'invalid_content_type': {
                'name': 'test_invalid_content_type',
                'description': 'Wrong content type should be rejected',
                'expected_status': 415,  # Unsupported Media Type
                'modifications': {'content_type': 'image/jpeg'}
            }
        })
    elif 'image' in content_type or has_file_upload:
        scenarios.update({
            'invalid_file_size': {
                'name': 'test_invalid_file_size',
                'description': 'File too large should be rejected',
                'expected_status': 413,  # Payload Too Large
                'modifications': {'data': 'oversized_file_content' * 1000}
            },
            'invalid_content_type': {
                'name': 'test_invalid_content_type', 
                'description': 'Wrong content type should be rejected',
                'expected_status': 415,
                'modifications': {'content_type': 'application/json'}
            },
            'missing_file': {
                'name': 'test_missing_file',
                'description': 'Request without file should fail',
                'expected_status': 400,
                'modifications': {'data': None}
            }
        })
    elif 'form' in content_type:
        scenarios.update({
            'missing_required_field': {
                'name': 'test_missing_required_field',
                'description': 'Missing required field should cause error',
                'expected_status': 400,
                'modifications': {'remove_field': 'name'}  # Assume 'name' is required
            },
            'invalid_content_type': {
                'name': 'test_invalid_content_type',
                'description': 'Wrong content type should be rejected',
                'expected_status': 415,
                'modifications': {'content_type': 'image/png'}
            }
        })
    else:
        # Generic scenarios for other content types
        scenarios.update({
            'invalid_data_format': {
                'name': 'test_invalid_data_format',
                'description': 'Invalid data format should be rejected',
                'expected_status': 400,
                'modifications': {'data': 'malformed_data_here'}
            },
            'invalid_content_type': {
                'name': 'test_invalid_content_type',
                'description': 'Wrong content type should be rejected',
                'expected_status': 415,
                'modifications': {'content_type': 'application/octet-stream'}
            }
        })
    
    # Method-specific scenario
    wrong_method = 'GET' if method == 'POST' else 'POST'
    scenarios['wrong_method'] = {
        'name': 'test_method_not_allowed',
        'description': f'Wrong HTTP method should be rejected',
        'expected_status': 405,
        'modifications': {'method': wrong_method}
    }
    
    # Classify request type
    if 'json' in content_type:
        request_type = 'json'
    elif 'image' in content_type or has_file_upload:
        request_type = 'file_upload'
    elif 'form' in content_type:
        request_type = 'form'
    else:
        request_type = 'other'
    
    return {
        'content_type': content_type,
        'request_type': request_type,
        'has_file_upload': has_file_upload,
        'scenarios': scenarios
    }


# ---------- Subagents with adaptive prompts ----------
parser_agent = {
    "name": "parser-agent",
    "description": "Parses curl commands into structured details.",
    "prompt": "You are a parser. Extract method, url, headers, and data from a curl command and return structured JSON.",
    "tools": ["parse_curl"],
}

analyzer_agent = {
    "name": "analyzer-agent", 
    "description": "Analyzes request type and suggests appropriate test scenarios.",
    "prompt": "You are an API request analyzer. Analyze the parsed request and determine appropriate test scenarios based on content type and request structure.",
    "tools": ["analyze_request_type"],
}

generator_agent = {
    "name": "generator-agent",
    "description": "Generates complete pytest test functions from parsed curl command and analysis.",
    "prompt": """You are an expert Python test generator. When given a parsed API request and test scenarios analysis, you must generate a complete Python test file.

The input will contain:
- method: HTTP method (GET, POST, etc.)
- url: The API endpoint URL
- headers: Dictionary of HTTP headers
- data: Request payload (dictionary or string)
- scenarios: Dictionary of test scenarios with expected status codes and modifications

You MUST generate a complete Python file with test functions based on the provided scenarios.

For each scenario in the analysis:
- Create a test function with the specified name
- Apply the specified modifications to the request
- Assert the expected status code
- Use appropriate request methods and parameters

Requirements:
- Import pytest, requests, and json at the top
- Define BASE_URL, HEADERS, and DATA as constants from the input
- Each test must use proper assertions
- Use requests.post(), requests.get(), etc. appropriately
- Handle different data types (JSON, form data, file uploads, etc.)
- For JSON data, use json parameter in requests
- For form data, use data parameter
- For file uploads, use files parameter with proper file handling
- Handle file references (like "@image.jpg") by creating mock file content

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
2. It defines BASE_URL, HEADERS, and DATA constants appropriately
3. It has test functions that match the provided scenarios
4. Each test function uses assertions correctly for the expected status codes
5. The code handles different content types appropriately
6. The code is syntactically valid Python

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
    tools=[parse_curl, analyze_request_type],
    instructions="Process curl commands to generate adaptive pytest test files based on request type.",
    subagents=[parser_agent, analyzer_agent, generator_agent, critic_agent],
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
    subagent_configs = [parser_agent, analyzer_agent, generator_agent, critic_agent]
    subagent_config = None
    for sa in subagent_configs:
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
    # Example with JSON
    # curl_cmd = """curl https://sample-api.com/ --headers application/json --headers "Access-Token: qsyzpabxpan" --data '{"name":"Athul", "email":"athul@xfactr.com"}'"""
    
    # Example with image upload
    curl_cmd = """curl -X POST https://api.example.com/upload -H "Authorization: Bearer token123" -H "Content-Type: image/jpeg" --data-binary "@image.jpg" """

    print("📝 Original curl command:")
    print(curl_cmd)
    print("\n" + "="*60 + "\n")

    # Step 1: Parse the curl command
    parsed = parse_curl.invoke(curl_cmd)
    print("🔎 Parsed result:")
    print(json.dumps(parsed, indent=2))
    print("\n" + "="*60 + "\n")

    # Step 2: Analyze request type and determine test scenarios
    
    
    analysis = analyze_request_type.invoke({"parsed_request": parsed})
    print("🔍 Request analysis:")
    print(json.dumps(analysis, indent=2))
    print("\n" + "="*60 + "\n")

    # Step 3: Generate pytest code using the generator agent
    print("🔧 Generating adaptive pytest code...")
    
    # Format the request for the generator
    generation_request = f"""Generate pytest test code for this parsed API request and analysis:

PARSED REQUEST:
{json.dumps(parsed, indent=2)}

ANALYSIS & SCENARIOS:
{json.dumps(analysis, indent=2)}

Generate test functions based on the scenarios provided in the analysis. Each scenario specifies the test name, expected status code, and any modifications to make to the request."""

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
        
        scenarios_list = list(analysis['scenarios'].keys())
        explicit_prompt = f"""Given this API request:
URL: {parsed['url']}
Method: {parsed['method']}
Headers: {json.dumps(parsed['headers'])}
Data: {json.dumps(parsed['data'])}
Content Type: {analysis['content_type']}

Generate a Python file with pytest test functions for these scenarios:
{json.dumps(analysis['scenarios'], indent=2)}

Create one test function for each scenario with the specified expected status code.

Start your response with ```python and end with ```"""
        
        generated_content = invoke_subagent_directly("generator-agent", explicit_prompt)
        generated_code = extract_code_from_response(generated_content)
    
    print("📝 Extracted code length:", len(generated_code), "characters")
    
    # Step 4: Review the code with the critic agent
    print("\n🔍 Reviewing generated code with critic agent...")
    
    critic_request = f"""Review this pytest code for the request type '{analysis['request_type']}' and scenarios:

SCENARIOS:
{json.dumps(analysis['scenarios'], indent=2)}

CODE TO REVIEW:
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
    
    # Step 5: Save the final code
    os.makedirs("tests", exist_ok=True)
    output_path = "tests/test_api_adaptive.py"
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_code)
    
    print(f"\n✅ Test file generated at {output_path}")
    print(f"🎯 Request type detected: {analysis['request_type']}")
    print(f"📋 Content type: {analysis['content_type']}")
    print("\n" + "="*60 + "\n")
    print("📄 Final test file content:")
    print(final_code)
    
    # Validate that test functions exist based on scenarios
    print("\n" + "="*60 + "\n")
    print("✔️ Validation:")
    for scenario_key, scenario in analysis['scenarios'].items():
        test_name = scenario['name']
        if f"def {test_name}" in final_code:
            print(f"  ✅ {test_name} found (expects {scenario['expected_status']})")
        else:
            print(f"  ❌ {test_name} missing (expects {scenario['expected_status']})")
            
    print(f"\n📊 Summary: Generated {len(analysis['scenarios'])} test scenarios for {analysis['request_type']} request")