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
                'expected_status': 415,
                'modifications': {'content_type': 'image/jpeg'}
            },
            'empty_json': {
                'name': 'test_empty_json',
                'description': 'Empty JSON should be handled',
                'expected_status': 400,
                'modifications': {'data': {}}
            }
        })
    elif 'image' in content_type or 'video' in content_type or 'audio' in content_type or has_file_upload:
        scenarios.update({
            'invalid_file_size': {
                'name': 'test_invalid_file_size',
                'description': 'File too large should be rejected',
                'expected_status': 413,
                'modifications': {'file_size': 'large'}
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
            },
            'corrupted_file': {
                'name': 'test_corrupted_file',
                'description': 'Corrupted file should be rejected',
                'expected_status': 422,
                'modifications': {'file_content': 'corrupted'}
            }
        })
    elif 'form' in content_type or 'x-www-form-urlencoded' in content_type:
        scenarios.update({
            'missing_required_field': {
                'name': 'test_missing_required_field',
                'description': 'Missing required field should cause error',
                'expected_status': 400,
                'modifications': {'remove_first_field': True}
            },
            'invalid_content_type': {
                'name': 'test_invalid_content_type',
                'description': 'Wrong content type should be rejected',
                'expected_status': 415,
                'modifications': {'content_type': 'image/png'}
            },
            'empty_form': {
                'name': 'test_empty_form',
                'description': 'Empty form data should be handled',
                'expected_status': 400,
                'modifications': {'data': ''}
            }
        })
    elif 'xml' in content_type:
        scenarios.update({
            'malformed_xml': {
                'name': 'test_malformed_xml',
                'description': 'Malformed XML should be rejected',
                'expected_status': 400,
                'modifications': {'data': '<invalid>xml'}
            },
            'invalid_content_type': {
                'name': 'test_invalid_content_type',
                'description': 'Wrong content type should be rejected',
                'expected_status': 415,
                'modifications': {'content_type': 'application/json'}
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
            },
            'empty_payload': {
                'name': 'test_empty_payload',
                'description': 'Empty payload should be handled',
                'expected_status': 400,
                'modifications': {'data': None}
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
    elif 'image' in content_type or 'video' in content_type or 'audio' in content_type or has_file_upload:
        request_type = 'file_upload'
    elif 'form' in content_type or 'x-www-form-urlencoded' in content_type:
        request_type = 'form'
    elif 'xml' in content_type:
        request_type = 'xml'
    else:
        request_type = 'other'
    
    return {
        'content_type': content_type,
        'request_type': request_type,
        'has_file_upload': has_file_upload,
        'scenarios': scenarios,
        'method': method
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
    "prompt": """You are an expert Python test generator that creates comprehensive pytest test files.

Your task is to generate a complete Python pytest test file based on the parsed API request and test scenarios provided.

IMPORTANT RULES:
1. Generate a complete, runnable Python file
2. Import all necessary modules (pytest, requests, json, io if needed for files)
3. Define constants from the parsed request (BASE_URL, HEADERS, DATA/FORM_DATA/etc)
4. Create one test function for each scenario in the analysis
5. Handle different content types correctly:
   - For JSON: use json parameter in requests
   - For file uploads: create mock files using files parameter
   - For form data: use data parameter
   - For XML: use data parameter with string content
   - For binary: use data parameter with bytes
6. Apply the modifications specified in each scenario
7. Assert the expected status code for each test
8. Handle file references (like @filename) by creating mock file content

For each scenario, look at the 'modifications' field and apply them:
- If 'content_type' is modified, change the Content-Type header
- If 'method' is modified, use the different HTTP method
- If 'data' is modified, change the request payload accordingly
- If 'add_field' is present, add extra fields to the data
- If 'remove_first_field' is present, remove a field from the data
- If 'file_size' is 'large', create a large mock file
- If 'file_content' is 'corrupted', create invalid file content

Generate the complete Python code that can be saved and run immediately.

Output the Python code inside a markdown code block like this:
```python
# Your complete Python code here
```""",
    "tools": [],
}

critic_agent = {
    "name": "critic-agent",
    "description": "Reviews and ensures the generated pytest code is complete and correct.",
    "prompt": """You are a Python code reviewer specializing in pytest tests.

Review the provided Python code and ensure:
1. It has all required imports (pytest, requests, json, and any other needed modules)
2. It defines appropriate constants (BASE_URL, HEADERS, and data constants)
3. It has test functions matching ALL the provided scenarios
4. Each test function uses proper assertions for expected status codes
5. The code handles different content types correctly
6. The code is syntactically valid Python
7. File uploads use the files parameter, not data parameter
8. JSON requests use the json parameter, not data parameter

If the code needs fixes, return the corrected version.
If the code is correct, return it as-is.

Output the complete Python code inside a markdown code block:
```python
# The complete corrected Python code
```""",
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
    """Extract Python code from markdown code blocks or plain text."""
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
    
    # If no code blocks, check if the text itself is Python code
    if "import " in text and "def " in text:
        return text.strip()
    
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
    # Test with different curl examples
    curl_examples = [
        # JSON example
        """curl https://api.example.com/users --headers application/json --headers "Authorization: Bearer token123" --data '{"name":"John", "email":"john@example.com"}'""",
        
        # Image upload example
        """curl -X POST https://api.example.com/upload -H "Authorization: Bearer token123" -H "Content-Type: image/jpeg" --data-binary "@image.jpg" """,
        
        # Form data example
        """curl -X POST https://api.example.com/form -H "Content-Type: application/x-www-form-urlencoded" --data "username=john&password=secret" """,
        
        # XML example
        """curl -X POST https://api.example.com/xml -H "Content-Type: application/xml" --data "<user><name>John</name><email>john@example.com</email></user>" """,
        
        # Video upload example
        """curl -X POST https://api.example.com/video -H "Authorization: Bearer xyz" -H "Content-Type: video/mp4" --data-binary "@video.mp4" """,
        
        # Plain text example
        """curl -X PUT https://api.example.com/text -H "Content-Type: text/plain" --data "This is plain text content" """,
    ]
    
    # You can change this index to test different examples
 # Change to 0, 1, 2, 3, 4, or 5 to test different types
    curl_cmd = curl_examples[0]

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
    print(f"📋 Content type: {analysis['content_type']}")
    print(f"🎯 Request type: {analysis['request_type']}")
    print(f"📊 Scenarios generated: {len(analysis['scenarios'])}")
    print("\n" + "="*60 + "\n")

    # Step 3: Generate pytest code using the generator agent
    print("🔧 Generating adaptive pytest code using AI agent...")
    
    # Create a detailed prompt for the generator agent
    generation_prompt = f"""Generate a complete Python pytest test file for this API request.

PARSED REQUEST DETAILS:
- URL: {parsed['url']}
- Method: {parsed['method']}
- Headers: {json.dumps(parsed['headers'], indent=2)}
- Data: {json.dumps(parsed['data'], indent=2)}

REQUEST ANALYSIS:
- Content Type: {analysis['content_type']}
- Request Type: {analysis['request_type']}
- Has File Upload: {analysis.get('has_file_upload', False)}

TEST SCENARIOS TO GENERATE:
{json.dumps(analysis['scenarios'], indent=2)}

Remember to:
1. Import all necessary modules
2. Define BASE_URL, HEADERS, and appropriate data constants
3. Create one test function for each scenario above
4. Apply the modifications specified in each scenario
5. Assert the expected status code for each test
6. Handle the content type '{analysis['content_type']}' correctly
7. For file uploads, create mock file content
8. Make sure the code is complete and can run immediately

Generate the complete Python code now."""

    try:
        # Method 1: Try invoking through the agent
        print("Attempting to invoke generator agent...")
        generator_response = agent.invoke({
            "messages": [HumanMessage(content=generation_prompt)],
            "subagent": "generator-agent"
        })
        
        # Extract content from the response
        if isinstance(generator_response, dict) and 'messages' in generator_response:
            generated_content = get_ai_content_from_messages(generator_response['messages'])
        else:
            generated_content = str(generator_response)
            
    except Exception as e:
        print(f"Agent invocation failed: {e}")
        print("Trying direct invocation...")
        # Method 2: Fallback to direct invocation
        generated_content = invoke_subagent_directly("generator-agent", generation_prompt)
    
    # Extract the Python code
    generated_code = extract_code_from_response(generated_content)
    
    if not generated_code or "import" not in generated_code:
        print("⚠️ No valid code found in first attempt, retrying with more explicit prompt...")
        
        # More explicit prompt
        explicit_prompt = f"""You must generate Python code. Here's exactly what you need:

```python
import pytest
import requests
import json
{"from io import BytesIO" if analysis['request_type'] == 'file_upload' else ""}

# API Configuration
BASE_URL = '{parsed['url']}'
HEADERS = {repr(parsed['headers'])}
{"DATA = " + repr(parsed['data']) if analysis['request_type'] == 'json' else ""}
{"# File upload: " + str(parsed['data']) if analysis['request_type'] == 'file_upload' else ""}
{"FORM_DATA = " + repr(parsed['data']) if analysis['request_type'] == 'form' else ""}
{"XML_DATA = '''" + str(parsed['data']) + "'''" if analysis['request_type'] == 'xml' else ""}
{"DATA = " + repr(parsed['data']) if analysis['request_type'] == 'other' else ""}

# Now generate test functions for these scenarios:
{json.dumps([s['name'] + ': ' + s['description'] + ' (expects ' + str(s['expected_status']) + ')' for s in analysis['scenarios'].values()], indent=2)}
```

Complete the code above with proper test functions."""
        
        generated_content = invoke_subagent_directly("generator-agent", explicit_prompt)
        generated_code = extract_code_from_response(generated_content)
    
    print(f"📝 Generated code length: {len(generated_code)} characters")
    print("\n" + "="*60 + "\n")
    
    # Step 4: Review the code with the critic agent
    print("🔍 Reviewing generated code with critic agent...")
    
    critic_prompt = f"""Review this pytest code for an API with content type '{analysis['content_type']}' and request type '{analysis['request_type']}'.

The code should have test functions for these scenarios:
{json.dumps({k: {'name': v['name'], 'expected_status': v['expected_status']} for k, v in analysis['scenarios'].items()}, indent=2)}

CODE TO REVIEW:
```python
{generated_code}
```

Make sure all test functions are present and correct. Fix any issues."""
    
    try:
        critic_response = agent.invoke({
            "messages": [HumanMessage(content=critic_prompt)],
            "subagent": "critic-agent"
        })
        
        if isinstance(critic_response, dict) and 'messages' in critic_response:
            critic_content = get_ai_content_from_messages(critic_response['messages'])
        else:
            critic_content = str(critic_response)
            
    except Exception as e:
        print(f"Critic agent failed: {e}, using generated code as-is")
        critic_content = generated_code
    
    # Extract the final code
    final_code = extract_code_from_response(critic_content)
    
    # If critic didn't return valid code, use the generated code
    if not final_code or "import" not in final_code:
        print("⚠️ Critic didn't return valid code, using generated code")
        final_code = generated_code
    
    # Step 5: Save the final code
    os.makedirs("tests", exist_ok=True)
    
    # Create filename based on request type
    request_type = analysis['request_type']
    output_path = f"tests/test_api_{request_type}.py"
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_code)
    
    print(f"✅ Test file generated at {output_path}")
    print("\n" + "="*60 + "\n")
    print("📄 Final test file content (first 100 lines):")
    lines = final_code.split('\n')
    for i, line in enumerate(lines[:100], 1):
        print(f"{i:3}: {line}")
    if len(lines) > 100:
        print(f"... ({len(lines) - 100} more lines)")
    
    # Validate that test functions exist based on scenarios
    print("\n" + "="*60 + "\n")
    print("✔️ Validation:")
    missing_tests = []
    for scenario_key, scenario in analysis['scenarios'].items():
        test_name = scenario['name']
        if f"def {test_name}" in final_code:
            print(f"  ✅ {test_name} found (expects {scenario['expected_status']})")
        else:
            print(f"  ❌ {test_name} missing (expects {scenario['expected_status']})")
            missing_tests.append(test_name)
    
    if missing_tests:
        print(f"\n⚠️ Warning: {len(missing_tests)} test(s) missing: {', '.join(missing_tests)}")
    
    print(f"\n📊 Summary:")
    print(f"  - Request Type: {analysis['request_type']}")
    print(f"  - Content Type: {analysis['content_type']}")
    print(f"  - Scenarios Generated: {len(analysis['scenarios'])}")
    print(f"  - Tests Found: {len(analysis['scenarios']) - len(missing_tests)}/{len(analysis['scenarios'])}")
    print(f"  - Output File: {output_path}")