import os
import json
import re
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
    import shlex
    import json
    
    # Clean up the curl command
    curl_command = curl_command.strip()
    
    # Try to parse with shlex, but handle special cases
    try:
        tokens = shlex.split(curl_command)
    except:
        # Fallback for malformed quotes
        tokens = curl_command.split()
    
    # Default method - if --data is present, default to POST
    method = "GET"
    if "--data" in curl_command or "-d" in curl_command:
        method = "POST"
    
    # Check for explicit method
    if "-X" in tokens:
        idx = tokens.index("-X")
        if idx + 1 < len(tokens):
            method = tokens[idx + 1].upper()
    
    # Extract URL
    url = ""
    for token in tokens:
        if token.startswith("http://") or token.startswith("https://"):
            url = token
            break
    
    # Extract headers
    headers = {}
    i = 0
    while i < len(tokens):
        if tokens[i] in ["-H", "--header", "--headers"]:
            if i + 1 < len(tokens):
                header_value = tokens[i + 1]
                # Check if it's a content-type shorthand
                if "/" in header_value and ":" not in header_value:
                    headers["Content-Type"] = header_value
                elif ":" in header_value:
                    key, val = header_value.split(":", 1)
                    headers[key.strip()] = val.strip().strip('"')
                i += 2
            else:
                i += 1
        # Handle special case where headers might be separated
        elif tokens[i] == "--headers" and i + 2 < len(tokens):
            # Check for pattern like: --headers application/json --headers "Access-Token: value"
            if "/" in tokens[i + 1] and ":" not in tokens[i + 1]:
                headers["Content-Type"] = tokens[i + 1]
                i += 2
            elif i + 3 < len(tokens) and tokens[i + 2].replace("-", "").lower() == "token":
                # Handle: --headers Access Token value
                headers[f"{tokens[i + 1]}-Token"] = tokens[i + 3]
                i += 4
        else:
            i += 1
    
    # Extract data
    data = {}
    for i, token in enumerate(tokens):
        if token in ["-d", "--data", "--data-raw", "--data-binary"]:
            if i + 1 < len(tokens):
                data_str = tokens[i + 1]
                # Handle file references
                if data_str.startswith("@"):
                    data = {"file_reference": data_str}
                else:
                    # Try to parse as JSON
                    try:
                        # Clean up the JSON string
                        data_str = data_str.strip().strip('"').strip("'")
                        data = json.loads(data_str)
                    except:
                        # Try to fix common JSON issues
                        try:
                            # Add quotes around unquoted keys and values
                            fixed_json = re.sub(r'(\w+):', r'"\1":', data_str)
                            fixed_json = re.sub(r':([^",\{\}\[\]]+)([,\}])', r':"\1"\2', fixed_json)
                            data = json.loads(fixed_json)
                        except:
                            data = {"raw_data": data_str}
    
    return {
        "method": method,
        "url": url,
        "headers": headers,
        "data": data
    }


# ---------- Tool: analyze request ----------
@tool("analyze_request")
def analyze_request(parsed_request: dict):
    """Analyzes the parsed request to understand its structure and type."""
    
    method = parsed_request.get('method', 'GET')
    headers = parsed_request.get('headers', {})
    data = parsed_request.get('data', {})
    url = parsed_request.get('url', '')
    
    # Determine content type
    content_type = headers.get('Content-Type', 'application/json' if data else 'text/plain')
    
    # Analyze request characteristics
    analysis = {
        'method': method,
        'url': url,
        'content_type': content_type,
        'has_authentication': any(key.lower() in ['authorization', 'auth-token', 'access-token', 'api-key'] 
                                  for key in headers.keys()),
        'has_data': bool(data),
        'data_fields': list(data.keys()) if isinstance(data, dict) else [],
        'is_json': 'json' in content_type.lower(),
        'is_file_upload': isinstance(data, dict) and 'file_reference' in data,
        'is_form_data': 'form' in content_type.lower(),
        'headers_count': len(headers),
        'all_headers': headers
    }
    
    return analysis


# ---------- Subagents ----------
parser_agent = {
    "name": "parser-agent",
    "description": "Parses curl commands into structured format",
    "prompt": "Parse the curl command and extract method, url, headers, and data. Return structured JSON.",
    "tools": ["parse_curl"],
}

analyzer_agent = {
    "name": "analyzer-agent",
    "description": "Analyzes the parsed request structure",
    "prompt": "Analyze the parsed request to understand its type, content type, and structure.",
    "tools": ["analyze_request"],
}

generator_agent = {
    "name": "generator-agent",
    "description": "Generates complete pytest test code with multiple test scenarios",
    "prompt": """You are an expert Python test generator. Given a parsed API request and its analysis, generate comprehensive pytest test code that will be EXECUTABLE.

ANALYZE THE REQUEST FIRST:
Look at the method, url, headers, data, and analysis provided. Based on this information, determine:
- What type of API this is (JSON API, file upload, form data, etc.)
- What authentication is used
- What content type is expected
- What data structure is expected

CRITICAL EXECUTION REQUIREMENTS:
1. Use MOCKING - Don't make real HTTP requests. Use @patch decorators or with patch() context managers
2. Handle different request types correctly:
   - File uploads: Use files={'field': ('filename', io.BytesIO(b'data'), 'mime/type')}
   - JSON APIs: Use json=data_dict
   - Form data: Use data=form_dict
   - GET requests: Use params=query_params

3. For 405 Method Not Allowed tests:
   - If original is POST, use GET/PUT/DELETE
   - If original is GET, use POST/PUT/DELETE
   - Actually call the WRONG method to get 405

4. Generate these MINIMUM test cases:
   - test_valid_request_success() - 200/201 with correct method and data
   - test_invalid_data_bad_request() - 400 with malformed/extra/missing data
   - test_method_not_allowed() - 405 using WRONG HTTP method
   - test_unsupported_media_type() - 415 with wrong Content-Type

5. DYNAMIC additional tests based on the parsed request:
   - If has_authentication=True: Add 401 tests (missing auth, invalid token)
   - If is_json=True: Add malformed JSON, empty data tests
   - If is_file_upload=True: Add empty file, wrong file type, missing file tests
   - If is_form_data=True: Add missing form fields tests
   - Always add: 404 wrong endpoint test

TEMPLATE STRUCTURE:
```python
import pytest
import requests
import io
from unittest.mock import Mock, patch

# Extract URL parts
BASE_URL = "extracted_base_url"
ENDPOINT = "extracted_endpoint"
FULL_URL = BASE_URL + ENDPOINT

# Valid test data from parsed request
VALID_HEADERS = {extracted_headers}
VALID_DATA = {extracted_data_or_appropriate_structure}

def test_valid_request_success():
    \"\"\"Test successful request with valid data.\"\"\"
    with patch('requests.{method}') as mock_method:
        mock_response = Mock()
        mock_response.status_code = 200  # or 201 for POST
        mock_method.return_value = mock_response
        
        response = requests.{method}(FULL_URL, {appropriate_params})
        assert response.status_code in [200, 201]

# Generate other tests based on request analysis...
```

IMPORTANT EXECUTION FIXES:
- For file uploads: Don't include Content-Type in headers (let requests handle multipart)
- For JSON: Use json= parameter, not data=
- For forms: Use data= parameter
- Mock ALL requests to avoid network calls
- Use appropriate assertion patterns
- Handle the specific data structure from the parsed request

Based on the parsed request data provided, generate COMPLETE, RUNNABLE pytest code that will execute without errors.
Extract the actual URL, method, headers, and data from the parsed request and use them appropriately.

Output ONLY the complete Python code wrapped in ```python``` tags.""",
    "tools": []
}

critic_agent = {
    "name": "critic-agent",
    "description": "Reviews and enhances the generated test code for executability",
    "prompt": """You are a senior QA engineer reviewing pytest code for EXECUTION CORRECTNESS.

CRITICAL REVIEW CHECKLIST:

1. EXECUTABILITY ISSUES TO FIX:
   - Are all requests properly mocked? (No real HTTP calls)
   - Are the right request methods used? (POST for original POST, GET for 405 test when original was POST)
   - Are file uploads handled correctly? (files= parameter, io.BytesIO, proper mime types)
   - Are JSON requests handled correctly? (json= parameter, not data=)
   - Are form requests handled correctly? (data= parameter)
   - Are imports complete? (pytest, requests, io, unittest.mock)

2. LOGICAL TEST CORRECTNESS:
   - Does test_valid_request_success use the SAME method as original request?
   - Does test_method_not_allowed use a DIFFERENT method than original?
   - Are status code expectations realistic for the test scenario?
   - Are the headers appropriate for each test type?

3. REQUIRED TEST COVERAGE:
   - ✅ test_valid_request_success() (200/201)
   - ✅ test_invalid_data_bad_request() (400)
   - ✅ test_method_not_allowed() (405) - MUST use wrong method
   - ✅ test_unsupported_media_type() (415)
   - Additional tests based on request analysis

4. CODE QUALITY:
   - Proper mocking with @patch or with patch()
   - Constants extracted from parsed request
   - Docstrings for each test
   - Realistic mock responses
   - Proper error handling

COMMON EXECUTION BUGS TO FIX:

❌ BAD: Using same method for 405 test
```python
response = requests.post(url)  # Original was POST
assert response.status_code == 405  # This won't work!
```

✅ GOOD: Using different method for 405 test
```python
response = requests.get(url)  # Original was POST, now using GET
assert response.status_code == 405  # This will work!
```

❌ BAD: File upload with JSON
```python
data = {"file_reference": "@image.jpg"}
response = requests.post(url, json=data)  # Wrong!
```

✅ GOOD: File upload with files
```python
files = {'file': ('image.jpg', io.BytesIO(b'fake data'), 'image/jpeg')}
response = requests.post(url, files=files)  # Correct!
```

❌ BAD: No mocking (real requests)
```python
response = requests.post(url, json=data)  # Will fail - no server
```

✅ GOOD: Proper mocking
```python
with patch('requests.post') as mock_post:
    mock_post.return_value.status_code = 200
    response = requests.post(url, json=data)
```

REVIEW THE CODE AND FIX ALL EXECUTION ISSUES.
Ensure the tests will actually run and produce the expected status codes.
Focus on making the code EXECUTABLE, not just syntactically correct.

Output the complete, fixed Python code wrapped in ```python``` tags.""",
    "tools": []
}


# ---------- Create the deep agent ----------
agent = create_deep_agent(
    tools=[parse_curl, analyze_request],
    instructions="Process curl commands to generate comprehensive pytest test files with dynamic test case generation.",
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
                if "import" in part or "def " in part:
                    return part.strip()
    
    return text.strip()


def invoke_subagent(agent, subagent_name: str, request: str):
    """Invoke a specific subagent with error handling."""
    try:
        response = agent.invoke({
            "messages": [HumanMessage(content=request)],
            "subagent": subagent_name
        })
        
        if isinstance(response, dict) and 'messages' in response:
            for msg in reversed(response['messages']):
                if isinstance(msg, AIMessage) and msg.content:
                    return msg.content
                elif isinstance(msg, dict) and msg.get('role') == 'assistant' and msg.get('content'):
                    return msg['content']
        return str(response)
    except Exception as e:
        print(f"Error invoking {subagent_name}: {e}")
        # Fallback to direct model invocation
        subagent_config = None
        for sa in [parser_agent, analyzer_agent, generator_agent, critic_agent]:
            if sa['name'] == subagent_name:
                subagent_config = sa
                break
        
        if subagent_config:
            full_prompt = f"{subagent_config['prompt']}\n\nUser request:\n{request}"
            response = llm.invoke(full_prompt)
            return response.content if hasattr(response, 'content') else str(response)
        return ""


# ---------- Main execution ----------
def process_curl_command(curl_cmd: str, output_path: str = "tests/test_api_generated.py"):
    """Process a curl command and generate comprehensive pytest test code."""
    
    print("📝 Original curl command:")
    print(curl_cmd)
    print("\n" + "="*60 + "\n")
    
    # Step 1: Parse the curl command
    parsed = parse_curl.invoke(curl_cmd)
    print("🔎 Parsed result:")
    print(json.dumps(parsed, indent=2))
    print("\n" + "="*60 + "\n")
    
    # Step 2: Analyze the request
    analysis = analyze_request.invoke({"parsed_request": parsed})
    print("📊 Request analysis:")
    print(f"  • Method: {analysis['method']}")
    print(f"  • Content Type: {analysis['content_type']}")
    print(f"  • Has Authentication: {analysis['has_authentication']}")
    print(f"  • Has Data: {analysis['has_data']}")
    print(f"  • Is JSON: {analysis['is_json']}")
    print(f"  • Data Fields: {analysis['data_fields']}")
    print("\n" + "="*60 + "\n")
    
    # Step 3: Generate pytest code using the generator agent
    print("🔧 Generator agent creating test cases...")
    
    generation_request = f"""Generate comprehensive pytest test code for this API request:

PARSED REQUEST:
{json.dumps(parsed, indent=2)}

REQUEST ANALYSIS:
{json.dumps(analysis, indent=2)}

Remember to generate AT LEAST the 4 required test cases (200, 400, 405, 415) plus additional relevant tests based on the request characteristics."""

    generator_response = invoke_subagent(agent, "generator-agent", generation_request)
    generated_code = extract_code_from_response(generator_response)
    
    if not generated_code or "import" not in generated_code:
        print("⚠️ Generator didn't produce valid code, retrying with explicit instructions...")
        
        explicit_request = f"""Create a complete pytest file for testing this API:
URL: {parsed['url']}
Method: {parsed['method']}
Headers: {json.dumps(parsed['headers'])}
Data: {json.dumps(parsed['data'])}

MUST include these tests at minimum:
1. test_valid_request_success() - 200 OK
2. test_invalid_data_bad_request() - 400 Bad Request (add extra fields)
3. test_method_not_allowed() - 405 Method Not Allowed
4. test_unsupported_media_type() - 415 Unsupported Media Type

Also add tests for:
- 401 Unauthorized (if auth headers present)
- 404 Not Found (wrong endpoint)
- Malformed data tests
- Any other relevant scenarios

Start with ```python and end with ```"""
        
        generator_response = invoke_subagent(agent, "generator-agent", explicit_request)
        generated_code = extract_code_from_response(generator_response)
    
    # Step 4: Review and enhance with critic agent
    print("🔍 Critic agent reviewing and enhancing tests...")
    
    critic_request = f"""Review this pytest code and ensure it has comprehensive test coverage:

ORIGINAL REQUEST ANALYSIS:
- Method: {analysis['method']}
- Content Type: {analysis['content_type']}
- Has Auth: {analysis['has_authentication']}
- Is JSON: {analysis['is_json']}

GENERATED CODE:
```python
{generated_code}
```

Ensure it has AT LEAST these 4 tests: 200, 400, 405, 415
Add any missing tests that would improve coverage."""

    critic_response = invoke_subagent(agent, "critic-agent", critic_request)
    final_code = extract_code_from_response(critic_response)
    
    # Use generated code if critic didn't return valid code
    if not final_code or "import" not in final_code:
        final_code = generated_code
    
    # Step 5: Save the final code
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_code)
    
    print(f"\n✅ Test file generated at {output_path}")
    print("\n" + "="*60 + "\n")
    
    # Validate test functions
    print("✔️ Test validation:")
    
    # Check for required tests
    required_tests = [
        ("test_valid_request", "200/201 Success"),
        ("test_invalid_data", "400 Bad Request"),
        ("test_method_not_allowed", "405 Method Not Allowed"),
        ("test_unsupported_media_type", "415 Unsupported Media Type"),
    ]
    
    for test_pattern, description in required_tests:
        if test_pattern in final_code:
            print(f"  ✅ {description} test found")
        else:
            print(f"  ❌ {description} test missing")
    
    # Check for additional tests
    additional_tests = [
        ("test_unauthorized", "401 Unauthorized"),
        ("test_not_found", "404 Not Found"),
        ("test_timeout", "Timeout"),
        ("test_malformed", "Malformed data"),
        ("test_empty", "Empty data"),
        ("test_missing", "Missing fields"),
    ]
    
    print("\n📋 Additional tests found:")
    found_additional = False
    for test_pattern, description in additional_tests:
        if test_pattern in final_code:
            print(f"  ✅ {description} test")
            found_additional = True
    
    if not found_additional:
        print("  ℹ️ No additional tests found")
    
    # Count total test functions
    test_count = final_code.count("def test_")
    print(f"\n📊 Total test functions generated: {test_count}")
    
    print("\n" + "="*60 + "\n")
    print("📄 Generated test file preview (first 50 lines):")
    lines = final_code.split('\n')
    preview = '\n'.join(lines[:50])
    print(preview)
    if len(lines) > 50:
        print(f"\n... ({len(lines) - 50} more lines)")
    
    return final_code


if __name__ == "__main__":
    # Example curl commands to test
    examples = [
        # JSON API with authentication
        '''curl https://sample-api.com/api/users --headers application/json --headers "Access-Token: qsyzpabxpan" --data '{"name":"Athul", "email":"athul@xfactr.com"}' ''',
        
        # Simple POST request
        '''curl -X POST https://api.example.com/users -H "Content-Type: application/json" -H "Authorization: Bearer token123" -d '{"username": "john", "age": 30}' ''',
        
        # File upload
        '''curl -X POST https://api.example.com/upload -H "Authorization: Bearer token123" -H "Content-Type: image/jpeg" --data-binary "@image.jpg" ''',
        
        # Form data
        '''curl -X POST https://api.example.com/form -H "Content-Type: application/x-www-form-urlencoded" -d "name=John&email=john@example.com" ''',
        
        # GET request with auth
        '''curl -X GET https://api.example.com/data -H "API-Key: abc123" ''',
    ]
    
    # Process the first example
    print("🚀 API Test Generator - Dynamic Test Case Generation")
    print("="*60)
    
    curl_cmd = examples[0]  # You can change this to test different examples
    process_curl_command(curl_cmd)