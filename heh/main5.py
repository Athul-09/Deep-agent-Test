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


# ---------- Core function: extract field schema ----------
def _extract_field_schema(data):
    """Extract field schema with validation rules from data structure."""
    if not isinstance(data, dict):
        return {}
    
    schema = {}
    
    def extract_validation_rules(description):
        """Extract validation rules from description text."""
        rules = {}
        desc_lower = description.lower()
        
        # Email validation
        if 'email' in desc_lower and ('format' in desc_lower or 'valid' in desc_lower):
            rules['email'] = True
            
        # Uppercase validation
        if 'uppercase' in desc_lower or 'starts with uppercase' in desc_lower or 'start with uppercase' in desc_lower:
            rules['starts_uppercase'] = True
            
        # No numbers validation
        if 'no numbers' in desc_lower or 'not have any numbers' in desc_lower:
            rules['no_numbers'] = True
            
        # Length validations
        min_length_match = re.search(r'(?:min|minimum|at least)\s*(\d+)', desc_lower)
        if min_length_match:
            rules['min_length'] = int(min_length_match.group(1))
            
        max_length_match = re.search(r'(?:max|maximum|no more than)\s*(\d+)', desc_lower)
        if max_length_match:
            rules['max_length'] = int(max_length_match.group(1))
            
        # Numeric validations
        if 'numeric' in desc_lower or 'number' in desc_lower:
            rules['numeric'] = True
            
        # Value range validations
        range_match = re.search(r'between\s*(\d+)\s*and\s*(\d+)', desc_lower)
        if range_match:
            rules['min_value'] = int(range_match.group(1))
            rules['max_value'] = int(range_match.group(2))
        else:
            min_value_match = re.search(r'(?:min value|minimum value|at least)\s*(\d+)', desc_lower)
            if min_value_match:
                rules['min_value'] = int(min_value_match.group(1))
                
            max_value_match = re.search(r'(?:max value|maximum value|no more than)\s*(\d+)', desc_lower)
            if max_value_match:
                rules['max_value'] = int(max_value_match.group(1))
            
        # Pattern validations
        if 'phone' in desc_lower:
            rules['phone'] = True
        if 'url' in desc_lower or 'website' in desc_lower:
            rules['url'] = True
        if 'date' in desc_lower:
            rules['date'] = True
            
        return rules
    
    for field_name, field_info in data.items():
        if isinstance(field_info, dict):
            # New format with value, description, required
            if 'value' in field_info:
                schema[field_name] = {
                    'value': field_info.get('value'),
                    'description': field_info.get('description', ''),
                    'required': field_info.get('required', False),
                    'validation_rules': extract_validation_rules(field_info.get('description', ''))
                }
            else:
                # Handle nested objects
                nested_schema = _extract_field_schema(field_info)
                if nested_schema:
                    schema[field_name] = nested_schema
        else:
            # Simple field with just value
            schema[field_name] = {
                'value': field_info,
                'description': '',
                'required': False,
                'validation_rules': {}
            }
    
    return schema


# ---------- Tool wrapper for agent ----------
@tool("extract_field_schema")
def extract_field_schema_tool(data):
    """LangChain Tool wrapper for extract_field_schema."""
    return _extract_field_schema(data)


# ---------- Tool: analyze request type with field validation ----------
@tool("analyze_request_type_enhanced")
def analyze_request_type_enhanced(parsed_request: dict):
    """Analyzes the request type and suggests appropriate test scenarios including field validation."""
    headers = parsed_request.get('headers', {})
    data = parsed_request.get('data', {})
    method = parsed_request.get('method', 'GET')
    
    # Extract field schema - FIX: call raw function, not tool
    field_schema = _extract_field_schema(data) if isinstance(data, dict) else {}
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
    
    # Base scenarios
    scenarios = {
        'valid_success': {
            'name': 'test_valid_success',
            'description': 'Valid request should succeed',
            'expected_status': 200 if method in ['GET', 'POST', 'PUT'] else 204,
            'modifications': {},
            'category': 'basic'
        }
    }
    
    # Add field-level validation scenarios
    if field_schema:
        # Test required fields
        required_fields = [field for field, info in field_schema.items() 
                          if isinstance(info, dict) and info.get('required', False)]
        
        for field in required_fields:
            scenarios[f'missing_{field}'] = {
                'name': f'test_missing_{field}',
                'description': f'Missing required field {field} should cause error',
                'expected_status': 400,
                'modifications': {'remove_field': field},
                'category': 'field_validation'
            }
            
            scenarios[f'empty_{field}'] = {
                'name': f'test_empty_{field}',
                'description': f'Empty required field {field} should cause error',
                'expected_status': 400,
                'modifications': {'empty_field': field},
                'category': 'field_validation'
            }
            
            scenarios[f'null_{field}'] = {
                'name': f'test_null_{field}',
                'description': f'Null required field {field} should cause error',
                'expected_status': 400,
                'modifications': {'null_field': field},
                'category': 'field_validation'
            }
        
        # Test validation rules for each field
        for field_name, field_info in field_schema.items():
            if not isinstance(field_info, dict):
                continue
                
            validation_rules = field_info.get('validation_rules', {})
            field_value = field_info.get('value')
            
            # Email validation tests
            if validation_rules.get('email'):
                scenarios[f'invalid_email_{field_name}'] = {
                    'name': f'test_invalid_email_{field_name}',
                    'description': f'Invalid email format for {field_name} should be rejected',
                    'expected_status': 400,
                    'modifications': {'field_value': {field_name: 'invalid-email'}},
                    'category': 'field_validation'
                }
                
                scenarios[f'malformed_email_{field_name}'] = {
                    'name': f'test_malformed_email_{field_name}',
                    'description': f'Malformed email for {field_name} should be rejected',
                    'expected_status': 400,
                    'modifications': {'field_value': {field_name: '@invalid.com'}},
                    'category': 'field_validation'
                }
            
            # Uppercase validation tests
            if validation_rules.get('starts_uppercase'):
                scenarios[f'lowercase_start_{field_name}'] = {
                    'name': f'test_lowercase_start_{field_name}',
                    'description': f'Lowercase start for {field_name} should be rejected',
                    'expected_status': 400,
                    'modifications': {'field_value': {field_name: 'lowercase'}},
                    'category': 'field_validation'
                }
            
            # No numbers validation tests
            if validation_rules.get('no_numbers'):
                scenarios[f'contains_numbers_{field_name}'] = {
                    'name': f'test_contains_numbers_{field_name}',
                    'description': f'Numbers in {field_name} should be rejected',
                    'expected_status': 400,
                    'modifications': {'field_value': {field_name: f'{field_value}123' if field_value else 'Test123'}},
                    'category': 'field_validation'
                }
            
            # Length validation tests
            if 'min_length' in validation_rules:
                min_len = validation_rules['min_length']
                short_value = 'x' * (min_len - 1) if min_len > 1 else ''
                scenarios[f'too_short_{field_name}'] = {
                    'name': f'test_too_short_{field_name}',
                    'description': f'Too short value for {field_name} should be rejected',
                    'expected_status': 400,
                    'modifications': {'field_value': {field_name: short_value}},
                    'category': 'field_validation'
                }
            
            if 'max_length' in validation_rules:
                max_len = validation_rules['max_length']
                long_value = 'x' * (max_len + 1)
                scenarios[f'too_long_{field_name}'] = {
                    'name': f'test_too_long_{field_name}',
                    'description': f'Too long value for {field_name} should be rejected',
                    'expected_status': 400,
                    'modifications': {'field_value': {field_name: long_value}},
                    'category': 'field_validation'
                }
            
            # Numeric validation tests
            if validation_rules.get('numeric'):
                scenarios[f'non_numeric_{field_name}'] = {
                    'name': f'test_non_numeric_{field_name}',
                    'description': f'Non-numeric value for {field_name} should be rejected',
                    'expected_status': 400,
                    'modifications': {'field_value': {field_name: 'not_a_number'}},
                    'category': 'field_validation'
                }
            
            # Value range tests
            if 'min_value' in validation_rules:
                min_val = validation_rules['min_value']
                scenarios[f'below_min_{field_name}'] = {
                    'name': f'test_below_min_{field_name}',
                    'description': f'Value below minimum for {field_name} should be rejected',
                    'expected_status': 400,
                    'modifications': {'field_value': {field_name: min_val - 1}},
                    'category': 'field_validation'
                }
            
            if 'max_value' in validation_rules:
                max_val = validation_rules['max_value']
                scenarios[f'above_max_{field_name}'] = {
                    'name': f'test_above_max_{field_name}',
                    'description': f'Value above maximum for {field_name} should be rejected',
                    'expected_status': 400,
                    'modifications': {'field_value': {field_name: max_val + 1}},
                    'category': 'field_validation'
                }
    
    # Content-type specific scenarios
    if 'json' in content_type:
        scenarios.update({
            'invalid_extra_field': {
                'name': 'test_invalid_extra_field',
                'description': 'Extra field should cause validation error',
                'expected_status': 400,
                'modifications': {'add_field': {'extra_field': 'unexpected'}},
                'category': 'content_type'
            },
            'invalid_content_type': {
                'name': 'test_invalid_content_type',
                'description': 'Wrong content type should be rejected',
                'expected_status': 415,
                'modifications': {'content_type': 'image/jpeg'},
                'category': 'content_type'
            },
            'empty_json': {
                'name': 'test_empty_json',
                'description': 'Empty JSON should be handled',
                'expected_status': 400,
                'modifications': {'data': {}},
                'category': 'content_type'
            },
            'malformed_json': {
                'name': 'test_malformed_json',
                'description': 'Malformed JSON should be rejected',
                'expected_status': 400,
                'modifications': {'raw_data': '{"invalid": json}'},
                'category': 'content_type'
            }
        })
    elif 'image' in content_type or 'video' in content_type or 'audio' in content_type or has_file_upload:
        scenarios.update({
            'invalid_file_size': {
                'name': 'test_invalid_file_size',
                'description': 'File too large should be rejected',
                'expected_status': 413,
                'modifications': {'file_size': 'large'},
                'category': 'content_type'
            },
            'invalid_content_type': {
                'name': 'test_invalid_content_type', 
                'description': 'Wrong content type should be rejected',
                'expected_status': 415,
                'modifications': {'content_type': 'application/json'},
                'category': 'content_type'
            },
            'missing_file': {
                'name': 'test_missing_file',
                'description': 'Request without file should fail',
                'expected_status': 400,
                'modifications': {'data': None},
                'category': 'content_type'
            },
            'corrupted_file': {
                'name': 'test_corrupted_file',
                'description': 'Corrupted file should be rejected',
                'expected_status': 422,
                'modifications': {'file_content': 'corrupted'},
                'category': 'content_type'
            }
        })
    elif 'form' in content_type or 'x-www-form-urlencoded' in content_type:
        scenarios.update({
            'missing_required_field': {
                'name': 'test_missing_required_field',
                'description': 'Missing required field should cause error',
                'expected_status': 400,
                'modifications': {'remove_first_field': True},
                'category': 'content_type'
            },
            'invalid_content_type': {
                'name': 'test_invalid_content_type',
                'description': 'Wrong content type should be rejected',
                'expected_status': 415,
                'modifications': {'content_type': 'image/png'},
                'category': 'content_type'
            },
            'empty_form': {
                'name': 'test_empty_form',
                'description': 'Empty form data should be handled',
                'expected_status': 400,
                'modifications': {'data': ''},
                'category': 'content_type'
            }
        })
    
    # Method-specific scenario
    wrong_method = 'GET' if method == 'POST' else 'POST'
    scenarios['wrong_method'] = {
        'name': 'test_method_not_allowed',
        'description': f'Wrong HTTP method should be rejected',
        'expected_status': 405,
        'modifications': {'method': wrong_method},
        'category': 'method'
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
        'field_schema': field_schema,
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
    "description": "Analyzes request type and suggests appropriate test scenarios including field validation.",
    "prompt": "You are an API request analyzer. Analyze the parsed request and determine appropriate test scenarios based on content type, request structure, and field validation rules.",
    "tools": ["analyze_request_type_enhanced", "extract_field_schema"],
}

generator_agent = {
    "name": "generator-agent",
    "description": "Generates complete pytest test functions from parsed curl command and analysis with field validation.",
    "prompt": """You are an expert Python test generator that creates comprehensive pytest test files with detailed field validation.

Your task is to generate a complete Python pytest test file based on the parsed API request and test scenarios provided.

IMPORTANT RULES:
1. Generate a complete, runnable Python file
2. Import all necessary modules (pytest, requests, json, io, re for validation)
3. Define constants from the parsed request (BASE_URL, HEADERS, DATA/FORM_DATA/etc)
4. Create helper functions for data manipulation
5. Create one test function for each scenario in the analysis
6. Handle different content types correctly:
   - For JSON: use json parameter in requests
   - For file uploads: create mock files using files parameter
   - For form data: use data parameter
   - For XML: use data parameter with string content
   - For binary: use data parameter with bytes
7. Apply the modifications specified in each scenario
8. Assert the expected status code for each test
9. Handle file references (like @filename) by creating mock file content
10. For field validation tests, create appropriate test data based on validation rules
11. Include helper functions for data manipulation and validation

For field validation scenarios, look at the 'modifications' field:
- 'remove_field': Remove the specified field from request data
- 'empty_field': Set the specified field to empty string
- 'null_field': Set the specified field to None/null
- 'field_value': Update specific field values
- 'add_field': Add extra fields to the data

Generate the complete Python code that can be saved and run immediately.

Output the Python code inside a markdown code block like this:
```python
# Your complete Python code here
```""",
    "tools": [],
}

critic_agent = {
    "name": "critic-agent",
    "description": "Reviews and ensures the generated pytest code is complete and correct with field validation.",
    "prompt": """You are a Python code reviewer specializing in pytest tests with field validation.

Review the provided Python code and ensure:
1. It has all required imports (pytest, requests, json, re, and any other needed modules)
2. It defines appropriate constants (BASE_URL, HEADERS, and data constants)
3. It has test functions matching ALL the provided scenarios
4. Each test function uses proper assertions for expected status codes
5. The code handles different content types correctly
6. The code includes field validation tests
7. Helper functions for data manipulation are present and correct
8. File uploads use the files parameter, not data parameter
9. JSON requests use the json parameter, not data parameter
10. Field validation modifications are applied correctly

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
    tools=[parse_curl, extract_field_schema_tool, analyze_request_type_enhanced],
    instructions="Process curl commands to generate comprehensive pytest test files with field validation based on request type.",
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


def generate_sample_test_code(analysis, parsed, field_schema):
    """Generate a sample test code when AI generation fails"""
    content_type = analysis.get('content_type', 'application/json')
    scenarios = analysis.get('scenarios', {})
    
    imports = [
        "import pytest",
        "import requests", 
        "import json",
        "import re",
        "from copy import deepcopy"
    ]
    
    if analysis.get('request_type') == 'file_upload':
        imports.append("from io import BytesIO")
        
    code_lines = imports + [
        "",
        "# API Configuration", 
        f"BASE_URL = '{parsed.get('url', 'https://api.example.com/endpoint')}'",
        f"HEADERS = {repr(parsed.get('headers', {}))}",
        ""
    ]
    
    # Add base data
    if isinstance(parsed.get('data'), dict):
        # Convert enhanced format to simple format for requests
        simple_data = {}
        for field, info in parsed['data'].items():
            if isinstance(info, dict) and 'value' in info:
                simple_data[field] = info['value']
            else:
                simple_data[field] = info
        code_lines.append(f"BASE_DATA = {repr(simple_data)}")
    else:
        code_lines.append(f"BASE_DATA = {repr(parsed.get('data', {}))}")
    
    code_lines.extend([
        "",
        "",
        "def get_test_data(**modifications):",
        "    '''Helper function to modify test data based on scenario requirements'''",
        "    data = deepcopy(BASE_DATA)",
        "    ",
        "    # Apply modifications",
        "    if 'remove_field' in modifications:",
        "        field = modifications['remove_field']", 
        "        data.pop(field, None)",
        "    ",
        "    if 'empty_field' in modifications:",
        "        field = modifications['empty_field']",
        "        data[field] = ''",
        "    ",
        "    if 'null_field' in modifications:",
        "        field = modifications['null_field']",
        "        data[field] = None",
        "    ",
        "    if 'field_value' in modifications:",
        "        for field, value in modifications['field_value'].items():",
        "            data[field] = value",
        "    ",
        "    if 'add_field' in modifications:",
        "        data.update(modifications['add_field'])",
        "    ",
        "    return data",
        "",
        ""
    ])
    
    # Generate test functions
    for scenario_key, scenario in scenarios.items():
        test_name = scenario.get('name', f'test_{scenario_key}')
        expected_status = scenario.get('expected_status', 200)
        modifications = scenario.get('modifications', {})
        
        code_lines.extend([
            f"def {test_name}():",
            f"    '''Test: {scenario.get('description', 'API test')}'''",
            "    headers = HEADERS.copy()",
            ""
        ])
        
        # Handle modifications
        if 'content_type' in modifications:
            code_lines.append(f"    headers['Content-Type'] = '{modifications['content_type']}'")
        
        if 'method' in modifications:
            method = modifications['method']
        else:
            method = parsed.get('method', 'POST')
            
        # Handle data modifications
        if modifications.get('data') == {}:
            code_lines.append("    test_data = {}")
        elif modifications.get('data') is None:
            code_lines.append("    test_data = None")
        elif 'raw_data' in modifications:
            # For malformed JSON tests
            code_lines.extend([
                f"    # Malformed data test",
                f"    response = requests.{method.lower()}(BASE_URL, data='{modifications['raw_data']}', headers=headers)",
                f"    assert response.status_code == {expected_status}",
                f"    return",
                ""
            ])
            continue
        else:
            # Use helper function
            mod_params = []
            for key, value in modifications.items():
                if key not in ['method', 'content_type']:
                    mod_params.append(f"{key}={repr(value)}")
            
            if mod_params:
                code_lines.append(f"    test_data = get_test_data({', '.join(mod_params)})")
            else:
                code_lines.append("    test_data = get_test_data()")
        
        # Make request based on content type
        if 'json' in content_type:
            code_lines.append(f"    response = requests.{method.lower()}(BASE_URL, json=test_data, headers=headers)")
        else:
            code_lines.append(f"    response = requests.{method.lower()}(BASE_URL, data=test_data, headers=headers)")
        
        code_lines.extend([
            f"    assert response.status_code == {expected_status}",
            ""
        ])
    
    return "\n".join(code_lines)


if __name__ == "__main__":
    # Test with enhanced field validation example
    curl_examples = [
        # Enhanced JSON example with field validation
        '''curl https://api.example.com/users --headers application/json --headers "Authorization: Bearer token123" --data '{"name":{"value":"Athul","description":"it should start with uppercase and it should not have any numbers in it","required":true},"email":{"value":"athul@xfactr.com","description":"it should be proper email format","required":true},"age":{"value":25,"description":"should be numeric and between 18 and 100","required":false},"phone":{"value":"1234567890","description":"should be phone format and minimum 10 characters","required":false}}'
        ''',
        
        # Simple JSON example 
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
    
    # Use the enhanced example by default (change index to test different examples)
    example_index = 0  # Change to 0, 1, 2, 3, 4, 5, or 6 to test different types
    curl_cmd = curl_examples[example_index]

    print("🚀 Original curl command:")
    print(curl_cmd)
    print("\n" + "="*80 + "\n")

    # Step 1: Parse the curl command
    print("📋 Step 1: Parsing curl command...")
    try:
        parsed = parse_curl.invoke(curl_cmd)
        print("✅ Parsing successful!")
        print("🔍 Parsed result:")
        print(json.dumps(parsed, indent=2))
    except Exception as e:
        print(f"❌ Parsing failed: {e}")
        exit(1)
    
    print("\n" + "="*80 + "\n")

    # Step 2: Extract field schema (if applicable)
    field_schema = {}
    if isinstance(parsed.get('data'), dict):
        print("📋 Step 2: Extracting field schema...")
        try:
            field_schema = extract_field_schema(parsed['data'])
            if field_schema:
                print("✅ Field schema extracted!")
                print("📋 Field Schema:")
                print(json.dumps(field_schema, indent=2))
                
                # Show validation summary
                print("\n🔍 Validation Rules Summary:")
                for field_name, field_info in field_schema.items():
                    if isinstance(field_info, dict):
                        required = "✅ Required" if field_info.get('required', False) else "⚪ Optional"
                        rules = field_info.get('validation_rules', {})
                        rules_text = f", {len(rules)} rules: {list(rules.keys())}" if rules else ", no rules"
                        print(f"  🔸 {field_name}: {required}{rules_text}")
            else:
                print("⚪ No enhanced field schema found (using simple format)")
        except Exception as e:
            print(f"⚠️ Field schema extraction failed: {e}")
    else:
        print("⚪ Step 2: Skipping field schema extraction (not applicable for this request type)")
    
    print("\n" + "="*80 + "\n")

    # Step 3: Analyze request type and determine test scenarios
    print("🔍 Step 3: Analyzing request and generating test scenarios...")
    try:
        analysis = analyze_request_type_enhanced.invoke({"parsed_request": parsed})
        print("✅ Analysis complete!")
        print("🔍 Enhanced Request Analysis:")
        print(f"  📄 Content type: {analysis['content_type']}")
        print(f"  🎯 Request type: {analysis['request_type']}")
        print(f"  📁 Has file upload: {analysis.get('has_file_upload', False)}")
        print(f"  📊 Total scenarios generated: {len(analysis['scenarios'])}")
        
        # Group scenarios by category
        categories = {}
        for scenario_key, scenario in analysis['scenarios'].items():
            category = scenario.get('category', 'other')
            if category not in categories:
                categories[category] = []
            categories[category].append(scenario['name'])
        
        print(f"  🔍 Scenarios by category:")
        for category, tests in categories.items():
            print(f"    🔸 {category.title()}: {len(tests)} tests")
            for test in tests[:3]:  # Show first 3 tests
                print(f"      - {test}")
            if len(tests) > 3:
                print(f"      ... and {len(tests) - 3} more")
                
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        exit(1)
    
    print("\n" + "="*80 + "\n")

    # Step 4: Generate pytest code using the generator agent
    print("🔧 Step 4: Generating comprehensive pytest code with field validation...")
    
    # Create a detailed prompt for the generator agent
    generation_prompt = f"""Generate a complete Python pytest test file for this API request with comprehensive field validation.

PARSED REQUEST DETAILS:
- URL: {parsed['url']}
- Method: {parsed['method']}
- Headers: {json.dumps(parsed['headers'], indent=2)}
- Data: {json.dumps(parsed['data'], indent=2)}

FIELD SCHEMA:
{json.dumps(analysis.get('field_schema', {}), indent=2)}

REQUEST ANALYSIS:
- Content Type: {analysis['content_type']}
- Request Type: {analysis['request_type']}
- Has File Upload: {analysis.get('has_file_upload', False)}

TEST SCENARIOS TO GENERATE ({len(analysis['scenarios'])} total):
{json.dumps({k: {'name': v['name'], 'description': v['description'], 'expected_status': v['expected_status'], 'modifications': v['modifications']} for k, v in analysis['scenarios'].items()}, indent=2)}

Remember to:
1. Import all necessary modules (pytest, requests, json, re for validation, io for files if needed)
2. Define BASE_URL, HEADERS, and appropriate data constants
3. Create helper functions for data manipulation
4. Create one test function for each scenario above
5. Apply the modifications specified in each scenario correctly
6. Assert the expected status code for each test
7. Handle field validation modifications properly:
   - remove_field: Remove specified field from data
   - empty_field: Set field to empty string
   - null_field: Set field to None
   - field_value: Update specific field values
   - add_field: Add extra fields to data
8. Handle the content type '{analysis['content_type']}' correctly
9. For file uploads, create mock file content
10. Make sure the code is complete and can run immediately

Generate the complete Python code now."""

    generated_code = ""
    try:
        # Method 1: Try invoking through the agent
        print("  🤖 Attempting to invoke generator agent...")
        generator_response = agent.invoke({
            "messages": [HumanMessage(content=generation_prompt)],
            "subagent": "generator-agent"
        })
        
        # Extract content from the response
        if isinstance(generator_response, dict) and 'messages' in generator_response:
            generated_content = get_ai_content_from_messages(generator_response['messages'])
        else:
            generated_content = str(generator_response)
            
        generated_code = extract_code_from_response(generated_content)
        
        if generated_code and "import" in generated_code:
            print("  ✅ Agent generation successful!")
        else:
            raise Exception("No valid code generated")
            
    except Exception as e:
        print(f"  ⚠️ Agent invocation failed: {e}")
        print("  🔄 Trying direct invocation...")
        
        try:
            # Method 2: Fallback to direct invocation
            generated_content = invoke_subagent_directly("generator-agent", generation_prompt)
            generated_code = extract_code_from_response(generated_content)
            
            if generated_code and "import" in generated_code:
                print("  ✅ Direct invocation successful!")
            else:
                raise Exception("No valid code from direct invocation")
                
        except Exception as e2:
            print(f"  ⚠️ Direct invocation also failed: {e2}")
            print("  🔄 Using fallback generator...")
            
            # Method 3: Fallback to manual generation
            generated_code = generate_sample_test_code(analysis, parsed, field_schema)
            print("  ✅ Fallback generation successful!")
    
    print(f"  📄 Generated code length: {len(generated_code)} characters")
    print("\n" + "="*80 + "\n")
    
    # Step 5: Review the code with the critic agent
    print("🔍 Step 5: Reviewing generated code with critic agent...")
    
    critic_prompt = f"""Review this pytest code for an API with content type '{analysis['content_type']}' and request type '{analysis['request_type']}'.

The code should have test functions for these scenarios:
{json.dumps({k: {'name': v['name'], 'expected_status': v['expected_status'], 'category': v.get('category', 'other')} for k, v in analysis['scenarios'].items()}, indent=2)}

Field Schema Validation Requirements:
{json.dumps(analysis.get('field_schema', {}), indent=2)}

CODE TO REVIEW:
```python
{generated_code}
```

Make sure:
1. All test functions are present and correct
2. Field validation tests properly handle the modifications
3. Helper functions for data manipulation work correctly
4. Required field tests (missing, empty, null) are implemented
5. Validation rule tests (email, uppercase, numbers, etc.) are implemented
6. Fix any issues and ensure completeness"""

    final_code = generated_code  # Default to generated code
    
    try:
        print("  🤖 Invoking critic agent...")
        critic_response = agent.invoke({
            "messages": [HumanMessage(content=critic_prompt)],
            "subagent": "critic-agent"
        })
        
        if isinstance(critic_response, dict) and 'messages' in critic_response:
            critic_content = get_ai_content_from_messages(critic_response['messages'])
        else:
            critic_content = str(critic_response)
            
        reviewed_code = extract_code_from_response(critic_content)
        
        # If critic returned valid code, use it
        if reviewed_code and "import" in reviewed_code and len(reviewed_code) > len(generated_code) * 0.8:
            final_code = reviewed_code
            print("  ✅ Code review completed with improvements!")
        else:
            print("  ⚪ Code review completed, no major changes needed")
            
    except Exception as e:
        print(f"  ⚠️ Critic agent failed: {e}, using generated code as-is")
    
    print("\n" + "="*80 + "\n")

    # Step 6: Save the final code
    print("💾 Step 6: Saving the final test file...")
    
    os.makedirs("tests", exist_ok=True)
    
    # Create filename based on request type
    request_type = analysis['request_type']
    timestamp = ""
    try:
        from datetime import datetime
        timestamp = datetime.now().strftime("_%Y%m%d_%H%M%S")
    except:
        pass
        
    output_path = f"tests/test_api_{request_type}_enhanced{timestamp}.py"
    
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(final_code)
        print(f"✅ Enhanced test file saved successfully!")
        print(f"📁 File location: {output_path}")
    except Exception as e:
        print(f"❌ Failed to save file: {e}")
        print("📄 Printing code to console instead:")
        print(final_code)
        
    print("\n" + "="*80 + "\n")
    print("📄 Final test file preview (first 50 lines):")
    print("-" * 80)
    lines = final_code.split('\n')
    for i, line in enumerate(lines[:50], 1):
        print(f"{i:3}: {line}")
    if len(lines) > 50:
        print(f"... ({len(lines) - 50} more lines)")
    print("-" * 80)
    
    # Step 7: Validation and Summary
    print("\n" + "="*80 + "\n")
    print("✔️ Step 7: Validation and Summary")
    
    missing_tests = []
    categories_found = {}
    
    for scenario_key, scenario in analysis['scenarios'].items():
        test_name = scenario['name']
        category = scenario.get('category', 'other')
        
        if category not in categories_found:
            categories_found[category] = {'found': 0, 'missing': []}
        
        if f"def {test_name}" in final_code:
            print(f"  ✅ {test_name} found (expects {scenario['expected_status']}) [{category}]")
            categories_found[category]['found'] += 1
        else:
            print(f"  ❌ {test_name} missing (expects {scenario['expected_status']}) [{category}]")
            missing_tests.append(test_name)
            categories_found[category]['missing'].append(test_name)
    
    print(f"\n📊 Final Summary:")
    print("=" * 50)
    print(f"🔍 Request Analysis:")
    print(f"  • Request Type: {analysis['request_type']}")
    print(f"  • Content Type: {analysis['content_type']}")
    print(f"  • HTTP Method: {analysis.get('method', 'Unknown')}")
    print(f"  • Has File Upload: {'Yes' if analysis.get('has_file_upload') else 'No'}")
    
    if field_schema:
        required_fields = [f for f, info in field_schema.items() 
                          if isinstance(info, dict) and info.get('required', False)]
        print(f"\n📋 Field Validation:")
        print(f"  • Total Fields: {len(field_schema)}")
        print(f"  • Required Fields: {len(required_fields)} ({', '.join(required_fields) if required_fields else 'None'})")
        
        total_rules = sum(len(info.get('validation_rules', {})) 
                         for info in field_schema.values() 
                         if isinstance(info, dict))
        print(f"  • Total Validation Rules: {total_rules}")
    
    print(f"\n🧪 Test Generation:")
    print(f"  • Total Scenarios Generated: {len(analysis['scenarios'])}")
    
    for category, info in categories_found.items():
        total_in_category = info['found'] + len(info['missing'])
        success_rate = (info['found'] / total_in_category * 100) if total_in_category > 0 else 0
        print(f"  • {category.title()} Tests: {info['found']}/{total_in_category} ({success_rate:.1f}%)")
    
    overall_success = (len(analysis['scenarios']) - len(missing_tests)) / len(analysis['scenarios']) * 100
    print(f"  • Overall Success Rate: {len(analysis['scenarios']) - len(missing_tests)}/{len(analysis['scenarios'])} ({overall_success:.1f}%)")
    
    if missing_tests:
        print(f"\n⚠️ Missing Tests ({len(missing_tests)}):")
        for category, info in categories_found.items():
            if info['missing']:
                print(f"  🔸 {category.title()}: {', '.join(info['missing'])}")
    else:
        print(f"\n🎉 All tests generated successfully!")
    
    print(f"\n💾 Output:")
    print(f"  • File: {output_path}")
    print(f"  • Size: {len(final_code)} characters, {len(final_code.split())} lines")
    
    # print(f"\n🚀 Next Steps:")
    # print(f"  1. Review the generated test file: {output_path}")
    # print(f"  2. Install dependencies: pip install pytest requests")
    # print(f"  3. Run tests: pytest {output_path} -v")
    # print(f"  4. Customize the BASE_URL and authentication as needed")
    
    if analysis.get('request_type') == 'file_upload':
        print(f"  5. Create sample files for file upload tests")
    
    print("=" * 80)