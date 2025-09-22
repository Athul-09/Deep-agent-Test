import asyncio
import re
import os
import json
import logging
import shutil
from time import time
from langchain_ollama import ChatOllama
from uncurl import parse_context
import aiohttp
import pynvml
import ast
from dotenv import load_dotenv
from typing import Optional, Dict


load_dotenv()
 
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("test_generator.log")
    ]
)
logger = logging.getLogger(__name__)
 
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:latest")
MAX_CONCURRENT_REQUESTS = int(os.getenv("MAX_CONCURRENT", "1"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "120"))
OLLAMA_HOST = os.getenv("BASE_URL","http://10.151.53.38:11434")

llm = ChatOllama(base_url=OLLAMA_HOST,model= MODEL_NAME, temperature=0.1, top_p=0.9)

 
def redact_sensitive_data(curl_command: str) -> str:
    """Redact sensitive tokens from cURL commands"""
    patterns = [
        (r"(-H\s*['\"]Authorization:\s*(?:Bearer\s+)?)[^ '\"]+", r"\1[REDACTED]"),
        (r"(-H\s*['\"]AccessToken:\s*)[^ '\"]+", r"\1[REDACTED]"),
        (r"(-H\s*['\"]RefreshToken:\s*)[^ '\"]+", r"\1[REDACTED]"),
        (r"(-H\s*['\"]Api-Key:\s*)[^ '\"]+", r"\1[REDACTED]"),
        (r"(-H\s*['\"]Token:\s*)[^ '\"]+", r"\1[REDACTED]"),
        (r"([?&](?:token|access_token|refresh_token)=)[^&]+", r"\1[REDACTED]"),
    ]
   
    for pattern, replacement in patterns:
        curl_command = re.sub(pattern, replacement, curl_command, flags=re.IGNORECASE)
    return curl_command
 
def postman_to_curl(postman_json_path):
    try:
        with open(postman_json_path, 'r', encoding='utf-8') as f:
            collection = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.error(f"Error processing Postman file: {str(e)}")
        raise
 
    curl_commands = []
    for item in collection.get('item', []):
        try:
            req = item.get('request', {})
            method = req.get('method', 'GET').upper()
            url = req.get('url', {})
            raw_url = url.get('raw', '') if isinstance(url, dict) else url
 
            headers = req.get('header', [])
            header_str = ''
            for h in headers:
                header_str += f"-H '{h['key']}: {h['value']}' "
 
            body = req.get('body', {})
            data_str = ''
            if body and body.get('raw'):
                data_str = f"--data-raw '{body['raw']}' "
 
            curl = f"curl -X {method} '{raw_url}' {header_str}{data_str}".strip()
            curl_commands.append(curl)
        except (KeyError, TypeError) as e:
            logger.warning(f"Skipping invalid Postman item: {str(e)}")
            continue
    return curl_commands
 
def parse_curl_metadata(curl_command: str):
    try:
        curl_command = curl_command.replace("--location",'')
        curl_context = parse_context(curl_command)
    except Exception as e:
        logger.error(f"cURL parsing failed: {str(e)}")
        return None
 
    method = curl_context.method.upper() if curl_context.method else "GET"
    headers = dict(curl_context.headers) if curl_context.headers else {}
 
    # Case-insensitive token detection
    header_keys = [k.lower() for k in headers.keys()]
    has_access_token = "accesstoken" in header_keys or "authorization" in header_keys
    has_refresh_token = "refreshtoken" in header_keys
 
    # Enhanced JSON body detection
    has_json_body = False
    if curl_context.data:
        # Check if Content-Type is explicitly set to JSON
        content_type = headers.get("Content-Type", "").lower()
        if "application/json" in content_type:
            has_json_body = True
        else:
            # If no Content-Type, check if data looks like JSON
            data_str = str(curl_context.data).strip()
            if data_str.startswith('{') and data_str.endswith('}'):
                has_json_body = True
            elif data_str.startswith('[') and data_str.endswith(']'):
                has_json_body = True
 
    return {
        "method": method,
        "has_access_token": has_access_token,
        "has_refresh_token": has_refresh_token,
        "has_json_body": has_json_body,
    }
 
def _extract_choice_options(description: str):
    """Return a list of allowed options parsed from natural language, or [] if none."""
    if not description:
        return []
    s = description.strip().lower()
 
    # pattern 1: "either X or Y [only]"
    m = re.search(r'\beither\s+(.+?)\s+or\s+(.+?)(?:\s+only\b|[.,;]|$)', s)
    if m:
        opts = [m.group(1).strip(), m.group(2).strip()]
    else:
        opts = []
 
    # pattern 2: "one of A, B, C [or D]" (if not matched above)
    if not opts:
        m = re.search(r'\bone of\s+(.+?)(?:\s+only\b|[.;]|$)', s)
        if m:
            chunk = m.group(1)
            chunk = re.sub(r'\s+(?:or|and)\s+', ',', chunk)
            opts = [p.strip() for p in chunk.split(',') if p.strip()]
 
    # pattern 3: "allowed/valid values: A, B, C [or D]"
    if not opts:
        m = re.search(r'(?:allowed|valid)\s+values?(?:\s*(?:are|:))\s+(.+?)(?:\s+only\b|[.;]|$)', s)
        if m:
            chunk = m.group(1)
            chunk = re.sub(r'\s+(?:or|and)\s+', ',', chunk)
            opts = [p.strip() for p in chunk.split(',') if p.strip()]
 
    # pattern 4: "must be X or Y [only]"
    if not opts:
        m = re.search(r'\bmust be\s+(.+?)(?:\s+only\b|[.;]|$)', s)
        if m:
            chunk = m.group(1)
            chunk = re.sub(r'\s+(?:or|and)\s+', ',', chunk)
            opts = [p.strip() for p in chunk.split(',') if p.strip()]
 
    # normalize: drop quotes and duplicates, keep original casing unknown → stick to lower
    cleaned, seen = [], set()
    for o in opts:
        o = re.sub(r'^["\']|["\']$', '', o)
        if o and o not in seen:
            seen.add(o)
            cleaned.append(o)
    return cleaned
 
 
def _get_description_based_scenarios(addon_metadata):
    if not addon_metadata:
        return ""
 
    desc_scenarios = """
==========================
DESCRIPTION-BASED TEST SCENARIOS
==========================
 
You must generate additional test cases for fields that have descriptions.
These rules apply ONLY to fields with a description:
 
RULE 1 - Constraint/Validation Rules (NEGATIVE tests only):
- If the description implies numeric/type/format constraints (e.g., numeric/integer/decimal/digits-only).
- Generate ONLY negative tests (400) using clearly invalid values for that constraint.
 
RULE 2 - Choice/Options Rules (POSITIVE tests only):
- If the description enumerates a fixed set of allowed values (e.g., via "either", "one of", "allowed/valid values", "must be ... only").
- You MUST create one positive test (200/201) for EACH allowed option.
- Use the option values exactly as provided (no invention or normalization beyond casing in payload).
 
Detection Guidance:
- CHOICE rules mention a small, explicit set of allowed values.
- CONSTRAINT rules describe data type, length, range, pattern, or restrictions.
 
Below are independent field blocks. Treat each block as a separate unit of work.
"""
 
    i = 1
    for field, details in addon_metadata.items():
        description = details.get("description")
        if not description:
            continue
        value = details.get("value")
        required = details.get("required")
        options = _extract_choice_options(description)
 
        if options:
            opts_str = ", ".join(options)
            desc_scenarios += f"""
---
FIELD {i}
Name: {field}
Required: {required}
Rule Type: CHOICE
Description: "{description}"
Example Value: {value}
Detected Options: [{opts_str}]
Generation Requirements:
- For EACH value in Detected Options, generate exactly one positive test:
  - Name: test_200_valid_{field}_<option_value_as_slug>
  - Payload: set "{field}" to the exact option value; keep all other fields valid.
"""
        else:
            desc_scenarios += f"""
---
FIELD {i}
Name: {field}
Required: {required}
Rule Type: CONSTRAINT
Description: "{description}"
Example Value: {value}
Generation Requirements:
- Generate a negative test for the described constraint (e.g., non-numeric if numeric implied):
  - Name: test_400_invalid_{field}_<violation_type>
  - Payload: set "{field}" to a clearly invalid value for the constraint; keep all other fields valid.
"""
        i += 1
 
    desc_scenarios += """
MUST-DO CHECKLIST:
- Generate tests for EVERY field block above (do not stop after the first).
- For CHOICE rules, use ONLY the values listed in "Detected Options".
- For CONSTRAINT rules, generate ONLY negative tests.
- Use the specified pytest naming templates.
"""
    return desc_scenarios
 
 
 
def _get_post_put_patch_scenarios(has_access_token, has_refresh_token, has_json_body, addon_metadata):
    scenarios = """
    **Positive Test Case**
        - Send a valid request with all required fields, headers, and parameters
        - Assert that the HTTP status code is 200 or 201."""
   
    # Add token instructions if tokens are present
    if has_access_token or has_refresh_token:
        scenarios += """
        - IMPORTANT: If the cURL includes tokens, use environment variables:"""
        if has_access_token:
            scenarios += """
            - Replace AccessToken with: `os.environ.get("ACCESS_TOKEN")`"""
        if has_refresh_token:
            scenarios += """
            - Replace RefreshToken with: `os.environ.get("REFRESH_TOKEN")`"""
        scenarios += """
        - Do NOT include these tokens unless they appear in the original cURL
        - Do not hardcode or truncate these values anywhere in the code"""
   
    scenarios += """
 
    **Negative Test Cases**
        - **400 Bad Request**:"""
   
    # Add body-related scenarios only if JSON body is present
    if has_json_body:
        scenarios += """
            - Empty request body
            - Malformed JSON body (e.g., missing comma/semicolon or broken json format)
            - Required fields missing in body
            - Extra/unknown fields in request body
            - Unsafe characters in one or more fields (e.g., script tags)
            - Send invalid body format (e.g., XML instead of json)
            - **Note** use all these 400 Bad Request scenarios one scenario per function."""
       
        if addon_metadata:
            # Required field tests
            scenarios += """
                - **Additional 400 Bad Request cases for required fields**:
                    For each field marked as `"required": true` in the metadata,
                    create TWO **separate** negative test functions:
                        1. Field is completely omitted from the request body.
                        2. Field is present but has an empty string (`""`) or null value.
                    Each of these tests MUST:
                        - Send a request where ONLY that field is missing/empty (all others valid).
                        - Assert that the HTTP status code is exactly **400**.
                        - Use a unique test function name in the format:
                        `test_400_missing_<fieldname>` and `test_400_empty_<fieldname>`.
            """
            for field, details in addon_metadata.items():
                if details.get("required") in (True, "true", "True", 1):
                    scenarios += f"""
                    - Generate: `test_400_missing_{field}` → remove `{field}` from body.
                    - Generate: `test_400_empty_{field}` → set `{field}` to empty string or null."""
 
    else:
        scenarios += """
            - Invalid or unsafe query parameters (e.g., symbols like `%`, `<`, `>`, or script tags)
            - Missing required query parameters (only if suggested by the cURL or endpoint structure)"""
   
    # Add 401 scenarios only if tokens are present
    if has_access_token or has_refresh_token:
        scenarios += """
       
        - **401 Unauthorized**:
            - MANDATORY: Create these two separate test functions:
                - `test_401_unauthorized_no_token`: Delete tokens like RefreshToken or AccessToken from headers
                - `test_401_unauthorized_invalid_token`: Use fake token values like `"invalid-token"` and `"invalid-refresh-token"`
            - Use environment variables to represent valid tokens in positive tests:"""
        if has_access_token:
            scenarios += """
                `headers["AccessToken"] = os.environ.get("ACCESS_TOKEN")`"""
        if has_refresh_token:
            scenarios += """
                `headers["RefreshToken"] = os.environ.get("REFRESH_TOKEN")`"""
        scenarios += """
            - For invalid token test, use hardcoded fake values like:"""
        if has_access_token:
            scenarios += """
                `headers["AccessToken"] = "invalid-access-token"`"""
        if has_refresh_token:
            scenarios += """
                `headers["RefreshToken"] = "invalid-refresh-token"`"""
   
    scenarios += """
       
        - **405 Method Not Allowed**:
            - Use incorrect HTTP method (e.g., GET instead of POST)
       
        - **406 Not Acceptable**:
            - Set unsupported Accept header (e.g., `image/jpeg`)
            - Assert that the HTTP status code is 406 or 415.
            """
           
   
    if has_json_body:
        scenarios += """
       
        **Include all 400 Bad Request body-related test cases (like malformed JSON or missing fields) for this request.**"""
   
    return scenarios
 
def _get_get_delete_scenarios(has_access_token, has_refresh_token):
    scenarios = """
    **Positive Test Case**
        - Send a valid request with all required headers and parameters
        - Assert that the HTTP status code is 200 or 201."""
   
    # Add token instructions if tokens are present
    if has_access_token or has_refresh_token:
        scenarios += """
        - IMPORTANT: If the cURL includes tokens, use environment variables:"""
        if has_access_token:
            scenarios += """
            - Replace AccessToken with: `os.environ.get("ACCESS_TOKEN")`"""
        if has_refresh_token:
            scenarios += """
            - Replace RefreshToken with: `os.environ.get("REFRESH_TOKEN")`"""
        scenarios += """
        - Do NOT include these tokens unless they appear in the original cURL
        - Do not hardcode or truncate these values anywhere in the code"""
   
    scenarios += """
 
    **Negative Test Cases**
        - **400 Bad Request**:
            -  `test_400_unsafe_query_params`:Invalid or unsafe query parameters (e.g., symbols like `%`, `<`, `>`, or script tags)
            -  `test_400_missing_query_params`:Remove required query parameters (Remove query parameter without passing values to that)"""
   
    # Add 401 scenarios only if tokens are present
    if has_access_token or has_refresh_token:
        scenarios += """
       
        - **401 Unauthorized**:
            - MANDATORY: Create these two separate test functions:
                - `test_401_unauthorized_no_token`: Delete tokens like RefreshToken or AccessToken from headers
                - `test_401_unauthorized_invalid_token`: Use fake token values like `"invalid-token"` and `"invalid-refresh-token"`
            - Use environment variables to represent valid tokens in positive tests:"""
        if has_access_token:
            scenarios += """
                `headers["AccessToken"] = os.environ.get("ACCESS_TOKEN")`"""
        if has_refresh_token:
            scenarios += """
                `headers["RefreshToken"] = os.environ.get("REFRESH_TOKEN")`"""
        scenarios += """
            - For invalid token test, use hardcoded fake values like:"""
        if has_access_token:
            scenarios += """
                `headers["AccessToken"] = "invalid-access-token"`"""
        if has_refresh_token:
            scenarios += """
                `headers["RefreshToken"] = "invalid-refresh-token"`"""
   
    scenarios += """
       
        - **405 Method Not Allowed**:
            - Use incorrect HTTP method (Use POST or PUT instead of GET/DELETE)
       
        - **406 Not Acceptable**:
            - Set unsupported Accept header (e.g., `image/jpeg`)
            - Assert that the HTTP status code is 406 or 415.
 
       
        **Do not include body-related test cases (like malformed JSON or missing fields) for GET or DELETE requests.**"""
   
    return scenarios
 
def _get_common_requirements():
    return """
 
3A. Response Schema Validation:
   - In the positive test case (200/201), include schema validation directly within the same test function
   - Parse JSON using `response.json()`
   - Use `genson.SchemaBuilder()` to generate a JSON schema from the live response
   - Then use `jsonschema.validate(instance=response_json, schema=schema)` to validate the response
   - Do not create a separate schema test function
 
4. Code Structure & Quality:
   - Organize all test cases in a `TestAPI` class using `pytest` conventions
   - Each test must have a meaningful name like `test_400_missing_field` or `test_406_invalid_accept_header`
   - IMPORTANT: Each test scenario mentioned above must be implemented as a separate test function
   - Include reusable helpers:
      - `safe_json(response)` — safely parses JSON response
   - Use `assert` statements, no print or logging
   - All necessary imports must be included, including:
        - `import requests`
        - `import os`
        - `import json`
        - `from genson import SchemaBuilder`
        - `from jsonschema import validate`
        - `from dotenv import load_dotenv`
    - Call `load_dotenv()` immediately after imports so that environment variables are available
   - Code must be runnable directly via `pytest` with no external dependencies other than `requests`.
   - Do not include any markdown, explanations, comments outside the code — output raw Python code only
 
5. Final Output:
   - A complete Python file containing all code
   - Fully isolated and executable pytest test suite
   - No user explanation, just raw Python test code
   - ENSURE each mentioned test scenario is implemented as a separate test function
 
6. Requirements:
   - Include all imports
   - Use real requests, not mocks
   - Use only the headers, tokens, and parameters from the original cURL — do not invent or add new ones
   - For token-related tests, only include them if tokens are explicitly in the cURL
   - Do not create or test request bodies for GET or DELETE requests
   - Output only valid Python code (no markdown or comments outside code)
 
Your output should be a single Python file that is runnable via `pytest`.
**Note: Do not include any markdown, explanations, comments outside the code — output raw Python code only.**
"""
   
async def generate_test_scenarios_code(curl_command: str, session: aiohttp.ClientSession, addon_metadata: Optional[Dict[str, dict]] = None):
    """Generate test code with enhanced error handling and timeout"""
    try:
        metadata = parse_curl_metadata(curl_command=curl_command)
        if not metadata:
            logger.error("Skipping due to metadata extraction failure")
            return None
    except Exception as e:
        logger.error(f"Metadata extraction failed: {str(e)}")
        return None
 
    method = metadata["method"].upper()
    has_access_token = metadata["has_access_token"]
    has_refresh_token = metadata["has_refresh_token"]
    has_json_body = metadata["has_json_body"]
 
    redacted_curl = redact_sensitive_data(curl_command)
    logger.info(f"Processing cURL: {redacted_curl}")
 
    prompt = f"""
You are a senior QA Automation Engineer responsible for writing full functional automated API test suites.
Given the following raw cURL command:
  {curl_command}
 
Your responsibilities:
1. Parse and extract all components from the cURL.
2. Generate professional, production-ready Python test code using:
   - `requests` for HTTP calls
   - `pytest` for test structure
3. Implement test coverage for the following scenarios:
"""
 
    if method in ['POST', 'PUT', 'PATCH']:
        prompt += _get_post_put_patch_scenarios(has_access_token, has_refresh_token, has_json_body, addon_metadata)
        prompt += _get_common_requirements()
        prompt += _get_description_based_scenarios(addon_metadata)
    elif method in ['GET', 'DELETE']:
        prompt += _get_get_delete_scenarios(has_access_token, has_refresh_token)
        prompt += _get_common_requirements()
 
    try:
        response = await llm.ainvoke(prompt)
        code = response.content.strip()
 
        for prefix in ["```python", "```output", "```"]:
            if code.startswith(prefix):
                code = code[len(prefix):].strip()
            if code.endswith(prefix):
                code = code[:-len(prefix)].strip()
        return code
    except asyncio.TimeoutError:
        logger.error("LLM request timed out")
        return None
    except Exception as e:
        logger.error(f"LLM invocation failed: {str(e)}")
        return None
   
 
def save_code_to_file(code: str, filename: str):
    try:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w", encoding="utf-8") as f:
            f.write(code)
        logger.info(f"Saved test code to {filename}")
        return True
    except IOError as e:
        logger.error(f"File save failed: {str(e)}")
        return False
   
async def process_single_curl(curl_command: str, output_path: str, index: int = None, total: int = 1, addon_metadata:Optional[Dict[str, dict]] = None):
    """Process a single cURL command with memory monitoring"""
    start_time = time()
    async with aiohttp.ClientSession() as session:
        code = await generate_test_scenarios_code(curl_command, session, addon_metadata)
   
    if not code:
        logger.warning(f"No code generated for cURL command {index}")
        return False
 
    if total == 1:
        filename = os.path.join(output_path, "pytest_scenarios.py")
        short_name = "pytest_scenarios"
       
    else:
        filename = os.path.join(output_path, f"pytest_scenarios_{index + 1}.py")
        short_name = f"pytest_scenarios_{index + 1}"
 
    success = save_code_to_file(code, filename)
   
    if success:
        logger.info(f"Processed cURL {index if index is not None else ''} in {time() - start_time:.2f}s")
        try:
            curl_command = curl_command.replace("--location",'')
            curl_ctx = parse_context(curl_command)
            return short_name + ".py", {"url": curl_ctx.url}
        except Exception as e:
            logger.warning(f"Failed to parse URL from cURL: {e}")
            return short_name + ".py", {"url": None}
    return None
 
 
async def process_batch(curl_commands: list, output_path: str, addon_metadata:Optional[Dict[str, dict]] = None):
    """Process commands in batches with concurrency control"""
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    total = len(curl_commands)
 
    async def limited_task(cmd, idx):
        async with semaphore:
            return await process_single_curl(cmd, output_path, idx, total, addon_metadata=addon_metadata)
 
    tasks = [limited_task(cmd, i) for i, cmd in enumerate(curl_commands)]
    completed = await asyncio.gather(*tasks)
 
    # Filter out None and build metadata mapping
    filename_to_metadata = {filename: meta for result in completed if result for filename, meta in [result]}
    return filename_to_metadata
 
 
 
def get_gpu_memory_info():
    """Get detailed GPU memory usage information"""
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
       
    except pynvml.NVMLError as err:
        error_msg = f"NVML Error: {pynvml.nvmlErrorString(err)}"
        return {"error": error_msg}
    except Exception as e:
        return {"error": f"General error: {str(e)}"}
 
 
def log_gpu_status():
    """Log current GPU memory status and return safe concurrency"""
    try:
        gpu_info = get_gpu_memory_info()
       
        if "error" in gpu_info:
            logger.warning(f"GPU monitoring failed: {gpu_info['error']}")
            return MAX_CONCURRENT_REQUESTS  # Fallback to current
       
        for gpu in gpu_info:
            logger.info(
                f"GPU {gpu['device_id']} ({gpu['device_name']}): "
                f"{gpu['used_mb']:.1f}MB/{gpu['total_mb']:.1f}MB used "
                f"({gpu['utilization']:.1f}% utilization)"
            )
           
        if gpu_info:
            main_gpu = gpu_info[0]
            free_gb = main_gpu['free_mb'] / 1024
           
            # 7B quantized model needs ~4GB per instance
            safe_concurrent = max(1, int(free_gb // 4))
            logger.info(f"Safe concurrency: {safe_concurrent} requests")
            return safe_concurrent
           
    except Exception as e:
        logger.error(f"GPU status logging failed: {str(e)}")
   
    return MAX_CONCURRENT_REQUESTS  # Fallback to current value
 
async def analyze_generated_tests(directory="generated_tests"):
    report = {
        "summary": {
            "total_files": 0,
            "total_test_functions": 0
        },
        "files": []
    }
 
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(".py"):
                path = os.path.join(root, file)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        tree = ast.parse(f.read())
 
                    test_funcs = [
                        node.name for node in ast.walk(tree)
                        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
                    ]
 
                    report["files"].append({
                        "file_name": file,
                        "num_test_functions": len(test_funcs),
                        "test_function_names": test_funcs
                    })
 
                    report["summary"]["total_files"] += 1
                    report["summary"]["total_test_functions"] += len(test_funcs)
 
                except Exception as e:
                    report["files"].append({
                        "file_name": file,
                        "error": str(e)
                    })
 
    return report
 
def write_env_file(file_path, env_vars):
    """
    Writes environment variables to a .env file using basic file operations.
 
    Args:
        file_path (str): The path to the .env file.
        env_vars (dict): A dictionary of environment variable key-value pairs.
    """
    with open(file_path, 'w') as f:
        for key, value in env_vars.items():
            f.write(f"{key}={value}\n")
 
def generate_readme(readme):
  readme_content = "# API Test Automation\n\n"
  readme_content += "## Installation\n\n"
  readme_content += "```bash\n"
  readme_content += "pip install requests\n"
  readme_content += "pip install pytest\n"
  readme_content += "pip install python-dotenv\n"
  readme_content += "pip install genson\n"
  readme_content += "pip install jsonschema\n"
  readme_content += "```"
  with open(readme, 'w') as file:
    file.write(readme_content)
 
def generate_test_config(test_dir="generated_tests", config_file="test_config.json", filename_to_metadata=None):
    config = {}
 
    for filename in os.listdir(test_dir):
        if not filename.endswith(".py") or filename == "__init__.py":
            continue
 
        file_path = os.path.join(test_dir, filename)
        module_name = filename.replace(".py", "")
 
        # Get URL from metadata if available
        url = None
        if filename_to_metadata:
            url = filename_to_metadata.get(filename, {}).get("url")
 
        config[module_name] = {
            "url": url
        }
 
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                tree = ast.parse(f.read())
            except Exception as e:
                logger.warning(f"Skipping {filename} due to parse error: {e}")
                continue
 
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                    status_codes = []
 
                    for child in ast.walk(node):
                        if isinstance(child, ast.Assert):
                            try:
                                code_line = ast.unparse(child.test)
                                if "response.status_code" in code_line:
                                    # Handle equality check
                                    if "==" in code_line:
                                        value = eval(code_line.split("==")[-1].strip())
                                        if isinstance(value, int):
                                            status_codes.append(value)
                                        elif isinstance(value, (list, tuple, set)):
                                            status_codes.extend(value)
 
                                    # Handle membership check
                                    elif "in" in code_line:
                                        value = eval(code_line.split("in")[-1].strip())
                                        if isinstance(value, (list, tuple, set)):
                                            status_codes.extend(value)
 
                            except Exception as e:
                                logger.warning(f"Could not parse status code in {filename}::{node.name}: {e}")
 
                    config[module_name][node.name] = status_codes
 
    # Write the config file
    output_path = os.path.join(test_dir, config_file)
    with open(output_path, "w") as f:
        json.dump(config, f, indent=4)
 
    logger.info(f"Generated test config at: {output_path}")
 
 
async def main(input_content, output_dir="generated_tests", addon_metadata: Optional[Dict[str, dict]] = None):
    input_content_stripped = input_content.strip()
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)  # Clear existing directory if it exists
    os.makedirs(output_dir, exist_ok=True)
 
    env_data = {
    "ACCESS_TOKEN": "your_access_token",
    "REFRESH_TOKEN" : "your_refresh_token"
    }
    write_env_file(f"{output_dir}/.env", env_data)
    generate_readme(f"{output_dir}/README.md")
   
    # Log GPU status and adjust concurrency
    safe_concurrent = log_gpu_status()
    global MAX_CONCURRENT_REQUESTS
    if safe_concurrent != MAX_CONCURRENT_REQUESTS:
        logger.info(f"Adjusting concurrency from {MAX_CONCURRENT_REQUESTS} to {safe_concurrent}")
        MAX_CONCURRENT_REQUESTS = safe_concurrent
    results = []
    if input_content_stripped.startswith("curl "):
        result = await process_single_curl(input_content_stripped, output_dir, addon_metadata=addon_metadata)
        results.append(result)
       
    elif input_content.endswith(".json"):
        try:
            curl_commands = postman_to_curl(input_content)
            logger.info(f"Loaded {len(curl_commands)} commands from Postman collection")
        except Exception as e:
            logger.error(f"Postman processing failed: {str(e)}")
            return
           
        start_time = time()
        results = await process_batch(curl_commands, output_dir)
       
        success_count = sum(1 for r in results if r)
        logger.info(f"Processed {success_count}/{len(curl_commands)} commands successfully in {time() - start_time:.2f}s")
       
        # Log GPU status after processing to monitor memory usage
        log_gpu_status()
    filename_to_metadata = dict(results)
    generate_test_config(test_dir=output_dir, filename_to_metadata=filename_to_metadata)
 