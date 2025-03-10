"""
Example API client for the Clinical Text Extraction Pipeline.
This script demonstrates how to call the API endpoints programmatically.
"""

import requests
import json
import os
import sys

# API endpoint
API_URL = "http://127.0.0.1:8000"

def extract_clinical_data(json_file_path):
    """
    Extract clinical data by sending a request to the API
    using a JSON file as input
    """
    with open(json_file_path, 'r') as f:
        request_data = json.load(f)
    
    response = requests.post(f"{API_URL}/extract", json=request_data)
    
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
        return None

def compare_clinical_notes(json_file_path):
    """
    Compare two clinical notes by sending a request to the API
    using a JSON file as input
    """
    with open(json_file_path, 'r') as f:
        request_data = json.load(f)
    
    response = requests.post(f"{API_URL}/compare", json=request_data)
    
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
        return None

def validate_extraction(json_file_path):
    """
    Validate extracted clinical data by sending a request to the API
    using a JSON file as input
    """
    with open(json_file_path, 'r') as f:
        request_data = json.load(f)
    
    response = requests.post(f"{API_URL}/validate", json=request_data)
    
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
        return None

def print_usage():
    """Print usage instructions"""
    print("Usage: python example_api_client.py <command> <json_file>")
    print("Commands:")
    print("  extract   - Extract clinical data from a note")
    print("  compare   - Compare two clinical notes")
    print("  validate  - Validate extracted clinical data")
    print("\nExample:")
    print("  python example_api_client.py extract data/sample/api_examples/comprehensive_extraction.json")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print_usage()
        sys.exit(1)
    
    command = sys.argv[1]
    json_file = sys.argv[2]
    
    if not os.path.exists(json_file):
        print(f"Error: File {json_file} does not exist")
        sys.exit(1)
    
    result = None
    
    if command == "extract":
        result = extract_clinical_data(json_file)
    elif command == "compare":
        result = compare_clinical_notes(json_file)
    elif command == "validate":
        result = validate_extraction(json_file)
    else:
        print(f"Unknown command: {command}")
        print_usage()
        sys.exit(1)
    
    if result:
        # Pretty print the result
        print(json.dumps(result, indent=2))
        
        # Optionally save the result to a file
        output_file = f"{command}_result.json"
        with open(output_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Result saved to {output_file}")
        