"""
Test script using the mock LLM client.

This script demonstrates how to use the mock LLM client for testing
the clinical text extraction pipeline without making actual API calls.

Author: Nicole LeGuern (@CodeQueenie)
"""

import json
import os
import sys
import logging
from unittest.mock import patch

from src.llm_integration.mock_llm_client import MockLLMClient
from src.llm_integration.clinical_extractor import ClinicalDataExtractor
from src.data_ingestion.preprocessor import ClinicalNotePreprocessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def test_extraction(json_file_path):
    """
    Test extraction using the mock LLM client.
    
    Args:
        json_file_path: Path to the JSON file containing the request data.
    """
    # Load the request data
    with open(json_file_path, 'r') as f:
        request_data = json.load(f)
    
    # Create a mock client
    mock_client = MockLLMClient(provider="mock")
    
    # Patch the get_llm_client function to return our mock client
    with patch('src.llm_integration.llm_client.get_llm_client', return_value=mock_client):
        # Initialize components
        extractor = ClinicalDataExtractor(
            llm_provider="mock",
            api_key="mock_key",
            temperature=0.0
        )
        preprocessor = ClinicalNotePreprocessor()
        
        # Preprocess the note
        preprocessed_note = preprocessor.preprocess(request_data["note_text"])
        
        # Extract data based on extraction type
        if request_data["extraction_type"] == "comprehensive":
            extracted_data = extractor.extract_comprehensive(preprocessed_note)
        elif request_data["extraction_type"] == "targeted":
            if not request_data["target_category"]:
                print("target_category is required for targeted extraction")
                return None
            extracted_data = extractor.extract_category(
                preprocessed_note, request_data["target_category"]
            )
        elif request_data["extraction_type"] == "fields":
            if not request_data["fields"]:
                print("fields is required for fields extraction")
                return None
            extracted_data = extractor.extract_fields(
                preprocessed_note, request_data["fields"]
            )
        else:
            print(f"Unsupported extraction_type: {request_data['extraction_type']}")
            return None
        
        return extracted_data

def test_comparison(json_file_path):
    """
    Test comparison using the mock LLM client.
    
    Args:
        json_file_path: Path to the JSON file containing the request data.
    """
    # Load the request data
    with open(json_file_path, 'r') as f:
        request_data = json.load(f)
    
    # Create a mock client
    mock_client = MockLLMClient(provider="mock")
    
    # Patch the get_llm_client function to return our mock client
    with patch('src.llm_integration.llm_client.get_llm_client', return_value=mock_client):
        # Initialize components
        extractor = ClinicalDataExtractor(
            llm_provider="mock",
            api_key="mock_key",
            temperature=0.0
        )
        
        # Compare the notes
        comparison_results = extractor.compare_notes(
            request_data["note1"],
            request_data["note2"],
            request_data["comparison_categories"]
        )
        
        return comparison_results

def print_usage():
    """Print usage instructions."""
    print("Usage: python test_with_mock.py <command> <json_file>")
    print("Commands:")
    print("  extract   - Test extraction with mock client")
    print("  compare   - Test comparison with mock client")
    print("\nExample:")
    print("  python test_with_mock.py extract data/sample/api_examples/comprehensive_extraction.json")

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
        result = test_extraction(json_file)
    elif command == "compare":
        result = test_comparison(json_file)
    else:
        print(f"Unknown command: {command}")
        print_usage()
        sys.exit(1)
    
    if result:
        # Pretty print the result
        print(json.dumps(result, indent=2))
        
        # Optionally save the result to a file
        output_file = f"mock_{command}_result.json"
        with open(output_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Result saved to {output_file}")
