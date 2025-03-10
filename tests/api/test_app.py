"""
Unit tests for the FastAPI application.

This module contains tests for the FastAPI application endpoints
for clinical data extraction.
"""

import pytest
import json
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from src.api.app import app, get_llm_extractor
from src.api.models import (
    ClinicalNoteRequest, ValidationRequest, ComparisonRequest,
    ExtractionResponse, ValidationResponse, ComparisonResponse
)


@pytest.fixture
def client():
    """Create a test client for the FastAPI application."""
    return TestClient(app)


@pytest.fixture
def sample_note():
    """Provide a sample clinical note for testing."""
    return (
        "PATIENT ENCOUNTER NOTE\n"
        "Date: 2025-01-15\n"
        "Patient ID: PT12345 (De-identified)\n\n"
        "CHIEF COMPLAINT:\n"
        "Patient presents with persistent cough for 2 weeks, fatigue, and mild fever.\n\n"
        "MEDICATIONS:\n"
        "1. Lisinopril 10mg daily for hypertension\n"
        "2. Metformin 500mg twice daily for diabetes\n\n"
        "ASSESSMENT:\n"
        "1. Community-acquired pneumonia, right lower lobe\n"
        "2. Hypertension, controlled\n"
        "3. Type 2 diabetes mellitus, controlled"
    )


@pytest.fixture
def sample_extracted_data():
    """Provide sample extracted clinical data for testing."""
    return {
        "medications": [
            {
                "name": "Lisinopril",
                "dosage": "10mg",
                "frequency": "daily",
                "indication": "hypertension"
            },
            {
                "name": "Metformin",
                "dosage": "500mg",
                "frequency": "twice daily",
                "indication": "diabetes"
            }
        ],
        "assessment": [
            "Community-acquired pneumonia, right lower lobe",
            "Hypertension, controlled",
            "Type 2 diabetes mellitus, controlled"
        ]
    }


class TestHealthEndpoint:
    """Test cases for the health check endpoint."""
    
    def test_root_endpoint(self, client):
        """Test the root endpoint for API health check."""
        response = client.get("/")
        assert response.status_code == 200
        assert response.json() == {"message": "Clinical Data Extraction API is running"}


class TestExtractionEndpoint:
    """Test cases for the extraction endpoint."""
    
    @patch("src.api.app.get_llm_extractor")
    @patch("src.api.app.preprocessor")
    @patch("src.api.app.data_validator")
    @patch("src.api.app.consistency_checker")
    def test_extract_comprehensive(self, mock_consistency_checker, mock_validator, mock_preprocessor, mock_get_extractor, client, sample_note, sample_extracted_data):
        """Test comprehensive extraction endpoint."""
        # Mock the extractor
        mock_extractor = MagicMock()
        mock_extractor.extract_comprehensive.return_value = sample_extracted_data
        mock_get_extractor.return_value = mock_extractor
        
        # Mock the preprocessor
        mock_preprocessor.preprocess.return_value = sample_note
        
        # Mock the validator
        mock_validator.validate_extraction.return_value = (True, {
            "is_valid": True,
            "schema_valid": True,
            "content_valid": True,
            "schema_errors": [],
            "content_errors": []
        })
        
        # Mock the consistency checker
        mock_consistency_checker.check_consistency.return_value = (True, {})
        
        # Create the request
        request_data = {
            "note_text": sample_note,
            "extraction_type": "comprehensive"
        }
        
        # Send the request
        response = client.post("/extract", json=request_data)
        
        # Verify the response
        assert response.status_code == 200
        response_data = response.json()
        assert "extracted_data" in response_data
        assert "medications" in response_data["extracted_data"]
        assert "assessment" in response_data["extracted_data"]
        assert response_data["extraction_type"] == "comprehensive"
        assert response_data["validation_results"]["is_valid"]
        
        # Verify the mocks were called correctly
        mock_preprocessor.preprocess.assert_called_once_with(sample_note)
        mock_extractor.extract_comprehensive.assert_called_once_with(sample_note)
        mock_validator.validate_extraction.assert_called_once()
        mock_consistency_checker.check_consistency.assert_called_once_with(sample_extracted_data)
    
    @patch("src.api.app.get_llm_extractor")
    @patch("src.api.app.preprocessor")
    @patch("src.api.app.data_validator")
    def test_extract_targeted(self, mock_validator, mock_preprocessor, mock_get_extractor, client, sample_note, sample_extracted_data):
        """Test targeted extraction endpoint."""
        # Mock the extractor
        mock_extractor = MagicMock()
        mock_extractor.extract_category.return_value = {"medications": sample_extracted_data["medications"]}
        mock_get_extractor.return_value = mock_extractor
        
        # Mock the preprocessor
        mock_preprocessor.preprocess.return_value = sample_note
        
        # Mock the validator
        mock_validator.validate_extraction.return_value = (True, {
            "is_valid": True,
            "schema_valid": True,
            "content_valid": True,
            "schema_errors": [],
            "content_errors": []
        })
        
        # Create the request
        request_data = {
            "note_text": sample_note,
            "extraction_type": "targeted",
            "target_category": "medications"
        }
        
        # Send the request
        response = client.post("/extract", json=request_data)
        
        # Verify the response
        assert response.status_code == 200
        response_data = response.json()
        assert "extracted_data" in response_data
        assert "medications" in response_data["extracted_data"]
        assert response_data["extraction_type"] == "targeted"
        
        # Verify the mocks were called correctly
        mock_preprocessor.preprocess.assert_called_once_with(sample_note)
        mock_extractor.extract_category.assert_called_once_with(sample_note, "medications")
        mock_validator.validate_extraction.assert_called_once()
    
    @patch("src.api.app.get_llm_extractor")
    @patch("src.api.app.preprocessor")
    @patch("src.api.app.data_validator")
    def test_extract_fields(self, mock_validator, mock_preprocessor, mock_get_extractor, client, sample_note, sample_extracted_data):
        """Test fields extraction endpoint."""
        # Mock the extractor
        mock_extractor = MagicMock()
        mock_extractor.extract_fields.return_value = {
            "medications": sample_extracted_data["medications"]
        }
        mock_get_extractor.return_value = mock_extractor
        
        # Mock the preprocessor
        mock_preprocessor.preprocess.return_value = sample_note
        
        # Mock the validator
        mock_validator.validate_extraction.return_value = (True, {
            "is_valid": True,
            "schema_valid": True,
            "content_valid": True,
            "schema_errors": [],
            "content_errors": []
        })
        
        # Create the request
        request_data = {
            "note_text": sample_note,
            "extraction_type": "fields",
            "fields": ["medications"]
        }
        
        # Send the request
        response = client.post("/extract", json=request_data)
        
        # Verify the response
        assert response.status_code == 200
        response_data = response.json()
        assert "extracted_data" in response_data
        assert "medications" in response_data["extracted_data"]
        assert response_data["extraction_type"] == "fields"
        
        # Verify the mocks were called correctly
        mock_preprocessor.preprocess.assert_called_once_with(sample_note)
        mock_extractor.extract_fields.assert_called_once_with(sample_note, ["medications"])
        mock_validator.validate_extraction.assert_called_once_with(
            {"medications": sample_extracted_data["medications"]},
            ["medications"]
        )
    
    def test_extract_invalid_type(self, client, sample_note):
        """Test extraction with invalid extraction type."""
        # Create the request with invalid extraction type
        request_data = {
            "note_text": sample_note,
            "extraction_type": "invalid_type"
        }
        
        # Send the request
        response = client.post("/extract", json=request_data)
        
        # Verify the response
        assert response.status_code == 400
        response_data = response.json()
        assert "error" in response_data
        assert "Unsupported extraction_type" in response_data["error"]
    
    def test_extract_missing_fields(self, client, sample_note):
        """Test extraction with missing required fields."""
        # Create the request with missing fields
        request_data = {
            "note_text": sample_note,
            "extraction_type": "fields"
            # Missing 'fields' parameter
        }
        
        # Send the request
        response = client.post("/extract", json=request_data)
        
        # Verify the response
        assert response.status_code == 400
        response_data = response.json()
        assert "error" in response_data
        assert "fields is required" in response_data["error"]


class TestComparisonEndpoint:
    """Test cases for the comparison endpoint."""
    
    @patch("src.api.app.get_llm_extractor")
    @patch("src.api.app.preprocessor")
    def test_compare_clinical_notes(self, mock_preprocessor, mock_get_extractor, client, sample_note):
        """Test comparison of clinical notes."""
        # Create a previous note
        previous_note = (
            "PATIENT ENCOUNTER NOTE\n"
            "Date: 2025-01-01\n"
            "Patient ID: PT12345 (De-identified)\n\n"
            "CHIEF COMPLAINT:\n"
            "Patient presents with cough for 3 days.\n\n"
            "MEDICATIONS:\n"
            "1. Lisinopril 5mg daily for hypertension\n\n"
            "ASSESSMENT:\n"
            "1. Acute bronchitis\n"
            "2. Hypertension, controlled"
        )
        
        # Mock comparison results
        comparison_results = {
            "medications": {
                "changes": [
                    {
                        "medication": "Lisinopril",
                        "previous": "5mg daily",
                        "current": "10mg daily",
                        "change_type": "dosage_increase"
                    },
                    {
                        "medication": "Metformin",
                        "previous": None,
                        "current": "500mg twice daily",
                        "change_type": "new_medication"
                    }
                ]
            },
            "assessment": {
                "changes": [
                    {
                        "previous": "Acute bronchitis",
                        "current": "Community-acquired pneumonia, right lower lobe",
                        "change_type": "diagnosis_change"
                    },
                    {
                        "previous": None,
                        "current": "Type 2 diabetes mellitus, controlled",
                        "change_type": "new_diagnosis"
                    }
                ]
            }
        }
        
        # Mock the extractor
        mock_extractor = MagicMock()
        mock_extractor.compare_notes.return_value = comparison_results
        mock_get_extractor.return_value = mock_extractor
        
        # Mock the preprocessor
        mock_preprocessor.preprocess.side_effect = lambda note: note
        
        # Create the request
        request_data = {
            "current_note": sample_note,
            "previous_note": previous_note,
            "focus_areas": ["medications", "assessment"]
        }
        
        # Send the request
        response = client.post("/compare", json=request_data)
        
        # Verify the response
        assert response.status_code == 200
        response_data = response.json()
        assert "comparison_results" in response_data
        assert "medications" in response_data["comparison_results"]
        assert "assessment" in response_data["comparison_results"]
        assert "focus_areas" in response_data
        assert response_data["focus_areas"] == ["medications", "assessment"]
        
        # Verify the mocks were called correctly
        assert mock_preprocessor.preprocess.call_count == 2
        mock_extractor.compare_notes.assert_called_once_with(
            sample_note,
            previous_note,
            ["medications", "assessment"]
        )


class TestValidationEndpoint:
    """Test cases for the validation endpoint."""
    
    @patch("src.api.app.data_validator")
    @patch("src.api.app.consistency_checker")
    def test_validate_comprehensive(self, mock_consistency_checker, mock_validator, client, sample_extracted_data):
        """Test comprehensive validation endpoint."""
        # Mock the validator
        mock_validator.validate_schema.return_value = (True, [])
        mock_validator.validate_content.return_value = (True, [])
        
        # Mock the consistency checker
        mock_consistency_checker.check_consistency.return_value = (True, {})
        
        # Create the request
        request_data = {
            "extracted_data": sample_extracted_data,
            "validation_type": "comprehensive"
        }
        
        # Send the request
        response = client.post("/validate", json=request_data)
        
        # Verify the response
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["is_valid"]
        assert response_data["validation_type"] == "comprehensive"
        assert "issues" in response_data
        assert len(response_data["issues"]) == 0
        
        # Verify the mocks were called correctly
        mock_validator.validate_schema.assert_called_once_with(
            sample_extracted_data,
            "comprehensive"
        )
        mock_validator.validate_content.assert_called_once_with(
            sample_extracted_data
        )
        mock_consistency_checker.check_consistency.assert_called_once_with(
            sample_extracted_data
        )
    
    @patch("src.api.app.data_validator")
    def test_validate_schema(self, mock_validator, client, sample_extracted_data):
        """Test schema validation endpoint."""
        # Mock the validator
        mock_validator.validate_schema.return_value = (True, [])
        
        # Create the request
        request_data = {
            "extracted_data": sample_extracted_data,
            "validation_type": "schema",
            "schema_name": "medications"
        }
        
        # Send the request
        response = client.post("/validate", json=request_data)
        
        # Verify the response
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["is_valid"]
        assert response_data["validation_type"] == "schema"
        assert "issues" in response_data
        assert len(response_data["issues"]) == 0
        
        # Verify the mocks were called correctly
        mock_validator.validate_schema.assert_called_once_with(
            sample_extracted_data,
            "medications"
        )
    
    @patch("src.api.app.data_validator")
    def test_validate_content(self, mock_validator, client, sample_extracted_data):
        """Test content validation endpoint."""
        # Mock the validator
        mock_validator.validate_content.return_value = (True, [])
        
        # Create the request
        request_data = {
            "extracted_data": sample_extracted_data,
            "validation_type": "content",
            "validation_fields": ["medications"]
        }
        
        # Send the request
        response = client.post("/validate", json=request_data)
        
        # Verify the response
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["is_valid"]
        assert response_data["validation_type"] == "content"
        assert "issues" in response_data
        assert len(response_data["issues"]) == 0
        
        # Verify the mocks were called correctly
        mock_validator.validate_content.assert_called_once_with(
            sample_extracted_data,
            ["medications"]
        )
    
    def test_validate_invalid_type(self, client, sample_extracted_data):
        """Test validation with invalid validation type."""
        # Create the request with invalid validation type
        request_data = {
            "extracted_data": sample_extracted_data,
            "validation_type": "invalid_type"
        }
        
        # Send the request
        response = client.post("/validate", json=request_data)
        
        # Verify the response
        assert response.status_code == 400
        response_data = response.json()
        assert "error" in response_data
        assert "Unsupported validation_type" in response_data["error"]
    
    def test_validate_missing_schema_name(self, client, sample_extracted_data):
        """Test schema validation with missing schema name."""
        # Create the request with missing schema name
        request_data = {
            "extracted_data": sample_extracted_data,
            "validation_type": "schema"
            # Missing 'schema_name' parameter
        }
        
        # Send the request
        response = client.post("/validate", json=request_data)
        
        # Verify the response
        assert response.status_code == 400
        response_data = response.json()
        assert "error" in response_data
        assert "schema_name is required" in response_data["error"]
