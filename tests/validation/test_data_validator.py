"""
Unit tests for the data_validator module.

This module contains tests for the DataValidator class and its methods
for validating extracted clinical data.
"""

import pytest
import json
from unittest.mock import patch, mock_open

from src.validation.data_validator import DataValidator


class TestDataValidator:
    """Test cases for the DataValidator class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.validator = DataValidator()
        
        # Sample extracted data
        self.sample_data = {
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
            "vital_signs": {
                "blood_pressure": "138/85 mmHg",
                "heart_rate": "88 bpm",
                "temperature": "100.2 F",
                "respiratory_rate": "18/min",
                "oxygen_saturation": "96% on room air"
            },
            "diagnoses": [
                {
                    "condition": "Community-acquired pneumonia",
                    "location": "right lower lobe",
                    "status": "active"
                },
                {
                    "condition": "Hypertension",
                    "status": "controlled"
                },
                {
                    "condition": "Type 2 diabetes mellitus",
                    "status": "controlled"
                }
            ],
            "assessment": [
                "Community-acquired pneumonia, right lower lobe",
                "Hypertension, controlled",
                "Type 2 diabetes mellitus, controlled"
            ],
            "plan": [
                "Start Azithromycin 500mg daily for 3 days",
                "Continue current medications",
                "Follow-up in 1 week"
            ]
        }
    
    def test_validate_schema_success(self):
        """Test successful schema validation."""
        # Mock the schema loading
        schema = {
            "type": "object",
            "properties": {
                "medications": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "dosage": {"type": "string"},
                            "frequency": {"type": "string"},
                            "indication": {"type": "string"}
                        },
                        "required": ["name", "dosage", "frequency"]
                    }
                }
            },
            "required": ["medications"]
        }
        
        # Mock the open function to return our test schema
        with patch("builtins.open", mock_open(read_data=json.dumps(schema))), \
             patch("json.load", return_value=schema):
            
            # Validate against the schema
            is_valid, errors = self.validator.validate_schema(
                self.sample_data,
                "medications"
            )
            
            # Verify the validation result
            assert is_valid
            assert len(errors) == 0
    
    def test_validate_schema_failure(self):
        """Test schema validation failure."""
        # Create invalid data (missing required field)
        invalid_data = {
            "medications": [
                {
                    "name": "Lisinopril",
                    # Missing dosage
                    "frequency": "daily"
                }
            ]
        }
        
        # Mock the schema loading
        schema = {
            "type": "object",
            "properties": {
                "medications": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "dosage": {"type": "string"},
                            "frequency": {"type": "string"}
                        },
                        "required": ["name", "dosage", "frequency"]
                    }
                }
            },
            "required": ["medications"]
        }
        
        # Mock the open function to return our test schema
        with patch("builtins.open", mock_open(read_data=json.dumps(schema))), \
             patch("json.load", return_value=schema):
            
            # Validate against the schema
            is_valid, errors = self.validator.validate_schema(
                invalid_data,
                "medications"
            )
            
            # Verify the validation result
            assert not is_valid
            assert len(errors) > 0
            assert "dosage" in str(errors[0])
    
    def test_validate_schema_missing_schema(self):
        """Test handling of missing schema."""
        # Mock the open function to raise FileNotFoundError
        with patch("builtins.open", side_effect=FileNotFoundError):
            # Validate against a non-existent schema
            with pytest.raises(FileNotFoundError):
                self.validator.validate_schema(
                    self.sample_data,
                    "non_existent_schema"
                )
    
    def test_validate_content_medications(self):
        """Test content validation for medications."""
        # Validate medications content
        is_valid, errors = self.validator.validate_medication_content(
            self.sample_data["medications"]
        )
        
        # Verify the validation result
        assert is_valid
        assert len(errors) == 0
        
        # Test with invalid medication data
        invalid_medications = [
            {
                "name": "",  # Empty name
                "dosage": "10mg",
                "frequency": "daily"
            },
            {
                "name": "Metformin",
                "dosage": "invalid dosage",  # Invalid dosage format
                "frequency": "twice daily"
            }
        ]
        
        # Validate invalid medications content
        is_valid, errors = self.validator.validate_medication_content(
            invalid_medications
        )
        
        # Verify the validation result
        assert not is_valid
        assert len(errors) == 2
        assert "name" in errors[0]
        assert "dosage" in errors[1]
    
    def test_validate_content_vital_signs(self):
        """Test content validation for vital signs."""
        # Validate vital signs content
        is_valid, errors = self.validator.validate_vital_signs_content(
            self.sample_data["vital_signs"]
        )
        
        # Verify the validation result
        assert is_valid
        assert len(errors) == 0
        
        # Test with invalid vital signs data
        invalid_vital_signs = {
            "blood_pressure": "invalid",  # Invalid blood pressure format
            "heart_rate": "88 bpm",
            "temperature": "invalid",  # Invalid temperature format
            "respiratory_rate": "18/min",
            "oxygen_saturation": "96% on room air"
        }
        
        # Validate invalid vital signs content
        is_valid, errors = self.validator.validate_vital_signs_content(
            invalid_vital_signs
        )
        
        # Verify the validation result
        assert not is_valid
        assert len(errors) == 2
        assert "blood_pressure" in str(errors)
        assert "temperature" in str(errors)
    
    def test_validate_content_diagnoses(self):
        """Test content validation for diagnoses."""
        # Validate diagnoses content
        is_valid, errors = self.validator.validate_diagnoses_content(
            self.sample_data["diagnoses"]
        )
        
        # Verify the validation result
        assert is_valid
        assert len(errors) == 0
        
        # Test with invalid diagnoses data
        invalid_diagnoses = [
            {
                "condition": "",  # Empty condition
                "status": "active"
            },
            {
                "condition": "Hypertension",
                "status": "invalid status"  # Invalid status
            }
        ]
        
        # Validate invalid diagnoses content
        is_valid, errors = self.validator.validate_diagnoses_content(
            invalid_diagnoses
        )
        
        # Verify the validation result
        assert not is_valid
        assert len(errors) == 2
        assert "condition" in errors[0]
        assert "status" in errors[1]
    
    def test_validate_content_comprehensive(self):
        """Test comprehensive content validation."""
        # Mock the individual validation methods
        with patch.object(self.validator, 'validate_medication_content', return_value=(True, [])), \
             patch.object(self.validator, 'validate_vital_signs_content', return_value=(True, [])), \
             patch.object(self.validator, 'validate_diagnoses_content', return_value=(True, [])), \
             patch.object(self.validator, 'validate_lab_results_content', return_value=(True, [])):
            
            # Validate comprehensive content
            is_valid, errors = self.validator.validate_content(
                self.sample_data
            )
            
            # Verify the validation result
            assert is_valid
            assert len(errors) == 0
            
            # Verify all validation methods were called
            self.validator.validate_medication_content.assert_called_once()
            self.validator.validate_vital_signs_content.assert_called_once()
            self.validator.validate_diagnoses_content.assert_called_once()
            self.validator.validate_lab_results_content.assert_called_once()
    
    def test_validate_content_targeted(self):
        """Test targeted content validation for specific fields."""
        # Mock the individual validation methods
        with patch.object(self.validator, 'validate_medication_content', return_value=(True, [])), \
             patch.object(self.validator, 'validate_vital_signs_content', return_value=(False, ["Invalid vital signs"])):
            
            # Validate only medications
            is_valid, errors = self.validator.validate_content(
                self.sample_data,
                ["medications"]
            )
            
            # Verify the validation result
            assert is_valid
            assert len(errors) == 0
            
            # Verify only the medications validation method was called
            self.validator.validate_medication_content.assert_called_once()
            self.validator.validate_vital_signs_content.assert_not_called()
            
            # Reset mocks
            self.validator.validate_medication_content.reset_mock()
            self.validator.validate_vital_signs_content.reset_mock()
            
            # Validate vital signs (which will fail)
            is_valid, errors = self.validator.validate_content(
                self.sample_data,
                ["vital_signs"]
            )
            
            # Verify the validation result
            assert not is_valid
            assert len(errors) == 1
            assert "Invalid vital signs" in errors
            
            # Verify only the vital signs validation method was called
            self.validator.validate_medication_content.assert_not_called()
            self.validator.validate_vital_signs_content.assert_called_once()
    
    def test_validate_extraction(self):
        """Test the validate_extraction method."""
        # Mock the validate_schema and validate_content methods
        with patch.object(self.validator, 'validate_schema', return_value=(True, [])), \
             patch.object(self.validator, 'validate_content', return_value=(True, [])):
            
            # Validate extraction
            is_valid, results = self.validator.validate_extraction(
                self.sample_data
            )
            
            # Verify the validation result
            assert is_valid
            assert results["schema_valid"]
            assert results["content_valid"]
            assert len(results["schema_errors"]) == 0
            assert len(results["content_errors"]) == 0
            
            # Verify both validation methods were called
            self.validator.validate_schema.assert_called_once()
            self.validator.validate_content.assert_called_once()
            
            # Reset mocks
            self.validator.validate_schema.reset_mock()
            self.validator.validate_content.reset_mock()
            
            # Configure mocks to return validation errors
            self.validator.validate_schema.return_value = (False, ["Schema error"])
            self.validator.validate_content.return_value = (False, ["Content error"])
            
            # Validate extraction with errors
            is_valid, results = self.validator.validate_extraction(
                self.sample_data
            )
            
            # Verify the validation result
            assert not is_valid
            assert not results["schema_valid"]
            assert not results["content_valid"]
            assert "Schema error" in results["schema_errors"]
            assert "Content error" in results["content_errors"]
