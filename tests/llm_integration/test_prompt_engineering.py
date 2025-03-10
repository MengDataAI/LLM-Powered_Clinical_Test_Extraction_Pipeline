"""
Unit tests for the prompt_engineering module.

This module contains tests for the PromptEngineer class and its methods
for creating dynamic prompts for clinical data extraction.
"""

import pytest
from unittest.mock import patch

from src.llm_integration.prompt_engineering import PromptEngineer


class TestPromptEngineer:
    """Test cases for the PromptEngineer class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.prompt_engineer = PromptEngineer()
        
        # Sample clinical note
        self.sample_note = (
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
    
    def test_create_extraction_prompt(self):
        """Test creating a prompt for extracting specific fields."""
        # Define extraction fields
        extraction_fields = ["medications", "assessment"]
        
        # Create extraction prompt
        prompt = self.prompt_engineer.create_extraction_prompt(
            self.sample_note,
            extraction_fields
        )
        
        # Verify the prompt structure
        assert isinstance(prompt, str)
        assert "clinical note" in prompt.lower()
        assert "medications" in prompt.lower()
        assert "assessment" in prompt.lower()
        assert "JSON" in prompt
        assert self.sample_note in prompt
    
    def test_create_comprehensive_extraction_prompt(self):
        """Test creating a prompt for comprehensive extraction."""
        # Create comprehensive extraction prompt
        prompt = self.prompt_engineer.create_comprehensive_extraction_prompt(
            self.sample_note
        )
        
        # Verify the prompt structure
        assert isinstance(prompt, str)
        assert "comprehensive" in prompt.lower()
        assert "structured data" in prompt.lower()
        assert "JSON" in prompt
        assert "medications" in prompt.lower()
        assert "diagnoses" in prompt.lower()
        assert "vital signs" in prompt.lower()
        assert "assessment" in prompt.lower()
        assert "plan" in prompt.lower()
        assert self.sample_note in prompt
    
    def test_create_targeted_extraction_prompt(self):
        """Test creating a prompt for targeted extraction of a specific category."""
        # Create targeted extraction prompt for medications
        prompt = self.prompt_engineer.create_targeted_extraction_prompt(
            self.sample_note,
            "medications"
        )
        
        # Verify the prompt structure
        assert isinstance(prompt, str)
        assert "extract" in prompt.lower()
        assert "medications" in prompt.lower()
        assert "JSON" in prompt
        assert self.sample_note in prompt
        
        # Create targeted extraction prompt for diagnoses
        prompt = self.prompt_engineer.create_targeted_extraction_prompt(
            self.sample_note,
            "diagnoses"
        )
        
        # Verify the prompt structure
        assert "diagnoses" in prompt.lower()
    
    def test_create_comparison_prompt(self):
        """Test creating a prompt for comparing two clinical notes."""
        # Sample previous note
        previous_note = (
            "PATIENT ENCOUNTER NOTE\n"
            "Date: 2025-01-01\n"
            "Patient ID: PT12345 (De-identified)\n\n"
            "CHIEF COMPLAINT:\n"
            "Patient presents with cough and fever for 3 days.\n\n"
            "MEDICATIONS:\n"
            "1. Lisinopril 5mg daily for hypertension\n\n"
            "ASSESSMENT:\n"
            "1. Acute bronchitis\n"
            "2. Hypertension, controlled"
        )
        
        # Create comparison prompt
        prompt = self.prompt_engineer.create_comparison_prompt(
            self.sample_note,
            previous_note,
            ["medications", "assessment"]
        )
        
        # Verify the prompt structure
        assert isinstance(prompt, str)
        assert "compare" in prompt.lower()
        assert "current note" in prompt.lower()
        assert "previous note" in prompt.lower()
        assert "medications" in prompt.lower()
        assert "assessment" in prompt.lower()
        assert "JSON" in prompt
        assert "changes" in prompt.lower()
        assert self.sample_note in prompt
        assert previous_note in prompt
    
    def test_create_validation_prompt(self):
        """Test creating a prompt for validating extracted data."""
        # Sample extracted data
        extracted_data = {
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
        
        # Create validation prompt
        prompt = self.prompt_engineer.create_validation_prompt(
            self.sample_note,
            extracted_data
        )
        
        # Verify the prompt structure
        assert isinstance(prompt, str)
        assert "validate" in prompt.lower()
        assert "extracted data" in prompt.lower()
        assert "clinical note" in prompt.lower()
        assert "JSON" in prompt
        assert "accuracy" in prompt.lower()
        assert "completeness" in prompt.lower()
        assert self.sample_note in prompt
        assert "Lisinopril" in prompt
        assert "Community-acquired pneumonia" in prompt
    
    def test_create_schema_prompt(self):
        """Test creating a prompt with a specific schema."""
        # Define a schema
        schema = {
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
        }
        
        # Create schema prompt
        prompt = self.prompt_engineer.create_schema_prompt(
            self.sample_note,
            schema
        )
        
        # Verify the prompt structure
        assert isinstance(prompt, str)
        assert "extract" in prompt.lower()
        assert "following schema" in prompt.lower()
        assert "JSON" in prompt
        assert "medications" in prompt
        assert "name" in prompt
        assert "dosage" in prompt
        assert "frequency" in prompt
        assert "required" in prompt
        assert self.sample_note in prompt
    
    def test_get_extraction_template(self):
        """Test getting an extraction template for a specific category."""
        # Get template for medications
        template = self.prompt_engineer.get_extraction_template("medications")
        
        # Verify the template structure
        assert isinstance(template, dict)
        assert "name" in template
        assert "dosage" in template
        assert "frequency" in template
        assert "indication" in template
        
        # Get template for vital signs
        template = self.prompt_engineer.get_extraction_template("vital_signs")
        
        # Verify the template structure
        assert isinstance(template, dict)
        assert "blood_pressure" in template
        assert "heart_rate" in template
        assert "temperature" in template
        assert "respiratory_rate" in template
        assert "oxygen_saturation" in template
        
        # Get template for non-existent category
        with pytest.raises(ValueError):
            self.prompt_engineer.get_extraction_template("non_existent_category")
    
    def test_format_prompt_with_examples(self):
        """Test formatting a prompt with few-shot examples."""
        # Define a base prompt
        base_prompt = "Extract medications from the following clinical note:"
        
        # Define examples
        examples = [
            {
                "input": "Patient is taking Lisinopril 10mg daily.",
                "output": {"medications": [{"name": "Lisinopril", "dosage": "10mg", "frequency": "daily"}]}
            },
            {
                "input": "Prescribed Metformin 500mg BID for diabetes.",
                "output": {"medications": [{"name": "Metformin", "dosage": "500mg", "frequency": "twice daily", "indication": "diabetes"}]}
            }
        ]
        
        # Format prompt with examples
        prompt = self.prompt_engineer.format_prompt_with_examples(
            base_prompt,
            examples,
            self.sample_note
        )
        
        # Verify the prompt structure
        assert isinstance(prompt, str)
        assert base_prompt in prompt
        assert "Example 1" in prompt
        assert "Example 2" in prompt
        assert "Lisinopril" in prompt
        assert "Metformin" in prompt
        assert "Input" in prompt
        assert "Output" in prompt
        assert self.sample_note in prompt
