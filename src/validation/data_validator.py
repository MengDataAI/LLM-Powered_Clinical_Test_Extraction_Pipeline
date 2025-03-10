"""
Module for validating extracted clinical data.

This module provides functionality to validate the structure and content
of extracted clinical data against expected formats and rules.
"""

import re
import json
import logging
import jsonschema
from typing import Dict, List, Any, Optional, Union, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class DataValidator:
    """
    Class for validating extracted clinical data.
    
    This class provides methods to validate the structure and content
    of extracted clinical data against expected formats and rules.
    """
    
    def __init__(self):
        """Initialize the DataValidator."""
        # Load validation schemas
        self.schemas = self._load_validation_schemas()
        
        # Define common validation rules
        self.validation_rules = {
            "medications": self._validate_medications,
            "diagnoses": self._validate_diagnoses,
            "vital_signs": self._validate_vital_signs,
            "lab_results": self._validate_lab_results
        }
    
    def validate_schema(self, data: Dict[str, Any], schema_name: str) -> Tuple[bool, List[str]]:
        """
        Validate data against a JSON schema.
        
        Args:
            data (Dict[str, Any]): The data to validate.
            schema_name (str): Name of the schema to validate against.
            
        Returns:
            Tuple[bool, List[str]]: (is_valid, list of error messages)
            
        Raises:
            ValueError: If the schema name is not found.
        """
        try:
            if schema_name not in self.schemas:
                raise ValueError(f"Schema '{schema_name}' not found")
            
            schema = self.schemas[schema_name]
            errors = []
            
            try:
                jsonschema.validate(instance=data, schema=schema)
                return True, []
            except jsonschema.exceptions.ValidationError as e:
                logger.warning(f"Schema validation failed: {str(e)}")
                errors.append(f"Schema validation error: {e.message}")
                return False, errors
        except Exception as e:
            logger.error(f"Error during schema validation: {str(e)}")
            raise
    
    def validate_content(self, data: Dict[str, Any], 
                       validation_types: List[str] = None) -> Tuple[bool, Dict[str, List[str]]]:
        """
        Validate the content of extracted data using rule-based checks.
        
        Args:
            data (Dict[str, Any]): The data to validate.
            validation_types (List[str], optional): Types of validation to perform.
                If None, all available validations will be performed. Defaults to None.
            
        Returns:
            Tuple[bool, Dict[str, List[str]]]: (is_valid, dictionary of error messages by type)
        """
        try:
            if validation_types is None:
                validation_types = list(self.validation_rules.keys())
            
            all_valid = True
            all_errors = {}
            
            for validation_type in validation_types:
                if validation_type in self.validation_rules and validation_type in data:
                    is_valid, errors = self.validation_rules[validation_type](data[validation_type])
                    if not is_valid:
                        all_valid = False
                        all_errors[validation_type] = errors
            
            return all_valid, all_errors
        except Exception as e:
            logger.error(f"Error during content validation: {str(e)}")
            raise
    
    def validate_extraction(self, data: Dict[str, Any], 
                          expected_fields: List[str] = None) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate the completeness of extracted data.
        
        Args:
            data (Dict[str, Any]): The data to validate.
            expected_fields (List[str], optional): Fields expected to be present.
                Defaults to None.
            
        Returns:
            Tuple[bool, Dict[str, Any]]: (is_valid, validation results)
        """
        try:
            validation_results = {
                "is_valid": True,
                "missing_fields": [],
                "empty_fields": [],
                "content_errors": {}
            }
            
            # Check for expected fields
            if expected_fields:
                for field in expected_fields:
                    if field not in data:
                        validation_results["missing_fields"].append(field)
                        validation_results["is_valid"] = False
                    elif data[field] is None or (isinstance(data[field], (list, dict)) and not data[field]):
                        validation_results["empty_fields"].append(field)
            
            # Validate content for available fields
            validation_types = [field for field in self.validation_rules.keys() if field in data]
            if validation_types:
                content_valid, content_errors = self.validate_content(data, validation_types)
                if not content_valid:
                    validation_results["is_valid"] = False
                    validation_results["content_errors"] = content_errors
            
            return validation_results["is_valid"], validation_results
        except Exception as e:
            logger.error(f"Error during extraction validation: {str(e)}")
            raise
    
    def _load_validation_schemas(self) -> Dict[str, Dict[str, Any]]:
        """
        Load JSON schemas for validation.
        
        Returns:
            Dict[str, Dict[str, Any]]: Dictionary of validation schemas.
        """
        # Comprehensive extraction schema
        comprehensive_schema = {
            "type": "object",
            "properties": {
                "patient_demographics": {
                    "type": "object",
                    "properties": {
                        "age": {"type": ["string", "integer", "null"]},
                        "gender": {"type": ["string", "null"]}
                    }
                },
                "chief_complaint": {"type": ["string", "null"]},
                "history_of_present_illness": {"type": ["string", "null"]},
                "past_medical_history": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "condition": {"type": "string"},
                            "diagnosis_date": {"type": ["string", "null"]}
                        },
                        "required": ["condition"]
                    }
                },
                "medications": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "dosage": {"type": ["string", "null"]},
                            "frequency": {"type": ["string", "null"]},
                            "route": {"type": ["string", "null"]}
                        },
                        "required": ["name"]
                    }
                },
                "allergies": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "allergen": {"type": "string"},
                            "reaction": {"type": ["string", "null"]}
                        },
                        "required": ["allergen"]
                    }
                },
                "vital_signs": {
                    "type": "object",
                    "properties": {
                        "temperature": {"type": ["string", "null"]},
                        "blood_pressure": {"type": ["string", "null"]},
                        "heart_rate": {"type": ["string", "null"]},
                        "respiratory_rate": {"type": ["string", "null"]},
                        "oxygen_saturation": {"type": ["string", "null"]}
                    }
                },
                "physical_examination": {"type": ["object", "null"]},
                "laboratory_results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "test_name": {"type": "string"},
                            "result": {"type": ["string", "null"]},
                            "reference_range": {"type": ["string", "null"]}
                        },
                        "required": ["test_name"]
                    }
                },
                "imaging_results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "study_type": {"type": "string"},
                            "findings": {"type": ["string", "null"]}
                        },
                        "required": ["study_type"]
                    }
                },
                "assessment": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "plan": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "follow_up": {"type": ["string", "null"]}
            }
        }
        
        # Medications schema
        medications_schema = {
            "type": "object",
            "properties": {
                "medications": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "dosage": {"type": ["string", "null"]},
                            "frequency": {"type": ["string", "null"]},
                            "route": {"type": ["string", "null"]},
                            "indication": {"type": ["string", "null"]},
                            "status": {"type": ["string", "null"]}
                        },
                        "required": ["name"]
                    }
                }
            },
            "required": ["medications"]
        }
        
        # Diagnoses schema
        diagnoses_schema = {
            "type": "object",
            "properties": {
                "diagnoses": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "condition": {"type": "string"},
                            "status": {"type": ["string", "null"]},
                            "severity": {"type": ["string", "null"]},
                            "onset": {"type": ["string", "null"]},
                            "treatment_response": {"type": ["string", "null"]}
                        },
                        "required": ["condition"]
                    }
                }
            },
            "required": ["diagnoses"]
        }
        
        # Lab results schema
        lab_results_schema = {
            "type": "object",
            "properties": {
                "lab_results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "test_name": {"type": "string"},
                            "result": {"type": ["string", "null"]},
                            "units": {"type": ["string", "null"]},
                            "reference_range": {"type": ["string", "null"]},
                            "interpretation": {"type": ["string", "null"]},
                            "collection_date": {"type": ["string", "null"]}
                        },
                        "required": ["test_name"]
                    }
                }
            },
            "required": ["lab_results"]
        }
        
        return {
            "comprehensive": comprehensive_schema,
            "medications": medications_schema,
            "diagnoses": diagnoses_schema,
            "lab_results": lab_results_schema
        }
    
    def _validate_medications(self, medications: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """
        Validate medication data using rule-based checks.
        
        Args:
            medications (List[Dict[str, Any]]): List of medication objects.
            
        Returns:
            Tuple[bool, List[str]]: (is_valid, list of error messages)
        """
        errors = []
        is_valid = True
        
        try:
            if not isinstance(medications, list):
                errors.append("Medications must be a list")
                return False, errors
            
            for i, med in enumerate(medications):
                # Check required fields
                if "name" not in med or not med["name"]:
                    errors.append(f"Medication at index {i} is missing a name")
                    is_valid = False
                    continue
                
                # Check dosage format if present
                if "dosage" in med and med["dosage"]:
                    dosage = med["dosage"]
                    # Basic pattern: number followed by unit (mg, mcg, g, etc.)
                    if not re.search(r"\d+\s*[a-zA-Z]+", dosage):
                        errors.append(f"Medication '{med['name']}' has invalid dosage format: {dosage}")
                        is_valid = False
            
            return is_valid, errors
        except Exception as e:
            logger.error(f"Error validating medications: {str(e)}")
            errors.append(f"Error validating medications: {str(e)}")
            return False, errors
    
    def _validate_diagnoses(self, diagnoses: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """
        Validate diagnosis data using rule-based checks.
        
        Args:
            diagnoses (List[Dict[str, Any]]): List of diagnosis objects.
            
        Returns:
            Tuple[bool, List[str]]: (is_valid, list of error messages)
        """
        errors = []
        is_valid = True
        
        try:
            if not isinstance(diagnoses, list):
                errors.append("Diagnoses must be a list")
                return False, errors
            
            for i, diag in enumerate(diagnoses):
                # Check required fields
                if "condition" not in diag or not diag["condition"]:
                    errors.append(f"Diagnosis at index {i} is missing a condition")
                    is_valid = False
                
                # Check status values if present
                if "status" in diag and diag["status"]:
                    status = diag["status"].lower()
                    valid_statuses = ["active", "resolved", "chronic", "acute", "recurring", "in remission"]
                    if not any(valid_status in status for valid_status in valid_statuses):
                        errors.append(f"Diagnosis '{diag['condition']}' has potentially invalid status: {diag['status']}")
            
            return is_valid, errors
        except Exception as e:
            logger.error(f"Error validating diagnoses: {str(e)}")
            errors.append(f"Error validating diagnoses: {str(e)}")
            return False, errors
    
    def _validate_vital_signs(self, vital_signs: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate vital signs data using rule-based checks.
        
        Args:
            vital_signs (Dict[str, Any]): Vital signs object.
            
        Returns:
            Tuple[bool, List[str]]: (is_valid, list of error messages)
        """
        errors = []
        is_valid = True
        
        try:
            if not isinstance(vital_signs, dict):
                errors.append("Vital signs must be an object")
                return False, errors
            
            # Check temperature format if present
            if "temperature" in vital_signs and vital_signs["temperature"]:
                temp = vital_signs["temperature"]
                # Look for a number followed by F, C, or Fahrenheit/Celsius
                if not re.search(r"\d+\.?\d*\s*[°]?[FCfc]", temp) and not re.search(r"\d+\.?\d*\s*(?:Fahrenheit|Celsius)", temp):
                    errors.append(f"Invalid temperature format: {temp}")
                    is_valid = False
            
            # Check blood pressure format if present
            if "blood_pressure" in vital_signs and vital_signs["blood_pressure"]:
                bp = vital_signs["blood_pressure"]
                # Look for systolic/diastolic format (e.g., 120/80)
                if not re.search(r"\d+/\d+", bp):
                    errors.append(f"Invalid blood pressure format: {bp}")
                    is_valid = False
            
            # Check heart rate format if present
            if "heart_rate" in vital_signs and vital_signs["heart_rate"]:
                hr = vital_signs["heart_rate"]
                # Look for a number followed by bpm or beats per minute
                if not re.search(r"\d+\s*(?:bpm|BPM)?", hr) and not re.search(r"\d+\s*(?:beats per minute)", hr):
                    errors.append(f"Invalid heart rate format: {hr}")
                    is_valid = False
            
            # Check oxygen saturation format if present
            if "oxygen_saturation" in vital_signs and vital_signs["oxygen_saturation"]:
                o2_sat = vital_signs["oxygen_saturation"]
                # Look for a number followed by % or percent
                if not re.search(r"\d+\.?\d*\s*%", o2_sat) and not re.search(r"\d+\.?\d*\s*(?:percent)", o2_sat):
                    errors.append(f"Invalid oxygen saturation format: {o2_sat}")
                    is_valid = False
            
            return is_valid, errors
        except Exception as e:
            logger.error(f"Error validating vital signs: {str(e)}")
            errors.append(f"Error validating vital signs: {str(e)}")
            return False, errors
    
    def _validate_lab_results(self, lab_results: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """
        Validate laboratory results data using rule-based checks.
        
        Args:
            lab_results (List[Dict[str, Any]]): List of laboratory result objects.
            
        Returns:
            Tuple[bool, List[str]]: (is_valid, list of error messages)
        """
        errors = []
        is_valid = True
        
        try:
            if not isinstance(lab_results, list):
                errors.append("Lab results must be a list")
                return False, errors
            
            for i, lab in enumerate(lab_results):
                # Check required fields
                if "test_name" not in lab or not lab["test_name"]:
                    errors.append(f"Lab result at index {i} is missing a test name")
                    is_valid = False
                    continue
                
                # Check if result is present
                if "result" not in lab or not lab["result"]:
                    errors.append(f"Lab result '{lab['test_name']}' is missing a result value")
                    is_valid = False
            
            return is_valid, errors
        except Exception as e:
            logger.error(f"Error validating lab results: {str(e)}")
            errors.append(f"Error validating lab results: {str(e)}")
            return False, errors
