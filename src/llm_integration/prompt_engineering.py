"""
Module for prompt engineering to extract clinical information.

This module provides functionality to create dynamic prompts for LLMs
to extract structured clinical data from medical notes.
"""

import json
import logging
from typing import Dict, List, Any, Optional, Union

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class PromptTemplate:
    """
    Class for creating and managing prompt templates for clinical data extraction.
    
    This class provides methods to create dynamic prompts for LLMs to extract
    structured clinical data from medical notes.
    """
    
    def __init__(self):
        """Initialize the PromptTemplate."""
        # Base system message for clinical data extraction
        self.base_system_message = (
            "You are a highly skilled medical AI assistant trained to extract structured "
            "clinical information from medical notes. Your task is to accurately identify "
            "and extract the requested clinical data, maintaining the exact medical terminology "
            "used in the original text. If the requested information is not present, indicate "
            "with 'Not mentioned'. Always format your response as a valid JSON object."
        )
    
    def create_extraction_prompt(self, clinical_note: str, 
                               extraction_fields: List[str]) -> Dict[str, str]:
        """
        Create a prompt for extracting specific fields from a clinical note.
        
        Args:
            clinical_note (str): The clinical note text.
            extraction_fields (List[str]): List of fields to extract.
            
        Returns:
            Dict[str, str]: Dictionary containing the system message and user prompt.
        """
        try:
            # Create field descriptions with examples
            field_descriptions = []
            for field in extraction_fields:
                description = self._get_field_description(field)
                field_descriptions.append(f"- {field}: {description}")
            
            field_text = "\n".join(field_descriptions)
            
            # Create the user prompt
            user_prompt = (
                f"Extract the following information from the clinical note below:\n\n"
                f"{field_text}\n\n"
                f"Format your response as a JSON object with these fields as keys.\n\n"
                f"CLINICAL NOTE:\n{clinical_note}\n\n"
                f"EXTRACTED INFORMATION (JSON format):"
            )
            
            return {
                "system_message": self.base_system_message,
                "user_prompt": user_prompt
            }
        except Exception as e:
            logger.error(f"Error creating extraction prompt: {str(e)}")
            raise
    
    def create_comprehensive_extraction_prompt(self, clinical_note: str) -> Dict[str, str]:
        """
        Create a prompt for comprehensive extraction of clinical information.
        
        Args:
            clinical_note (str): The clinical note text.
            
        Returns:
            Dict[str, str]: Dictionary containing the system message and user prompt.
        """
        try:
            # Define the comprehensive extraction schema
            schema = {
                "patient_demographics": {
                    "description": "Basic patient information including age, gender if mentioned",
                    "type": "object"
                },
                "chief_complaint": {
                    "description": "The primary reason for the patient's visit",
                    "type": "string"
                },
                "history_of_present_illness": {
                    "description": "Detailed description of the current medical problem",
                    "type": "string"
                },
                "past_medical_history": {
                    "description": "List of previous medical conditions",
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "condition": {"type": "string"},
                            "diagnosis_date": {"type": "string"}
                        }
                    }
                },
                "medications": {
                    "description": "Current medications",
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "dosage": {"type": "string"},
                            "frequency": {"type": "string"},
                            "route": {"type": "string"}
                        }
                    }
                },
                "allergies": {
                    "description": "Known allergies and reactions",
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "allergen": {"type": "string"},
                            "reaction": {"type": "string"}
                        }
                    }
                },
                "vital_signs": {
                    "description": "Measured vital signs",
                    "type": "object",
                    "properties": {
                        "temperature": {"type": "string"},
                        "blood_pressure": {"type": "string"},
                        "heart_rate": {"type": "string"},
                        "respiratory_rate": {"type": "string"},
                        "oxygen_saturation": {"type": "string"}
                    }
                },
                "physical_examination": {
                    "description": "Findings from physical examination",
                    "type": "object",
                    "properties": {
                        "general": {"type": "string"},
                        "heent": {"type": "string"},
                        "cardiovascular": {"type": "string"},
                        "respiratory": {"type": "string"},
                        "gastrointestinal": {"type": "string"},
                        "musculoskeletal": {"type": "string"},
                        "neurological": {"type": "string"},
                        "skin": {"type": "string"}
                    }
                },
                "laboratory_results": {
                    "description": "Results from laboratory tests",
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "test_name": {"type": "string"},
                            "result": {"type": "string"},
                            "reference_range": {"type": "string"}
                        }
                    }
                },
                "imaging_results": {
                    "description": "Results from imaging studies",
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "study_type": {"type": "string"},
                            "findings": {"type": "string"}
                        }
                    }
                },
                "assessment": {
                    "description": "Diagnoses and clinical impressions",
                    "type": "array",
                    "items": {"type": "string"}
                },
                "plan": {
                    "description": "Treatment plan and next steps",
                    "type": "array",
                    "items": {"type": "string"}
                },
                "follow_up": {
                    "description": "Follow-up instructions and timing",
                    "type": "string"
                }
            }
            
            # Create a JSON schema representation
            schema_str = json.dumps(schema, indent=2)
            
            # Enhanced system message for comprehensive extraction
            system_message = (
                f"{self.base_system_message}\n\n"
                f"Extract information according to the following JSON schema. For any field "
                f"where information is not present in the note, use null or an empty array as appropriate. "
                f"Ensure the output is valid JSON that conforms to this schema:\n\n"
                f"{schema_str}"
            )
            
            # Create the user prompt
            user_prompt = (
                f"Extract all relevant clinical information from the following medical note "
                f"according to the schema provided in the system message. Format your response "
                f"as a valid JSON object.\n\n"
                f"CLINICAL NOTE:\n{clinical_note}\n\n"
                f"EXTRACTED INFORMATION (JSON format):"
            )
            
            return {
                "system_message": system_message,
                "user_prompt": user_prompt
            }
        except Exception as e:
            logger.error(f"Error creating comprehensive extraction prompt: {str(e)}")
            raise
    
    def create_targeted_extraction_prompt(self, clinical_note: str, 
                                        target_category: str) -> Dict[str, str]:
        """
        Create a prompt for extracting information from a specific category.
        
        Args:
            clinical_note (str): The clinical note text.
            target_category (str): The category to focus extraction on
                (e.g., "medications", "diagnoses").
            
        Returns:
            Dict[str, str]: Dictionary containing the system message and user prompt.
        """
        try:
            # Get the specific schema and instructions for the target category
            category_schema, instructions = self._get_category_schema(target_category)
            
            # Enhanced system message for targeted extraction
            system_message = (
                f"{self.base_system_message}\n\n"
                f"Focus specifically on extracting {target_category} information from the clinical note. "
                f"{instructions}\n\n"
                f"Use the following schema for your response:\n{category_schema}"
            )
            
            # Create the user prompt
            user_prompt = (
                f"Extract all {target_category} information from the following clinical note. "
                f"Be thorough and precise, capturing all relevant details.\n\n"
                f"CLINICAL NOTE:\n{clinical_note}\n\n"
                f"EXTRACTED {target_category.upper()} (JSON format):"
            )
            
            return {
                "system_message": system_message,
                "user_prompt": user_prompt
            }
        except Exception as e:
            logger.error(f"Error creating targeted extraction prompt: {str(e)}")
            raise
    
    def create_comparison_prompt(self, clinical_note: str, previous_note: str,
                               focus_areas: List[str] = None) -> Dict[str, str]:
        """
        Create a prompt for comparing current and previous clinical notes.
        
        Args:
            clinical_note (str): The current clinical note text.
            previous_note (str): The previous clinical note text.
            focus_areas (List[str], optional): Specific areas to focus comparison on.
                Defaults to None.
            
        Returns:
            Dict[str, str]: Dictionary containing the system message and user prompt.
        """
        try:
            # Define focus areas if not provided
            if not focus_areas:
                focus_areas = ["medications", "symptoms", "vital_signs", "assessment", "plan"]
            
            focus_text = ", ".join(focus_areas)
            
            # Enhanced system message for comparison
            system_message = (
                f"{self.base_system_message}\n\n"
                f"Your task is to compare two clinical notes (previous and current) and identify "
                f"significant changes, new findings, resolved issues, and ongoing concerns. "
                f"Focus particularly on changes in: {focus_text}. "
                f"Format your response as a JSON object with 'changes', 'new_findings', "
                f"'resolved_issues', and 'ongoing_concerns' as keys."
            )
            
            # Create the user prompt
            user_prompt = (
                f"Compare the previous and current clinical notes below. Identify significant "
                f"changes, new findings, resolved issues, and ongoing concerns, focusing on: {focus_text}.\n\n"
                f"PREVIOUS CLINICAL NOTE:\n{previous_note}\n\n"
                f"CURRENT CLINICAL NOTE:\n{clinical_note}\n\n"
                f"COMPARISON RESULTS (JSON format):"
            )
            
            return {
                "system_message": system_message,
                "user_prompt": user_prompt
            }
        except Exception as e:
            logger.error(f"Error creating comparison prompt: {str(e)}")
            raise
    
    def _get_field_description(self, field: str) -> str:
        """
        Get the description for a specific extraction field.
        
        Args:
            field (str): The field name.
            
        Returns:
            str: Description of the field.
        """
        field_descriptions = {
            "diagnoses": "List of all medical diagnoses mentioned in the note",
            "medications": "List of medications with dosage, frequency, and route if available",
            "allergies": "List of patient allergies and reactions if mentioned",
            "vital_signs": "Recorded vital signs including temperature, blood pressure, heart rate, etc.",
            "lab_results": "Laboratory test results with values and reference ranges if available",
            "chief_complaint": "The primary reason for the patient's visit or admission",
            "history_of_present_illness": "Narrative description of the development of the patient's illness",
            "past_medical_history": "List of the patient's significant past medical conditions",
            "physical_examination": "Findings from the physical examination",
            "assessment": "The provider's assessment or impression of the patient's condition",
            "plan": "The treatment plan and next steps",
            "follow_up": "Instructions for follow-up care"
        }
        
        return field_descriptions.get(field, "Extract this information from the note")
    
    def _get_category_schema(self, category: str) -> tuple:
        """
        Get the schema and instructions for a specific category.
        
        Args:
            category (str): The category name.
            
        Returns:
            tuple: (JSON schema as string, instructions)
            
        Raises:
            ValueError: If the category is not supported.
        """
        category = category.lower()
        
        if category == "medications":
            schema = {
                "medications": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "dosage": {"type": "string"},
                            "frequency": {"type": "string"},
                            "route": {"type": "string"},
                            "indication": {"type": "string"},
                            "status": {"type": "string"}
                        }
                    }
                }
            }
            instructions = (
                "For each medication, extract the name, dosage, frequency, route of administration, "
                "indication (if mentioned), and status (e.g., 'current', 'discontinued', 'new'). "
                "Use exactly the terminology found in the note."
            )
        
        elif category == "diagnoses":
            schema = {
                "diagnoses": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "condition": {"type": "string"},
                            "status": {"type": "string"},
                            "severity": {"type": "string"},
                            "onset": {"type": "string"},
                            "treatment_response": {"type": "string"}
                        }
                    }
                }
            }
            instructions = (
                "Extract all diagnoses mentioned in the note, including primary and secondary diagnoses. "
                "For each diagnosis, include the condition name, status (e.g., 'active', 'resolved', 'chronic'), "
                "severity if mentioned, onset information if available, and any notes on treatment response."
            )
        
        elif category == "lab_results":
            schema = {
                "lab_results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "test_name": {"type": "string"},
                            "result": {"type": "string"},
                            "units": {"type": "string"},
                            "reference_range": {"type": "string"},
                            "interpretation": {"type": "string"},
                            "collection_date": {"type": "string"}
                        }
                    }
                }
            }
            instructions = (
                "Extract all laboratory results mentioned in the note. Include the test name, numeric or "
                "qualitative result, units of measurement, reference range if provided, clinical interpretation "
                "(e.g., 'elevated', 'normal', 'critical'), and collection date if mentioned."
            )
        
        elif category == "vital_signs":
            schema = {
                "vital_signs": {
                    "type": "object",
                    "properties": {
                        "temperature": {"type": "string"},
                        "blood_pressure": {"type": "string"},
                        "heart_rate": {"type": "string"},
                        "respiratory_rate": {"type": "string"},
                        "oxygen_saturation": {"type": "string"},
                        "pain_score": {"type": "string"},
                        "weight": {"type": "string"},
                        "height": {"type": "string"},
                        "bmi": {"type": "string"}
                    }
                }
            }
            instructions = (
                "Extract all vital signs recorded in the note, including temperature, blood pressure, heart rate, "
                "respiratory rate, oxygen saturation, pain score, weight, height, and BMI if available. "
                "Include units of measurement as provided in the note."
            )
        
        elif category == "plan":
            schema = {
                "plan": {
                    "type": "object",
                    "properties": {
                        "medications": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "procedures": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "imaging": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "lab_tests": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "consultations": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "patient_education": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "follow_up": {"type": "string"}
                    }
                }
            }
            instructions = (
                "Extract the complete treatment plan from the note, organized into categories: "
                "medications (new, changed, or continued), procedures to be performed, imaging studies, "
                "laboratory tests, specialist consultations, patient education points, and follow-up instructions. "
                "Capture the specific details for each plan element."
            )
        
        else:
            raise ValueError(f"Unsupported category: {category}")
        
        return json.dumps(schema, indent=2), instructions
