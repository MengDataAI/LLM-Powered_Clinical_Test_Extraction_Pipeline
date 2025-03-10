"""
Mock LLM client for testing purposes.

This module provides a mock implementation of the LLM client interface
for testing the clinical data extraction pipeline without making actual API calls.

Author: Nicole LeGuern (@CodeQueenie)
"""

import json
import logging
from typing import Dict, Any, Optional

from src.llm_integration.llm_client import LLMClient

logger = logging.getLogger(__name__)

class MockLLMClient(LLMClient):
    """
    Mock LLM client for testing purposes.
    
    This class mimics the behavior of the real LLM client but returns
    predefined responses instead of making actual API calls.
    """
    
    def __init__(self, provider: str = "mock", api_key: Optional[str] = None, model: str = "mock-model"):
        """
        Initialize the mock LLM client.
        
        Args:
            provider: The mock provider name.
            api_key: Not used in the mock client.
            model: Not used in the mock client.
        """
        super().__init__(api_key, model)
        self.provider = provider
        logger.info(f"Initialized MockLLMClient with {provider} provider")
    
    def query(self, prompt: str, temperature: float = 0.0, max_tokens: int = 1000,
             system_message: str = None, **kwargs) -> Dict[str, Any]:
        """
        Mock implementation of the query method.
        
        Args:
            prompt: The input prompt.
            temperature: Not used in the mock client.
            max_tokens: Not used in the mock client.
            system_message: Not used in the mock client.
            **kwargs: Additional arguments (not used).
            
        Returns:
            A dictionary containing the mock response.
        """
        logger.info(f"Mock API call with prompt length: {len(prompt)}")
        
        # Check for keywords in the prompt to determine the type of response
        if "comprehensive" in prompt.lower():
            return self._get_comprehensive_extraction_response()
        elif "medications" in prompt.lower():
            return self._get_medications_extraction_response()
        elif "compare" in prompt.lower():
            return self._get_comparison_response()
        elif "validate" in prompt.lower():
            return self._get_validation_response()
        else:
            # Default response
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({
                                "extraction_results": {
                                    "note_summary": "This is a mock extraction response."
                                }
                            })
                        }
                    }
                ]
            }
    
    def extract_response_text(self, response: Dict[str, Any]) -> str:
        """
        Extract the text content from a mock API response.
        
        Args:
            response: The API response.
            
        Returns:
            The extracted text content.
        """
        if "choices" in response:
            return response["choices"][0]["message"]["content"]
        elif "content" in response:
            return response["content"]
        else:
            return json.dumps({"error": "Unable to extract response text"})
    
    def _get_comprehensive_extraction_response(self) -> Dict[str, Any]:
        """Get a mock comprehensive extraction response."""
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "patient_demographics": {
                                "age": "45-year-old",
                                "gender": "individual"
                            },
                            "chief_complaint": "Persistent cough for 2 weeks, fatigue, and mild fever",
                            "history_of_present_illness": "2-week history of productive cough with yellow-green sputum, intermittent fever (max 100.4°F), fatigue, and decreased appetite",
                            "past_medical_history": [
                                "Asthma (diagnosed 2015)",
                                "Hypertension (diagnosed 2018)",
                                "Seasonal allergies"
                            ],
                            "medications": [
                                {
                                    "name": "Lisinopril",
                                    "dosage": "10mg",
                                    "frequency": "daily",
                                    "route": None
                                },
                                {
                                    "name": "Albuterol inhaler",
                                    "dosage": None,
                                    "frequency": "PRN",
                                    "route": "inhalation"
                                },
                                {
                                    "name": "Fluticasone nasal spray",
                                    "dosage": None,
                                    "frequency": "PRN",
                                    "route": "nasal"
                                },
                                {
                                    "name": "Loratadine",
                                    "dosage": "10mg",
                                    "frequency": "daily during allergy season",
                                    "route": None
                                }
                            ],
                            "allergies": [
                                {
                                    "allergen": "Penicillin",
                                    "reaction": "hives"
                                },
                                {
                                    "allergen": "Sulfa drugs",
                                    "reaction": "rash"
                                }
                            ],
                            "vital_signs": {
                                "temperature": "99.8°F",
                                "blood_pressure": "138/82",
                                "heart_rate": "88",
                                "respiratory_rate": "18",
                                "oxygen_saturation": "97% on room air"
                            },
                            "physical_examination": {
                                "general": "Alert, oriented, mild distress with episodes of coughing",
                                "heent": "Oropharynx mildly erythematous, no exudate",
                                "neck": "No lymphadenopathy",
                                "lungs": "Scattered rhonchi bilaterally, occasional wheezes on forced expiration",
                                "cardiovascular": "Regular rate and rhythm, no murmurs",
                                "abdomen": "Soft, non-tender, non-distended"
                            },
                            "laboratory_results": {
                                "cbc": "WBC 12.5, otherwise normal",
                                "cmp": "Within normal limits",
                                "imaging": "Chest X-ray: Patchy infiltrates in right lower lobe"
                            },
                            "assessment": [
                                "Community-acquired pneumonia, right lower lobe",
                                "Acute bronchitis with asthma exacerbation",
                                "Hypertension, controlled"
                            ],
                            "plan": [
                                "Azithromycin 500mg on day 1, then 250mg daily for 4 days",
                                "Prednisone 40mg daily for 5 days",
                                "Increase albuterol inhaler to every 4-6 hours as needed",
                                "Continue current hypertension medication",
                                "Follow up in 7 days or sooner if symptoms worsen",
                                "Consider pulmonary function testing at follow-up visit",
                                "Advised to rest, increase fluid intake, and monitor temperature"
                            ],
                            "additional_notes": "Patient educated on signs of worsening respiratory status that would warrant immediate medical attention. Provided with work excuse note for 3 days."
                        })
                    }
                }
            ]
        }
    
    def _get_medications_extraction_response(self) -> Dict[str, Any]:
        """Get a mock medications extraction response."""
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "medications": [
                                {
                                    "name": "Lisinopril",
                                    "dosage": "10mg",
                                    "frequency": "daily",
                                    "route": None
                                },
                                {
                                    "name": "Albuterol inhaler",
                                    "dosage": None,
                                    "frequency": "PRN",
                                    "route": "inhalation"
                                },
                                {
                                    "name": "Fluticasone nasal spray",
                                    "dosage": None,
                                    "frequency": "PRN",
                                    "route": "nasal"
                                },
                                {
                                    "name": "Loratadine",
                                    "dosage": "10mg",
                                    "frequency": "daily during allergy season",
                                    "route": None
                                }
                            ]
                        })
                    }
                }
            ]
        }
    
    def _get_comparison_response(self) -> Dict[str, Any]:
        """Get a mock comparison response."""
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "comparison_results": {
                                "vital_signs": {
                                    "changes": [
                                        {
                                            "field": "blood_pressure",
                                            "previous": "138/82",
                                            "current": "132/78",
                                            "significance": "Improvement"
                                        },
                                        {
                                            "field": "heart_rate",
                                            "previous": "88",
                                            "current": "76",
                                            "significance": "Improvement"
                                        },
                                        {
                                            "field": "temperature",
                                            "previous": "99.8°F",
                                            "current": "98.6°F",
                                            "significance": "Improvement - fever resolved"
                                        }
                                    ]
                                },
                                "assessment": {
                                    "changes": [
                                        {
                                            "field": "diagnosis_1",
                                            "previous": "Community-acquired pneumonia",
                                            "current": "Resolving pneumonia",
                                            "significance": "Improvement in condition"
                                        }
                                    ]
                                },
                                "medications": {
                                    "changes": [],
                                    "notes": "No significant changes in medications"
                                }
                            },
                            "summary": "Patient shows improvement in vital signs and pneumonia is resolving. No changes in medication regimen."
                        })
                    }
                }
            ]
        }
    
    def _get_validation_response(self) -> Dict[str, Any]:
        """Get a mock validation response."""
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "validation_results": {
                                "is_valid": True,
                                "issues": [],
                                "suggestions": []
                            }
                        })
                    }
                }
            ]
        }
