"""
Unit tests for the consistency_checker module.

This module contains tests for the ConsistencyChecker class and its methods
for checking consistency of extracted clinical data.
"""

import pytest
from unittest.mock import patch

from src.validation.consistency_checker import ConsistencyChecker


class TestConsistencyChecker:
    """Test cases for the ConsistencyChecker class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.checker = ConsistencyChecker()
        
        # Sample extracted data with good consistency
        self.consistent_data = {
            "medications": [
                {
                    "name": "Lisinopril",
                    "dosage": "10mg",
                    "frequency": "daily",
                    "indication": "hypertension"
                },
                {
                    "name": "Azithromycin",
                    "dosage": "500mg",
                    "frequency": "daily",
                    "indication": "pneumonia"
                }
            ],
            "allergies": [
                {
                    "allergen": "Penicillin",
                    "reaction": "Rash",
                    "severity": "Moderate"
                }
            ],
            "diagnoses": [
                {
                    "condition": "Community-acquired pneumonia",
                    "location": "right lower lobe",
                    "status": "active"
                },
                {
                    "condition": "Hypertension",
                    "status": "controlled"
                }
            ],
            "laboratory_results": [
                {
                    "test_name": "WBC",
                    "value": "12.5",
                    "unit": "10^3/µL",
                    "reference_range": "4.5-11.0",
                    "interpretation": "Elevated"
                },
                {
                    "test_name": "CRP",
                    "value": "3.2",
                    "unit": "mg/dL",
                    "reference_range": "<1.0",
                    "interpretation": "Elevated"
                }
            ],
            "assessment": [
                "Community-acquired pneumonia, right lower lobe, as evidenced by elevated WBC and CRP",
                "Hypertension, controlled on current medication"
            ],
            "plan": [
                "Start Azithromycin 500mg daily for 3 days for pneumonia",
                "Continue Lisinopril 10mg daily for hypertension",
                "Follow-up in 1 week",
                "Repeat WBC and CRP in 3 days"
            ]
        }
        
        # Sample extracted data with inconsistencies
        self.inconsistent_data = {
            "medications": [
                {
                    "name": "Lisinopril",
                    "dosage": "10mg",
                    "frequency": "daily",
                    "indication": "hypertension"
                },
                {
                    "name": "Penicillin",  # Inconsistent with allergies
                    "dosage": "500mg",
                    "frequency": "twice daily",
                    "indication": "infection"
                }
            ],
            "allergies": [
                {
                    "allergen": "Penicillin",
                    "reaction": "Rash",
                    "severity": "Moderate"
                }
            ],
            "diagnoses": [
                {
                    "condition": "Hypertension",
                    "status": "controlled"
                }
                # Missing pneumonia diagnosis but mentioned in assessment
            ],
            "laboratory_results": [
                {
                    "test_name": "WBC",
                    "value": "12.5",
                    "unit": "10^3/µL",
                    "reference_range": "4.5-11.0",
                    "interpretation": "Elevated"
                }
                # Abnormal lab but not addressed in assessment or plan
            ],
            "assessment": [
                "Community-acquired pneumonia, right lower lobe",  # Not in diagnoses
                "Hypertension, controlled on current medication"
            ],
            "plan": [
                "Start Ceftriaxone 1g daily for pneumonia",  # Medication not in medications list
                "Continue Lisinopril 10mg daily for hypertension"
            ]
        }
    
    def test_check_consistency_all_consistent(self):
        """Test checking consistency with consistent data."""
        # Check consistency
        is_consistent, inconsistencies = self.checker.check_consistency(
            self.consistent_data
        )
        
        # Verify the result
        assert is_consistent
        assert len(inconsistencies) == 0
    
    def test_check_consistency_with_inconsistencies(self):
        """Test checking consistency with inconsistent data."""
        # Mock the individual consistency checking methods
        with patch.object(self.checker, 'check_medications_plan_consistency', return_value=(False, ["Medication inconsistency"])), \
             patch.object(self.checker, 'check_diagnoses_assessment_consistency', return_value=(False, ["Diagnosis inconsistency"])), \
             patch.object(self.checker, 'check_lab_results_consistency', return_value=(False, ["Lab inconsistency"])), \
             patch.object(self.checker, 'check_allergies_medications_consistency', return_value=(False, ["Allergy inconsistency"])):
            
            # Check consistency
            is_consistent, inconsistencies = self.checker.check_consistency(
                self.inconsistent_data
            )
            
            # Verify the result
            assert not is_consistent
            assert len(inconsistencies) == 4
            assert "medications_plan" in inconsistencies
            assert "diagnoses_assessment" in inconsistencies
            assert "lab_results" in inconsistencies
            assert "allergies_medications" in inconsistencies
            
            # Verify all checking methods were called
            self.checker.check_medications_plan_consistency.assert_called_once()
            self.checker.check_diagnoses_assessment_consistency.assert_called_once()
            self.checker.check_lab_results_consistency.assert_called_once()
            self.checker.check_allergies_medications_consistency.assert_called_once()
    
    def test_check_medications_plan_consistency(self):
        """Test checking consistency between medications and plan."""
        # Check consistency with consistent data
        is_consistent, inconsistencies = self.checker.check_medications_plan_consistency(
            self.consistent_data
        )
        
        # Verify the result
        assert is_consistent
        assert len(inconsistencies) == 0
        
        # Check consistency with inconsistent data
        is_consistent, inconsistencies = self.checker.check_medications_plan_consistency(
            self.inconsistent_data
        )
        
        # Verify the result
        assert not is_consistent
        assert len(inconsistencies) == 1
        assert "Ceftriaxone" in inconsistencies[0]
    
    def test_check_diagnoses_assessment_consistency(self):
        """Test checking consistency between diagnoses and assessment."""
        # Check consistency with consistent data
        is_consistent, inconsistencies = self.checker.check_diagnoses_assessment_consistency(
            self.consistent_data
        )
        
        # Verify the result
        assert is_consistent
        assert len(inconsistencies) == 0
        
        # Check consistency with inconsistent data
        is_consistent, inconsistencies = self.checker.check_diagnoses_assessment_consistency(
            self.inconsistent_data
        )
        
        # Verify the result
        assert not is_consistent
        assert len(inconsistencies) == 1
        assert "pneumonia" in inconsistencies[0].lower()
    
    def test_check_lab_results_consistency(self):
        """Test checking consistency between lab results and assessment/plan."""
        # Check consistency with consistent data
        is_consistent, inconsistencies = self.checker.check_lab_results_consistency(
            self.consistent_data
        )
        
        # Verify the result
        assert is_consistent
        assert len(inconsistencies) == 0
        
        # Create data with abnormal labs not addressed in assessment or plan
        data_with_unaddressed_labs = {
            "laboratory_results": [
                {
                    "test_name": "Potassium",
                    "value": "6.2",
                    "unit": "mmol/L",
                    "reference_range": "3.5-5.0",
                    "interpretation": "Critical high"
                }
            ],
            "assessment": [
                "Hypertension, controlled"
            ],
            "plan": [
                "Continue current medications"
            ]
        }
        
        # Check consistency with inconsistent data
        is_consistent, inconsistencies = self.checker.check_lab_results_consistency(
            data_with_unaddressed_labs
        )
        
        # Verify the result
        assert not is_consistent
        assert len(inconsistencies) == 1
        assert "Potassium" in inconsistencies[0]
    
    def test_check_allergies_medications_consistency(self):
        """Test checking consistency between allergies and medications."""
        # Check consistency with consistent data
        is_consistent, inconsistencies = self.checker.check_allergies_medications_consistency(
            self.consistent_data
        )
        
        # Verify the result
        assert is_consistent
        assert len(inconsistencies) == 0
        
        # Check consistency with inconsistent data
        is_consistent, inconsistencies = self.checker.check_allergies_medications_consistency(
            self.inconsistent_data
        )
        
        # Verify the result
        assert not is_consistent
        assert len(inconsistencies) == 1
        assert "Penicillin" in inconsistencies[0]
    
    def test_missing_data_sections(self):
        """Test handling of missing data sections."""
        # Create data with missing sections
        incomplete_data = {
            "medications": [
                {
                    "name": "Lisinopril",
                    "dosage": "10mg",
                    "frequency": "daily"
                }
            ]
            # Missing other sections
        }
        
        # Check consistency
        is_consistent, inconsistencies = self.checker.check_consistency(
            incomplete_data
        )
        
        # Verify the result - should be consistent since we can't check missing sections
        assert is_consistent
        assert len(inconsistencies) == 0
        
        # Check individual methods with missing data
        is_consistent, _ = self.checker.check_medications_plan_consistency(incomplete_data)
        assert is_consistent  # Should be consistent when plan is missing
        
        is_consistent, _ = self.checker.check_diagnoses_assessment_consistency(incomplete_data)
        assert is_consistent  # Should be consistent when diagnoses and assessment are missing
        
        is_consistent, _ = self.checker.check_lab_results_consistency(incomplete_data)
        assert is_consistent  # Should be consistent when lab results are missing
        
        is_consistent, _ = self.checker.check_allergies_medications_consistency(incomplete_data)
        assert is_consistent  # Should be consistent when allergies are missing
    
    def test_error_handling(self):
        """Test error handling in consistency checking."""
        # Mock check_medications_plan_consistency to raise an exception
        with patch.object(self.checker, 'check_medications_plan_consistency', side_effect=Exception("Test error")):
            # Check consistency
            is_consistent, inconsistencies = self.checker.check_consistency(
                self.consistent_data
            )
            
            # Verify the result
            assert not is_consistent
            assert "medications_plan" in inconsistencies
            assert "Test error" in str(inconsistencies["medications_plan"][0])
