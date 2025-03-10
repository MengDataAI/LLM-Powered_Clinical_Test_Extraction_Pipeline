"""
Module for checking consistency of extracted clinical data.

This module provides functionality to ensure that extracted clinical data
is internally consistent across different sections.
"""

import logging
from typing import Dict, List, Any, Optional, Union, Tuple, Set

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ConsistencyChecker:
    """
    Class for checking consistency of extracted clinical data.
    
    This class provides methods to ensure that extracted clinical data
    is internally consistent across different sections.
    """
    
    def __init__(self):
        """Initialize the ConsistencyChecker."""
        pass
    
    def check_consistency(self, data: Dict[str, Any]) -> Tuple[bool, Dict[str, List[str]]]:
        """
        Check the consistency of extracted clinical data.
        
        Args:
            data (Dict[str, Any]): The extracted clinical data.
            
        Returns:
            Tuple[bool, Dict[str, List[str]]]: (is_consistent, inconsistencies by type)
        """
        try:
            inconsistencies = {}
            is_consistent = True
            
            # Check medications vs. plan consistency
            med_plan_consistent, med_plan_issues = self.check_medications_plan_consistency(data)
            if not med_plan_consistent:
                is_consistent = False
                inconsistencies["medications_plan"] = med_plan_issues
            
            # Check diagnoses vs. assessment consistency
            diag_assess_consistent, diag_assess_issues = self.check_diagnoses_assessment_consistency(data)
            if not diag_assess_consistent:
                is_consistent = False
                inconsistencies["diagnoses_assessment"] = diag_assess_issues
            
            # Check lab results vs. assessment/plan consistency
            lab_consistent, lab_issues = self.check_lab_results_consistency(data)
            if not lab_consistent:
                is_consistent = False
                inconsistencies["lab_results"] = lab_issues
            
            # Check allergies vs. medications consistency
            allergy_consistent, allergy_issues = self.check_allergies_medications_consistency(data)
            if not allergy_consistent:
                is_consistent = False
                inconsistencies["allergies_medications"] = allergy_issues
            
            return is_consistent, inconsistencies
        except Exception as e:
            logger.error(f"Error checking consistency: {str(e)}")
            raise
    
    def check_medications_plan_consistency(self, data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Check consistency between medications and treatment plan.
        
        Args:
            data (Dict[str, Any]): The extracted clinical data.
            
        Returns:
            Tuple[bool, List[str]]: (is_consistent, list of inconsistency messages)
        """
        inconsistencies = []
        
        try:
            # Skip if either medications or plan is missing
            if "medications" not in data or "plan" not in data:
                return True, []
            
            medications = data["medications"]
            plan = data["plan"]
            
            # Skip if either is empty
            if not medications or not plan:
                return True, []
            
            # Extract medication names (lowercase for comparison)
            med_names = set()
            for med in medications:
                if "name" in med and med["name"]:
                    med_names.add(med["name"].lower())
            
            # Check if medications mentioned in plan are in the medications list
            plan_meds = set()
            for plan_item in plan:
                if isinstance(plan_item, str):
                    # Look for medication mentions in plan items
                    for med_name in med_names:
                        if med_name in plan_item.lower():
                            plan_meds.add(med_name)
            
            # Check for medications in plan but not in medication list
            plan_only_meds = plan_meds - med_names
            if plan_only_meds:
                inconsistencies.append(
                    f"Medications mentioned in plan but not in medication list: {', '.join(plan_only_meds)}"
                )
            
            return len(inconsistencies) == 0, inconsistencies
        except Exception as e:
            logger.error(f"Error checking medications-plan consistency: {str(e)}")
            inconsistencies.append(f"Error checking medications-plan consistency: {str(e)}")
            return False, inconsistencies
    
    def check_diagnoses_assessment_consistency(self, data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Check consistency between diagnoses and assessment.
        
        Args:
            data (Dict[str, Any]): The extracted clinical data.
            
        Returns:
            Tuple[bool, List[str]]: (is_consistent, list of inconsistency messages)
        """
        inconsistencies = []
        
        try:
            # Skip if either diagnoses or assessment is missing
            if ("diagnoses" not in data and "assessment" not in data) or \
               ("past_medical_history" not in data and "assessment" not in data):
                return True, []
            
            # Get diagnoses from different possible sources
            all_diagnoses = set()
            
            # From dedicated diagnoses field
            if "diagnoses" in data and data["diagnoses"]:
                for diag in data["diagnoses"]:
                    if "condition" in diag and diag["condition"]:
                        all_diagnoses.add(diag["condition"].lower())
            
            # From past medical history
            if "past_medical_history" in data and data["past_medical_history"]:
                for item in data["past_medical_history"]:
                    if "condition" in item and item["condition"]:
                        all_diagnoses.add(item["condition"].lower())
            
            # From assessment
            assessment_diagnoses = set()
            if "assessment" in data and data["assessment"]:
                for item in data["assessment"]:
                    if isinstance(item, str):
                        assessment_diagnoses.add(item.lower())
            
            # Check for diagnoses in assessment but not in diagnoses list
            assessment_only = set()
            for assess_diag in assessment_diagnoses:
                if not any(diag in assess_diag for diag in all_diagnoses) and \
                   not any(assess_diag in diag for diag in all_diagnoses):
                    assessment_only.add(assess_diag)
            
            if assessment_only:
                inconsistencies.append(
                    f"Conditions in assessment but not in diagnoses: {', '.join(assessment_only)}"
                )
            
            return len(inconsistencies) == 0, inconsistencies
        except Exception as e:
            logger.error(f"Error checking diagnoses-assessment consistency: {str(e)}")
            inconsistencies.append(f"Error checking diagnoses-assessment consistency: {str(e)}")
            return False, inconsistencies
    
    def check_lab_results_consistency(self, data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Check consistency between lab results and assessment/plan.
        
        Args:
            data (Dict[str, Any]): The extracted clinical data.
            
        Returns:
            Tuple[bool, List[str]]: (is_consistent, list of inconsistency messages)
        """
        inconsistencies = []
        
        try:
            # Skip if lab_results is missing
            if "laboratory_results" not in data or not data["laboratory_results"]:
                return True, []
            
            # Get abnormal lab results
            abnormal_labs = []
            for lab in data["laboratory_results"]:
                if "interpretation" in lab and lab["interpretation"]:
                    interp = lab["interpretation"].lower()
                    if any(term in interp for term in ["abnormal", "elevated", "high", "low", "critical"]):
                        abnormal_labs.append(lab)
            
            # Skip if no abnormal labs
            if not abnormal_labs:
                return True, []
            
            # Check if abnormal labs are mentioned in assessment or plan
            mentioned_in_assessment_or_plan = False
            
            # Check assessment
            if "assessment" in data and data["assessment"]:
                for item in data["assessment"]:
                    if any(lab["test_name"].lower() in item.lower() for lab in abnormal_labs):
                        mentioned_in_assessment_or_plan = True
                        break
            
            # Check plan if not already found
            if not mentioned_in_assessment_or_plan and "plan" in data and data["plan"]:
                for item in data["plan"]:
                    if any(lab["test_name"].lower() in item.lower() for lab in abnormal_labs):
                        mentioned_in_assessment_or_plan = True
                        break
            
            if not mentioned_in_assessment_or_plan and abnormal_labs:
                lab_names = [lab["test_name"] for lab in abnormal_labs]
                inconsistencies.append(
                    f"Abnormal lab results not addressed in assessment or plan: {', '.join(lab_names)}"
                )
            
            return len(inconsistencies) == 0, inconsistencies
        except Exception as e:
            logger.error(f"Error checking lab results consistency: {str(e)}")
            inconsistencies.append(f"Error checking lab results consistency: {str(e)}")
            return False, inconsistencies
    
    def check_allergies_medications_consistency(self, data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Check consistency between allergies and medications.
        
        Args:
            data (Dict[str, Any]): The extracted clinical data.
            
        Returns:
            Tuple[bool, List[str]]: (is_consistent, list of inconsistency messages)
        """
        inconsistencies = []
        
        try:
            # Skip if either allergies or medications is missing
            if "allergies" not in data or "medications" not in data:
                return True, []
            
            allergies = data["allergies"]
            medications = data["medications"]
            
            # Skip if either is empty
            if not allergies or not medications:
                return True, []
            
            # Extract allergen names (lowercase for comparison)
            allergen_names = set()
            for allergy in allergies:
                if "allergen" in allergy and allergy["allergen"]:
                    allergen_names.add(allergy["allergen"].lower())
            
            # Check if any medication matches an allergen
            for med in medications:
                if "name" not in med or not med["name"]:
                    continue
                
                med_name = med["name"].lower()
                for allergen in allergen_names:
                    # Check for exact match or if allergen is a substring of medication name
                    if med_name == allergen or allergen in med_name:
                        inconsistencies.append(
                            f"Potential allergen '{allergen}' found in medication '{med['name']}'"
                        )
            
            return len(inconsistencies) == 0, inconsistencies
        except Exception as e:
            logger.error(f"Error checking allergies-medications consistency: {str(e)}")
            inconsistencies.append(f"Error checking allergies-medications consistency: {str(e)}")
            return False, inconsistencies
    
    def check_temporal_consistency(self, data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Check temporal consistency in the extracted data.
        
        Args:
            data (Dict[str, Any]): The extracted clinical data.
            
        Returns:
            Tuple[bool, List[str]]: (is_consistent, list of inconsistency messages)
        """
        # This is a placeholder for more sophisticated temporal consistency checking
        # that could be implemented in a future version
        return True, []
