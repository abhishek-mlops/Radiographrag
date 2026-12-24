import pytest
import pandas as pd
from pathlib import Path

def test_patient_split_integrity():
    """Verify no patient appears in multiple splits"""
    split_dir = Path('data/interim/02_radiology_split')
    cases = pd.read_parquet(split_dir / 'case_split.parquet')
    
    patient_splits = cases.groupby('patient_id')['split'].nunique()
    leaked_patients = patient_splits[patient_splits > 1]
    
    assert len(leaked_patients) == 0, f"Patients in multiple splits: {list(leaked_patients.index[:5])}"

def test_article_split_integrity():
    """Verify no article spans multiple splits"""
    split_dir = Path('data/interim/02_radiology_split')
    cases = pd.read_parquet(split_dir / 'case_split.parquet')
    
    article_splits = cases.groupby('article_id')['split'].nunique()
    leaked_articles = article_splits[article_splits > 1]
    
    assert len(leaked_articles) == 0, f"Articles in multiple splits: {list(leaked_articles.index[:5])}"

def test_split_sizes_have_expected_proportions():
    """Verify reasonable split distribution"""
    split_dir = Path('data/interim/02_radiology_split')
    cases = pd.read_parquet(split_dir / 'case_split.parquet')
    
    split_counts = cases['split'].value_counts()
    total = len(cases)
    
    # Basic sanity checks for expected proportions
    assert split_counts.get('graph', 0) > total * 0.7, "Graph split too small"
    assert split_counts.get('test', 0) < total * 0.15, "Test split too large"
    assert split_counts.get('dev', 0) < total * 0.15, "Dev split too large"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
