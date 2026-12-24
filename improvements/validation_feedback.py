"""Validation feedback system to flag potential improvements"""
import pandas as pd

def generate_validation_report(df_results):
    """Generate report of potential improvements"""
    report = {
        'total_cases': len(df_results),
        'issues_to_review': []
    }
    
    # Flag uncertain laterality
    uncertain = df_results[df_results['laterality'].isin(['uncertain', 'bilateral unclear'])] if 'laterality' in df_results.columns else pd.DataFrame()
    if not uncertain.empty:
        report['issues_to_review'].append({
            'type': 'laterality',
            'count': len(uncertain),
            'examples': uncertain.head(3).to_dict('records')
        })
    
    # Flag negative findings without 'absent' polarity
    negative_unclear = df_results[
        (df_results['quote'].str.contains('no signs of|absent', case=False, na=False)) &
        (~df_results['polarity'].str.contains('absent|negative', case=False, na=False))
    ] if 'polarity' in df_results.columns and 'quote' in df_results.columns else pd.DataFrame()
    
    if not negative_unclear.empty:
        report['issues_to_review'].append({
            'type': 'polarity',
            'count': len(negative_unclear),
            'examples': negative_unclear.head(3).to_dict('records')
        })
    
    return report

if __name__ == "__main__":
    print("✅ Validation feedback system ready")
    print("   • Flags uncertain laterality")
    print("   • Identifies polarity issues") 
    print("   • Suggests improvements to review")
