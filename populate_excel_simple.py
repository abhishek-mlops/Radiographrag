import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from pathlib import Path

# Load actual case data
try:
    cases_path = Path('data/interim/02_radiology_split_clean/case_split.parquet')
    cases_df = pd.read_parquet(cases_path)
    # Take 50 cases
    cases_to_validate = cases_df.head(50)
except Exception as e:
    print(f"Error loading case data: {e}")
    # Fallback to sample IDs if file not found
    cases_to_validate = pd.DataFrame({'case_id': [f'PMC00000_0{i}' for i in range(1, 51)]})

# Create workbook
wb = Workbook()
ws = wb.active
ws.title = "Validation_Cases"

# Headers
headers = ["Case ID", "Disease Details"]

# Style headers
header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
header_font = Font(bold=True, color="FFFFFF")

for col, header in enumerate(headers, 1):
    cell = ws.cell(row=1, column=col, value=header)
    cell.fill = header_fill
    cell.font = header_font
    cell.alignment = Alignment(horizontal="center")

# Populate with real data
for row_idx, (_, row) in enumerate(cases_to_validate.iterrows(), 2):
    ws.cell(row=row_idx, column=1, value=row['case_id'])
    # You can customize this 'Disease Details' cell with your detected conditions
    ws.cell(row=row_idx, column=2, value="[Conditions & Evidence to be validated]")

# Adjust column widths
ws.column_dimensions['A'].width = 25
ws.column_dimensions['B'].width = 80

# Save
wb.save("RadiographRAG_Doctor_Validation.xlsx")
print("✅ File created: RadiographRAG_Doctor_Validation.xlsx with 50 cases and 2 columns")
