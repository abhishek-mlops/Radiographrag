import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

# 1. Load your actual data
cases_df = pd.read_parquet('data/interim/02_radiology_split_clean/case_split.parquet')
# Take 50 cases
cases_to_validate = cases_df.head(50)

# 2. Create workbook
wb = Workbook()
ws = wb.active
ws.title = "Validation_Cases"

# Headers
headers = ["Case ID", "Disease 1", "Confidence 1", "Specialty 1", "Evidence 1",
           "Disease 2", "Confidence 2", "Specialty 2", "Evidence 2",
           "Disease 3", "Confidence 3", "Specialty 3", "Evidence 3",
           "AI Confirmed", "Doctor Confirmation", "Doctor Notes"]

# Style headers
header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
header_font = Font(bold=True, color="FFFFFF")

for col, header in enumerate(headers, 1):
    cell = ws.cell(row=1, column=col, value=header)
    cell.fill = header_fill
    cell.font = header_font
    cell.alignment = Alignment(horizontal="center")

# 3. Populate with real data
for row_idx, (_, row) in enumerate(cases_to_validate.iterrows(), 2):
    ws.cell(row=row_idx, column=1, value=row['case_id'])
    # You can populate other columns here as needed from your data analysis
    ws.cell(row=row_idx, column=14, value="✓") # Default AI Confirmed

# 4. Save
wb.save("RadiographRAG_Doctor_Validation.xlsx")
print("✅ File RadiographRAG_Doctor_Validation.xlsx successfully updated with 50 cases!")