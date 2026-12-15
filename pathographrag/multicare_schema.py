"""Constants describing the MultiCaRe release files and its image taxonomy.

Taken from the multiversity package (v2.0.8) and the MCR_TX taxonomy OWL file
shipped inside it (multiversity/data/GT_MCR_TX_input_format.owx).
"""

# ---------------------------------------------------------------------------
# Release files (inside the folder that MedicalDatasetCreator calls
# "whole_multicare_dataset", or wherever you unpacked the Zenodo record)
# ---------------------------------------------------------------------------
METADATA_FILE = "metadata.parquet"          # one row per article, struct column 'article_metadata'
CASES_FILE = "cases.parquet"                # one row per article, list-of-struct column 'cases'
IMAGES_FILE = "captions_and_labels.csv"     # one row per (split) image
CASE_IMAGES_FILE = "case_images.parquet"    # raw image metadata (not needed for step 1)
DATA_DICTIONARY_FILE = "data_dictionary.csv"
IMAGE_ARCHIVES = [f"PMC{i}.zip" for i in range(1, 10)]   # unpack to PMC1/ ... PMC9/

# Columns of captions_and_labels.csv that step 1 cannot work without.
REQUIRED_IMAGE_COLUMNS = [
    "file",
    "patient_id",
    "caption",
    "image_type",
    "ml_labels_for_supervised_classification",
    "gt_labels_for_semisupervised_classification",
]
# Columns used when present (they exist in v2.x/v3 but are not essential).
OPTIONAL_IMAGE_COLUMNS = [
    "file_id",
    "main_image",
    "image_component",
    "license",
    "file_size",
    "case_substring",
    "image_subtype",
]
# Columns stored in the CSV as stringified Python lists.
LIST_COLUMNS = [
    "case_substring",
    "ml_labels_for_supervised_classification",
    "gt_labels_for_semisupervised_classification",
]

ARTICLE_FIELDS = [
    "pmcid", "doi", "pmid", "title", "year", "authors", "journal",
    "journal_detail", "link", "license", "keywords", "mesh_terms",
    "major_mesh_terms",
]
CASE_FIELDS = ["case_id", "case_text", "age", "gender"]

# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------
# Children of 'image_type' in MCR_TX. Exactly one applies to each image.
IMAGE_TYPES = [
    "chart",
    "electrography",
    "endoscopy",
    "medical_photograph",
    "ophthalmic_imaging",
    "pathology",
    "radiology",
]

# Direct children of 'pathology' in the full taxonomy (MCR_TX), plus the
# immunostaining sub-branch: immunostaining > ihc > immunofluorescence.
# Negative classes (no_ihc, no_immunofluorescence) are deliberately excluded.
STAIN_CLASSES = [
    "acid_fast",
    "alcian_blue",
    "congo_red",
    "fish",
    "giemsa",
    "gram",
    "h&e",
    "immunostaining",
    "ihc",
    "immunofluorescence",
    "masson_trichrome",
    "methenamine_silver",
    "methylene_blue",
    "papanicolaou",
    "pas",
    "van_gieson",
]

# Child -> parent inside the stain branch; used to keep only the most
# specific stain (an image labelled ihc and immunostaining is 'ihc').
STAIN_PARENT = {
    "ihc": "immunostaining",
    "immunofluorescence": "ihc",
}

# The reduced ML taxonomy (ML_MCR_TX) stops at 'immunostaining', so ML stain
# labels are compared with caption stain labels at this coarser level.
STAIN_COARSE = {
    "ihc": "immunostaining",
    "immunofluorescence": "immunostaining",
}

# Selection tiers for a candidate pathology image.
TIER_AGREE = "A_agree"                    # caption label and ML label both say pathology
TIER_GT_ONLY = "B_caption_only"           # caption says pathology, ML says another type
TIER_ML_UNLABELLED = "C_ml_only_no_caption_type"  # ML says pathology, caption gives no image type
TIER_ML_CONFLICT = "D_ml_only_caption_conflict"   # ML says pathology, caption names another type
# Without an image check: tier B dropped (0 of 40 reviewed were micrographs), D excluded.
DEFAULT_KEEP_TIERS = [TIER_AGREE, TIER_ML_UNLABELLED]

# Caption wording that signals a micrograph. In the manual review, all 34 tier-A
# images whose caption matched this were micrographs; all 5 tier-A misses lacked it.
STRONG_MICROSCOPY_PATTERN = (
    r"\bh\s?&\s?e\b|\bh\s?and\s?e\b|hematoxylin|haematoxylin|\bstain|immuno|micrograph|microscop"
    r"|magnification|\bhistolog|histopatholog|\bcytolog|\bfish\b|\bgram\b|giemsa|\bpas\b|\bbiops"
    r"|[x×]\s?(?:4|10|20|40|60|100|200|400|600|1000)\b|\b(?:4|10|20|40|60|100|200|400|600|1000)\s?[x×]"
)
