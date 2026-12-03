"""Make a longer version of the nine-document sample case (same key facts, realistic extra text and distractors)."""
import os

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

ss = getSampleStyleSheet()
T = ParagraphStyle("t", parent=ss["Title"], fontSize=18, leading=22, alignment=0, spaceAfter=2)
N = ParagraphStyle("n", parent=ss["Normal"], fontSize=9, textColor=colors.HexColor("#8a4b08"), spaceAfter=14)
H = ParagraphStyle("h", parent=ss["Heading3"], fontSize=12, spaceBefore=10, spaceAfter=3)
B = ParagraphStyle("b", parent=ss["Normal"], fontSize=11, leading=15, spaceAfter=3)
L = ParagraphStyle("l", parent=B, leftIndent=14, firstLineIndent=-10)


def build(path, title, blocks):
    story = [Paragraph(title, T), Paragraph("SAMPLE DOCUMENT - FICTIONAL DATA FOR TESTING ONLY", N)]
    for kind, content in blocks:
        if kind == "h":
            story.append(Paragraph(content, H))
        elif kind == "p":
            story.append(Paragraph(content, B))
        elif kind == "l":
            for item in content:
                story.append(Paragraph("- " + item, L))
        elif kind == "table":
            t = Table(content, colWidths=[140, 140, 100])
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f7")),
                                   ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))
            story.append(t)
        story.append(Spacer(1, 4))
    SimpleDocTemplate(path, pagesize=letter, leftMargin=72, rightMargin=72, topMargin=64, bottomMargin=64, title=title).build(story)


docs = {
    "Patient_Demographics.pdf": ("Patient Demographics", [
        ("p", "Patient ID: P100245"), ("p", "Name: John Smith"), ("p", "DOB: 14-Apr-1965"), ("p", "Sex: Male"),
        ("p", "Insurance: Blue Cross Gold"), ("h", "Past Medical History"), ("l", ["Type 2 Diabetes", "Hypertension"])]),
    "Emergency_Department_Note.pdf": ("Emergency Department Note", [
        ("p", "Admission Date: 12-Jan-2026"), ("h", "Chief Complaint"), ("l", ["Severe abdominal pain", "Nausea", "Vomiting"]),
        ("h", "Physical Examination"), ("l", ["Right lower quadrant tenderness", "Rebound tenderness"]),
        ("h", "Clinical Impression"), ("l", ["Suspected acute appendicitis"])]),
    "Laboratory_Results.pdf": ("Laboratory Results", [
        ("table", [["Test", "Result", "Reference"], ["WBC", "18.5 x10^9/L", "High"], ["CRP", "145 mg/L", "High"], ["Blood Sugar", "240 mg/dL", "High"]])]),
    "CT_Scan_Report.pdf": ("CT Scan Report", [
        ("p", "CT Abdomen"), ("h", "Findings"),
        ("l", ["Dilated appendix measuring 12 mm", "Periappendiceal fat stranding", "Appendicolith present", "No perforation", "No abscess"]),
        ("h", "Impression"), ("p", "Acute uncomplicated appendicitis")]),
    "Operative_Report.pdf": ("Operative Report", [
        ("h", "Procedure"), ("p", "Laparoscopic Appendectomy"), ("h", "Findings"),
        ("l", ["Inflamed appendix", "No rupture", "No gangrene", "No perforation"])]),
    "Pathology_Report.pdf": ("Pathology Report", [
        ("h", "Final Diagnosis"), ("p", "Acute suppurative appendicitis"), ("p", "No perforation"), ("p", "Margins negative")]),
    "Discharge_Summary.pdf": ("Discharge Summary", [
        ("h", "Final Diagnosis"), ("p", "Acute appendicitis"), ("h", "Procedure"), ("p", "Laparoscopic appendectomy"),
        ("p", "Discharged on postoperative day two.")]),
    "ICD-10_Coding_Guidelines.pdf": ("ICD-10 Coding Guidelines", [
        ("h", "Coding Rules"), ("p", "Acute appendicitis"),
        ("l", ["K35.20 - Acute appendicitis with generalized peritonitis", "K35.30 - Acute appendicitis with localized peritonitis",
               "K35.80 - Unspecified acute appendicitis", "K35.890 - Other acute appendicitis"]),
        ("p", "If operative report confirms perforation, do not assign uncomplicated appendicitis."), ("p", "Pathology may refine diagnosis.")]),
    "Insurance_Policy.pdf": ("Insurance Policy", [
        ("p", "Laparoscopic appendectomy reimbursement requires:"), ("l", ["CT confirmation"]), ("p", "AND"), ("l", ["Operative note"]),
        ("p", "AND"), ("l", ["Final diagnosis consistent with submitted ICD code"])]),
}
OUT = "/mnt/user-data/outputs/kg-agent-update/sample_case_long"
os.makedirs(OUT, exist_ok=True)

POOL = {
 "conf": "CONFIDENTIAL: This document contains protected health information intended only for the care team named in the record. If you are not the intended recipient, please notify the sender and destroy all copies. Unauthorized use, copying, or disclosure is prohibited and may be subject to disciplinary and legal action under hospital policy and applicable regulations.",
 "admin": "Records are retained according to hospital policy and applicable regulations. Requests for copies of records must be made in writing to the Health Information Management department. Please allow ten business days for processing. Fees may apply for large requests, and identification is required before any record is released to a patient or representative.",
 "edu_app": "Patient education: Appendicitis is common in adolescents and young adults. In general, delayed treatment of appendicitis can lead to complications such as perforation, abscess formation, or peritonitis. Patients should return to the emergency department if pain worsens, fever develops, or vomiting persists. Most patients recover well after treatment.",
 "edu_code": "Coding education note: Diagnosis codes should reflect the highest level of specificity supported by the documentation. Unspecified codes are intended for use when the record does not contain enough information to assign a more specific code. Coders should avoid assigning codes based on assumptions, and should query the treating clinician when documentation is unclear or conflicting.",
 "claims": "Claims submitted after the filing deadline may be denied. Providers should retain supporting documentation, including imaging reports, operative notes, and discharge summaries, for audit purposes for at least seven years. Appeals must be filed within 180 days of the initial determination, and the appeal should include a copy of the original claim and any new supporting evidence.",
 "lap": "General information: laparoscopic surgery uses small incisions and a camera to view the abdominal cavity. Compared with open surgery it is typically associated with smaller scars and shorter recovery for many patients. The decision to convert to an open procedure is made by the surgeon if the anatomy cannot be safely visualised during the operation.",
 "lab": "Laboratory reference ranges can vary between laboratories and between populations. Results should always be interpreted together with the clinical picture. A single abnormal value does not by itself establish a diagnosis, and values may be affected by medications, hydration, and recent meals. Critical values are reported to the care team by telephone.",
 "diab": "Patients with diabetes should have their blood glucose monitored during hospital admission. Elevated glucose may be related to stress, infection, or medication changes. The care team may adjust insulin or other therapy according to hospital protocol, and a dietitian may be consulted for meal planning before discharge.",
 "nurse": "Nursing note template: vital signs recorded every four hours; pain assessed using a zero to ten scale; diet advanced as tolerated; ambulation encouraged; wound inspected daily for redness, swelling, or drainage. Any change in condition is reported to the physician on duty.",
 "path": "Specimen handling: tissue is fixed in formalin, processed, embedded in paraffin, sectioned, and stained with haematoxylin and eosin. A pathologist examines the slides under a microscope and issues a report, which may be amended if additional studies are performed. Turnaround time is typically two to three working days.",
 "img": "Imaging safety: CT examinations use ionising radiation. The benefit of a clinically indicated scan usually outweighs the small risk. Contrast agents may be used, and the patient is screened for allergies and kidney function beforehand. Images are stored in the picture archiving system for the retention period.",
 "dc": "Discharge instructions: keep the wound clean and dry; avoid heavy lifting for the period advised by the surgeon; take medicines as prescribed; contact the clinic if fever, increasing pain, redness, or discharge occurs. A follow-up appointment is arranged within two weeks of discharge.",
}
# (document file -> pool paragraphs, and whether the key content comes first or after a long preamble)
PLAN = {
 "Patient_Demographics.pdf": (["conf", "admin", "diab", "claims"], False),
 "Emergency_Department_Note.pdf": (["edu_app", "nurse", "conf", "lab"], True),
 "Laboratory_Results.pdf": (["lab", "conf", "diab", "admin"], False),
 "CT_Scan_Report.pdf": (["img", "edu_app", "conf", "path"], True),
 "Operative_Report.pdf": (["lap", "edu_app", "nurse", "conf"], True),
 "Pathology_Report.pdf": (["path", "edu_app", "conf", "admin"], False),
 "Discharge_Summary.pdf": (["dc", "edu_app", "diab", "nurse", "conf"], False),
 "ICD-10_Coding_Guidelines.pdf": (["edu_code", "admin", "claims", "edu_app", "conf"], True),
 "Insurance_Policy.pdf": (["claims", "admin", "edu_code", "conf"], False),
}
for name, (title, blocks) in docs.items():
    keys, preamble_first = PLAN[name]
    pool = [("p", POOL[k]) for k in keys]
    header = [("p", "Hospital: General Teaching Hospital. Record: P100245. Document: %s." % title)]
    if preamble_first:
        new = header + pool[:2] + [("h", "Record content")] + blocks + [("h", "Additional notes")] + pool[2:]
    else:
        new = header + [("h", "Record content")] + blocks + [("h", "Additional notes")] + pool
    build(os.path.join(OUT, name), title, new)
print(sorted(os.listdir(OUT)))
