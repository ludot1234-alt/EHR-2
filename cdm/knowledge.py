"""Clinical knowledge used by the generator, extractor and explainer: disease profiles, lab ranges, guidelines."""

SYMPTOMS = ["fever", "cough", "shortness of breath", "chest pain", "fatigue", "headache", "nausea", "vomiting",
            "diarrhea", "abdominal pain", "increased thirst", "frequent urination", "blurred vision", "dizziness",
            "weight loss", "leg swelling", "painful urination", "palpitations", "sore throat", "joint pain"]

# Abbreviations that appear in free-text notes. The extractor maps them back to canonical names.
SYNONYMS = {"SOB": "shortness of breath", "dyspnea": "shortness of breath", "breathlessness": "shortness of breath",
            "CP": "chest pain", "chest tightness": "chest pain", "tiredness": "fatigue", "polydipsia": "increased thirst",
            "polyuria": "frequent urination", "dysuria": "painful urination", "pedal edema": "leg swelling",
            "abdo pain": "abdominal pain", "loose stools": "diarrhea", "throwing up": "vomiting", "giddiness": "dizziness"}

# lab: (low limit, high limit, unit, normal mean)
LABS = {"CRP": (None, 10, "mg/L", 4), "WBC": (4, 11, "10^9/L", 7.5), "Glucose": (None, 126, "mg/dL", 95),
        "HbA1c": (None, 6.5, "%", 5.4), "Troponin": (None, 0.04, "ng/mL", 0.01), "Hemoglobin": (12, None, "g/dL", 14),
        "BNP": (None, 100, "pg/mL", 40), "D-dimer": (None, 0.5, "mg/L", 0.3), "Creatinine": (None, 1.3, "mg/dL", 0.9)}

def lab_flag(name, value):
    lo, hi, _, _ = LABS[name]
    if hi is not None and value > hi: return "high"
    if lo is not None and value < lo: return "low"
    return "normal"

GUIDELINES = {
    "CAP-ICMR": ("ICMR community-acquired pneumonia guideline", "Assess severity with CURB-65. Chest X-ray confirms consolidation. Start empirical beta-lactam therapy; give oxygen if SpO2 is below 92%."),
    "WHO-FLU": ("WHO influenza clinical guidance", "Most cases need supportive care. Consider antivirals early in high-risk patients. Rule out pneumonia if SpO2 is low or the chest is abnormal."),
    "ADA-T2D": ("ADA standards of care in diabetes", "Diagnose with fasting glucose of 126 mg/dL or more or HbA1c of 6.5% or more. First-line therapy is metformin with lifestyle change."),
    "ACC-AHA-CP": ("ACC/AHA chest pain guideline", "Obtain ECG and serial troponin. A raised or rising troponin supports acute coronary syndrome. Give aspirin and consider early revascularisation."),
    "ISH-HTN": ("ISH hypertension guideline", "Severe hypertension with symptoms needs prompt controlled BP reduction. Check for end-organ damage: creatinine, fundoscopy, neurology."),
    "WHO-DIARR": ("WHO diarrhoeal disease guidance", "Oral rehydration is the mainstay. Antiemetics may be used. Exclude surgical abdomen when pain is localised."),
    "WHO-ANAEMIA": ("WHO anaemia guideline", "Confirm with haemoglobin and ferritin. Start oral iron and look for the source of blood loss or poor intake."),
    "ESC-PE": ("ESC pulmonary embolism guideline", "Use clinical probability with D-dimer. A raised D-dimer needs CT pulmonary angiography. Start anticoagulation when probability is high."),
    "ESC-HF": ("ESC heart failure guideline", "A raised BNP with congestion supports heart failure. Treat with diuretics and ACE inhibitor; confirm with echocardiography."),
    "IDSA-UTI": ("IDSA urinary tract infection guideline", "Dysuria and frequency with positive urinalysis support UTI. Treat with a short course of nitrofurantoin if no systemic illness."),
    "WSES-APP": ("WSES appendicitis guideline", "Localised right iliac fossa pain with raised inflammatory markers suggests appendicitis. Image if uncertain; appendectomy is standard treatment."),
}

# symptoms: probability; labs: (mean, sd); vitals: (mean, sd); differential: (diagnosis, reason it was ruled out)
DISEASES = {
 "Pneumonia": dict(icd="J18.9", spec="Pulmonology", guideline="CAP-ICMR", age=(62, 15), days=(7, 2),
   symptoms={"fever": .9, "cough": .9, "shortness of breath": .6, "chest pain": .35, "fatigue": .5},
   labs={"CRP": (120, 40), "WBC": (15, 3)}, vitals={"temp": (38.5, .5), "hr": (100, 12), "sbp": (125, 15), "spo2": (92, 3)},
   treatments=["Amoxicillin-clavulanate", "Oxygen therapy"],
   differential=[("Influenza", "consolidation on chest X-ray and markedly raised CRP"), ("Acute coronary syndrome", "pain was pleuritic and troponin was normal"), ("Pulmonary embolism", "D-dimer was normal")]),
 "Influenza": dict(icd="J11.1", spec="Medicine", guideline="WHO-FLU", age=(32, 14), days=(5, 1.5),
   symptoms={"fever": .9, "cough": .7, "sore throat": .6, "headache": .6, "fatigue": .7, "joint pain": .5},
   labs={"CRP": (30, 15), "WBC": (6.5, 1.5)}, vitals={"temp": (38.6, .5), "hr": (90, 10), "sbp": (120, 12), "spo2": (97, 1)},
   treatments=["Supportive care", "Oseltamivir"],
   differential=[("Pneumonia", "clear chest X-ray and normal oxygen saturation"), ("Gastroenteritis", "no vomiting or diarrhoea")]),
 "Type 2 diabetes": dict(icd="E11.9", spec="Endocrinology", guideline="ADA-T2D", age=(54, 11), days=(120, 40),
   symptoms={"increased thirst": .85, "frequent urination": .85, "blurred vision": .5, "fatigue": .6, "weight loss": .35},
   labs={"Glucose": (240, 50), "HbA1c": (9, 1.2)}, vitals={"temp": (36.8, .3), "hr": (82, 9), "sbp": (135, 14), "spo2": (98, 1)},
   treatments=["Metformin", "Dietary counselling"],
   differential=[("Urinary tract infection", "urinalysis negative for infection"), ("Type 1 diabetes", "older age with gradual onset and no ketosis")]),
 "Acute coronary syndrome": dict(icd="I24.9", spec="Cardiology", guideline="ACC-AHA-CP", age=(63, 10), days=(5, 2),
   symptoms={"chest pain": .9, "shortness of breath": .6, "nausea": .5, "dizziness": .35, "fatigue": .4, "palpitations": .3},
   labs={"Troponin": (.8, .5), "BNP": (130, 60)}, vitals={"temp": (36.9, .3), "hr": (96, 14), "sbp": (150, 20), "spo2": (95, 2)},
   treatments=["Aspirin", "Clopidogrel", "Atorvastatin"],
   differential=[("Pulmonary embolism", "D-dimer was normal and CT angiogram was clear"), ("Pneumonia", "no fever and a clear chest X-ray"), ("Gastro-oesophageal reflux", "pain was exertional and troponin was raised")]),
 "Hypertensive crisis": dict(icd="I16.9", spec="Medicine", guideline="ISH-HTN", age=(60, 11), days=(3, 1),
   symptoms={"headache": .8, "dizziness": .6, "blurred vision": .5, "nausea": .3, "chest pain": .2},
   labs={"Creatinine": (1.5, .3)}, vitals={"temp": (36.8, .3), "hr": (86, 10), "sbp": (195, 15), "spo2": (97, 1)},
   treatments=["Labetalol", "Amlodipine"],
   differential=[("Stroke", "neurological examination and CT were normal"), ("Acute coronary syndrome", "troponin was normal")]),
 "Gastroenteritis": dict(icd="A09", spec="Medicine", guideline="WHO-DIARR", age=(30, 14), days=(3, 1),
   symptoms={"nausea": .8, "vomiting": .7, "diarrhea": .8, "abdominal pain": .6, "fever": .4},
   labs={"WBC": (11, 2), "CRP": (15, 8)}, vitals={"temp": (37.9, .5), "hr": (94, 10), "sbp": (112, 12), "spo2": (98, 1)},
   treatments=["Oral rehydration", "Ondansetron"],
   differential=[("Appendicitis", "tenderness was diffuse without guarding and pain was not localised")]),
 "Iron-deficiency anaemia": dict(icd="D50.9", spec="Haematology", guideline="WHO-ANAEMIA", age=(36, 14), days=(30, 10),
   symptoms={"fatigue": .9, "dizziness": .6, "shortness of breath": .5, "headache": .35, "palpitations": .35},
   labs={"Hemoglobin": (8.5, 1.2)}, vitals={"temp": (36.7, .3), "hr": (96, 10), "sbp": (108, 10), "spo2": (98, 1)},
   treatments=["Oral iron", "Dietary advice"],
   differential=[("Heart failure", "BNP and echocardiogram were normal"), ("Type 2 diabetes", "glucose was normal")]),
 "Pulmonary embolism": dict(icd="I26.9", spec="Pulmonology", guideline="ESC-PE", age=(55, 16), days=(5, 2),
   symptoms={"shortness of breath": .9, "chest pain": .7, "leg swelling": .45, "palpitations": .4, "cough": .3},
   labs={"D-dimer": (2.5, 1), "Troponin": (.05, .03)}, vitals={"temp": (37.0, .3), "hr": (108, 12), "sbp": (122, 14), "spo2": (91, 3)},
   treatments=["Heparin", "Warfarin"],
   differential=[("Acute coronary syndrome", "troponin was normal and pain was pleuritic with leg swelling"), ("Pneumonia", "patient was afebrile with normal CRP")]),
 "Heart failure": dict(icd="I50.9", spec="Cardiology", guideline="ESC-HF", age=(71, 9), days=(10, 4),
   symptoms={"shortness of breath": .9, "leg swelling": .8, "fatigue": .7, "cough": .4, "dizziness": .25},
   labs={"BNP": (850, 300), "Creatinine": (1.4, .3)}, vitals={"temp": (36.8, .3), "hr": (88, 12), "sbp": (118, 18), "spo2": (93, 2)},
   treatments=["Furosemide", "ACE inhibitor"],
   differential=[("Pneumonia", "patient was afebrile with bilateral oedema and raised BNP"), ("Iron-deficiency anaemia", "haemoglobin was normal")]),
 "Urinary tract infection": dict(icd="N39.0", spec="Medicine", guideline="IDSA-UTI", age=(45, 18), days=(5, 1.5),
   symptoms={"painful urination": .9, "frequent urination": .7, "fever": .4, "abdominal pain": .4, "nausea": .2},
   labs={"WBC": (12, 2), "CRP": (35, 20)}, vitals={"temp": (37.8, .5), "hr": (88, 10), "sbp": (118, 12), "spo2": (98, 1)},
   treatments=["Nitrofurantoin"],
   differential=[("Type 2 diabetes", "glucose was normal"), ("Appendicitis", "pain was suprapubic and urinalysis was positive")]),
 "Appendicitis": dict(icd="K35.8", spec="Surgery", guideline="WSES-APP", age=(28, 12), days=(4, 1),
   symptoms={"abdominal pain": .95, "nausea": .7, "vomiting": .5, "fever": .6},
   labs={"WBC": (15, 2.5), "CRP": (60, 25)}, vitals={"temp": (38.1, .5), "hr": (98, 10), "sbp": (118, 12), "spo2": (98, 1)},
   treatments=["Appendectomy", "IV antibiotics"],
   differential=[("Gastroenteritis", "localised right iliac fossa tenderness and no diarrhoea")]),
}

# Common disease pathways, so that earlier events genuinely change what the later encounter means.
TRAJECTORIES = [
 (["Type 2 diabetes", "Hypertensive crisis", "Acute coronary syndrome"], 6), (["Type 2 diabetes", "Urinary tract infection"], 4),
 (["Iron-deficiency anaemia", "Heart failure"], 4), (["Hypertensive crisis", "Heart failure"], 4),
 (["Influenza", "Pneumonia"], 5), (["Acute coronary syndrome", "Heart failure"], 4),
 (["Type 2 diabetes", "Acute coronary syndrome"], 4), (["Pulmonary embolism"], 6), (["Appendicitis"], 5),
 (["Gastroenteritis"], 6), (["Pneumonia"], 6), (["Influenza"], 6), (["Iron-deficiency anaemia"], 5),
 (["Urinary tract infection"], 5), (["Hypertensive crisis"], 4), (["Acute coronary syndrome"], 5), (["Heart failure"], 3),
]
