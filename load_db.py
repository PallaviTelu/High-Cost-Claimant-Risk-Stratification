import pandas as pd
import sqlite3
import os

DATA_DIR = "data/synthea_csv"
DB_PATH = "claims.db"

if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

conn = sqlite3.connect(DB_PATH)

tables = {
    "patients": "patients.csv",
    "encounters": "encounters.csv",
    "conditions": "conditions.csv",
    "claims": "claims.csv",
    "claims_transactions": "claims_transactions.csv",
    "payers": "payers.csv",
    "payer_transitions": "payer_transitions.csv",
    "procedures": "procedures.csv",
    "medications": "medications.csv",
}

for table_name, filename in tables.items():
    path = os.path.join(DATA_DIR, filename)
    print(f"Loading {filename} -> {table_name}")
    df = pd.read_csv(path, low_memory=False)
    df.to_sql(table_name, conn, if_exists="replace", index=False)
    print(f"  {len(df):,} rows, {len(df.columns)} columns")

# Basic indexes for join performance
conn.execute("CREATE INDEX idx_encounters_patient ON encounters(PATIENT)")
conn.execute("CREATE INDEX idx_conditions_patient ON conditions(PATIENT)")
conn.execute("CREATE INDEX idx_claims_patient ON claims(PATIENTID)")
conn.execute("CREATE INDEX idx_claimstx_claim ON claims_transactions(CLAIMID)")
conn.execute("CREATE INDEX idx_payertrans_patient ON payer_transitions(PATIENT)")
conn.commit()
conn.close()
print("\nDatabase built at claims.db")
