-- ============================================================
-- Patient-Year Claims Feature Panel
-- Builds one row per patient per enrolled year, with utilization
-- and cost features, plus a next-year high-cost-claimant label.
-- ============================================================

DROP TABLE IF EXISTS patient_year_panel;

CREATE TABLE patient_year_panel AS

WITH years AS (
    -- generate a small calendar spine so we can attach each patient
    -- to every year they had at least one encounter
    SELECT DISTINCT CAST(substr(START, 1, 4) AS INTEGER) AS year
    FROM encounters
),

patient_years AS (
    -- every (patient, year) pair where the patient had >=1 encounter
    SELECT DISTINCT
        e.PATIENT AS patient_id,
        CAST(substr(e.START, 1, 4) AS INTEGER) AS year
    FROM encounters e
),

encounter_year_agg AS (
    -- utilization + cost rolled up to patient-year
    SELECT
        PATIENT AS patient_id,
        CAST(substr(START, 1, 4) AS INTEGER) AS year,
        COUNT(*) AS total_encounters,
        SUM(CASE WHEN ENCOUNTERCLASS = 'inpatient' THEN 1 ELSE 0 END) AS inpatient_encounters,
        SUM(CASE WHEN ENCOUNTERCLASS = 'emergency' THEN 1 ELSE 0 END) AS emergency_encounters,
        SUM(CASE WHEN ENCOUNTERCLASS = 'ambulatory' THEN 1 ELSE 0 END) AS ambulatory_encounters,
        SUM(TOTAL_CLAIM_COST) AS total_claim_cost,
        SUM(PAYER_COVERAGE) AS total_payer_coverage,
        SUM(TOTAL_CLAIM_COST - PAYER_COVERAGE) AS total_patient_responsibility
    FROM encounters
    GROUP BY PATIENT, CAST(substr(START, 1, 4) AS INTEGER)
),

condition_year_agg AS (
    -- chronic-condition style flag: any condition ACTIVE during that calendar year
    -- (started on/before year end, and stopped on/after year start OR still open)
    SELECT
        py.patient_id,
        py.year,
        COUNT(DISTINCT c.CODE) AS active_condition_count
    FROM patient_years py
    LEFT JOIN conditions c
        ON c.PATIENT = py.patient_id
        AND date(c.START) <= date(py.year || '-12-31')
        AND (c.STOP IS NULL OR c.STOP = '' OR date(c.STOP) >= date(py.year || '-01-01'))
    GROUP BY py.patient_id, py.year
),

rx_year_agg AS (
    SELECT
        PATIENT AS patient_id,
        CAST(substr(START, 1, 4) AS INTEGER) AS year,
        COUNT(*) AS medication_count
    FROM medications
    GROUP BY PATIENT, CAST(substr(START, 1, 4) AS INTEGER)
),

payer_year_agg AS (
    -- flag whether patient had any commercial (non-Medicare/Medicaid) coverage that year
    SELECT
        pt.PATIENT AS patient_id,
        CAST(substr(pt.START_DATE, 1, 4) AS INTEGER) AS year,
        MAX(CASE WHEN p.NAME NOT IN ('Medicare', 'Medicaid', 'Dual Eligible', 'NO_INSURANCE') THEN 1 ELSE 0 END) AS has_commercial_payer
    FROM payer_transitions pt
    JOIN payers p ON p.Id = pt.PAYER
    GROUP BY pt.PATIENT, CAST(substr(pt.START_DATE, 1, 4) AS INTEGER)
),

base_panel AS (
    SELECT
        py.patient_id,
        py.year,
        pt.BIRTHDATE,
        pt.GENDER,
        pt.RACE,
        pt.INCOME,
        (py.year - CAST(substr(pt.BIRTHDATE, 1, 4) AS INTEGER)) AS age_in_year,
        COALESCE(eya.total_encounters, 0) AS total_encounters,
        COALESCE(eya.inpatient_encounters, 0) AS inpatient_encounters,
        COALESCE(eya.emergency_encounters, 0) AS emergency_encounters,
        COALESCE(eya.ambulatory_encounters, 0) AS ambulatory_encounters,
        COALESCE(eya.total_claim_cost, 0) AS total_claim_cost,
        COALESCE(eya.total_payer_coverage, 0) AS total_payer_coverage,
        COALESCE(eya.total_patient_responsibility, 0) AS total_patient_responsibility,
        COALESCE(cya.active_condition_count, 0) AS active_condition_count,
        COALESCE(rxa.medication_count, 0) AS medication_count,
        COALESCE(pya.has_commercial_payer, 0) AS has_commercial_payer
    FROM patient_years py
    JOIN patients pt ON pt.Id = py.patient_id
    LEFT JOIN encounter_year_agg eya ON eya.patient_id = py.patient_id AND eya.year = py.year
    LEFT JOIN condition_year_agg cya ON cya.patient_id = py.patient_id AND cya.year = py.year
    LEFT JOIN rx_year_agg rxa ON rxa.patient_id = py.patient_id AND rxa.year = py.year
    LEFT JOIN payer_year_agg pya ON pya.patient_id = py.patient_id AND pya.year = py.year
),

with_lags AS (
    SELECT
        *,
        LAG(total_claim_cost) OVER (PARTITION BY patient_id ORDER BY year) AS prior_year_cost,
        LAG(inpatient_encounters) OVER (PARTITION BY patient_id ORDER BY year) AS prior_year_inpatient,
        LAG(emergency_encounters) OVER (PARTITION BY patient_id ORDER BY year) AS prior_year_emergency,
        LAG(active_condition_count) OVER (PARTITION BY patient_id ORDER BY year) AS prior_year_conditions,
        LEAD(total_claim_cost) OVER (PARTITION BY patient_id ORDER BY year) AS next_year_cost
    FROM base_panel
)

SELECT * FROM with_lags
WHERE next_year_cost IS NOT NULL;  -- only keep rows where we can compute a forward-looking label
