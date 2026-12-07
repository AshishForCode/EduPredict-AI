# EduPredict AI — OULAD Exploratory Data Analysis (EDA) Summary

**Dataset:** Open University Learning Analytics Dataset (OULAD)  
**Scope:** `32,593` student module-presentation enrollments across `28,785` unique students, `7` modules (`22` module-presentations), `173,912` assessment submissions (`173,739` scored), and `10,655,280` VLE clickstream records (`39,605,050`+ total clicks across activity types).

> **Methodological Notes:**
> - All counts, percentages, and statistics below are derived directly from unmodified raw CSV files in `data/raw/`.
> - Statistical associations observed in EDA do **not** imply causation.
> - Relational identifiers (`id_student`, `id_assessment`, `id_site`) are used solely for table joins and excluded from predictive features.
> - `date_unregistration` and end-of-presentation aggregates occur after early-term prediction checkpoints and are excluded/windowed in predictive modeling to prevent target leakage.

## Key Empirical Findings

1. **Student Demographics (`n = 32,593` enrollments):**
   - **Gender:** `54.84%` Male (`17,875`), `45.16%` Female (`14,718`).
   - **Age Band:** `70.40%` aged `0-35` (`22,944`), `28.94%` aged `35-55` (`9,433`), and `0.66%` aged `55<=` (`216`).
   - **Prior Education:** `43.09%` A Level or Equivalent (`14,045`), `40.37%` Lower Than A Level (`13,158`), `14.51%` HE Qualification (`4,730`), `1.06%` No Formal quals (`347`), `0.96%` Post Graduate Qualification (`313`).
   - **Disability & Deprivation:** `9.71%` declared disability (`3,164`); `imd_band` spans `0-10%` through `90-100%` (with `10-20` formatted without `%` in raw OULAD and `1,111` / `3.41%` missing).
2. **Final Academic Results (`n = 32,593` enrollments):**
   - **Pass:** `12,361` (`37.93%`)
   - **Withdrawn:** `10,156` (`31.16%`)
   - **Fail:** `7,052` (`21.64%`)
   - **Distinction:** `3,024` (`9.28%`)
   - Combined non-success (`Fail` + `Withdrawn`) represents `52.80%` (`17,208` enrollments), highlighting significant early-warning opportunity.
3. **Course & Presentation Distribution (`22` presentations):**
   - Largest modules: `BBB` (`7,909`, `24.27%`), `FFF` (`7,762`, `23.81%`), `DDD` (`6,272`, `19.24%`); smallest: `AAA` (`748`, `2.29%`).
   - Enrollments grew across presentations from `2013B` (`4,684`, `14.37%`) and `2013J` (`8,845`, `27.14%`) to `2014B` (`7,804`, `23.94%`) and `2014J` (`11,260`, `34.55%`).
4. **Registration & Unregistration Patterns:**
   - Valid `date_registration` (`n = 32,548`; `45` missing): median `-57.0` days, mean `-69.41` days (range `-322` to `+167`). `32,312` enrolled before course start (day 0), while `236` registered on/after day 0.
   - Valid `date_unregistration` (`n = 10,072`; `22,521` missing/completed): median `+27.0` days, mean `+49.76` days (range `-365` to `+444`), with `2,678` unregistering before day 0.
5. **Assessment Scores (`n = 173,739` scored of `173,912` submissions):**
   - Overall mean `75.80` (median `80.0`, SD `18.80`); `4.36%` scored below `40`.
   - By type: `CMA` (`n = 70,527`, mean `81.03`, `<40`: `2.46%`), `TMA` (`n = 98,253`, mean `72.56`, `<40`: `5.37%`), `Exam` (`n = 4,959`, mean `65.57`, `<40`: `11.43%`).
6. **Assessment Participation (`n = 32,593` enrollments):**
   - `6,750` enrollments (`20.71%`) recorded `0` assessment submissions.
   - `TMA` accounted for `98,426` submissions (`1,338` banked), `CMA` for `70,527` (`571` banked), and `Exam` for `4,959` (`0` banked).
7. **VLE Online Engagement:**
   - Top activity types by total clicks: `oucontent` (`11,206,803`, `28.30%`), `forumng` (`7,973,390`, `20.13%`), `quiz` (`6,981,240`, `17.63%`), `homepage` (`6,949,064`, `17.55%`), `subpage` (`3,411,582`, `8.61%`).
   - Across outcomes (`n = 32,593`): Distinction students show median `1,896.0` clicks (`103.0` active days, `0` zero-click enrollments); Pass shows median `1,343.0` clicks (`78.0` active days); Fail drops to median `317.0` clicks (`22.0` active days, `374` zero-click); Withdrawn shows median `89.0` clicks (`7.0` active days, `2,988` zero-click).
8. **Previous Attempts vs Outcomes (`n = 32,593`):**
   - `0` prior attempts (`n = 28,421`): `49.27%` Pass/Distinction (`39.22%` Pass + `10.05%` Distinction).
   - `1` prior attempt (`n = 3,299`): `34.55%` Pass/Distinction (`30.22%` + `4.33%`).
   - `2` prior attempts (`n = 675`): `28.45%` Pass/Distinction (`25.19%` + `3.26%`).
   - `3+` prior attempts (`n = 198`): `24.24%` Pass/Distinction (`23.23%` + `1.01%`), with `75.75%` Fail/Withdrawn.
9. **Assessment Performance vs Outcomes & Non-ID Correlations:**
   - Among scored enrollments: Distinction (`n = 3,024`) averages `88.49` (`8.71` submissions), Pass (`n = 12,358`) averages `76.18` (`8.58` submissions), Fail (`n = 5,765`) averages `64.23` (`4.04` submissions), Withdrawn (`n = 4,673`) averages `64.11` (`1.29` submissions).
   - Complete-case non-ID correlation matrix (`n = 25,816`): strongest positive associations appear between `total_clicks` and `active_days` (`r = 0.815`), `assessments_submitted` and `active_days` (`r = 0.497`), `assessments_submitted` and `total_clicks` (`r = 0.448`), and `mean_score` with `active_days` (`r = 0.342`) and `assessments_submitted` (`r = 0.330`).
10. **Missing Value Patterns:**
    - `vle.week_to` and `vle.week_from`: `5,243 / 6,364` (`82.39%`) missing.
    - `studentRegistration.date_unregistration`: `22,521 / 32,593` (`69.10%`) missing (structurally missing for students who did not withdraw).
    - `assessments.date`: `11 / 206` (`5.34%`) missing (primarily unscheduled final exams).
    - `studentInfo.imd_band`: `1,111 / 32,593` (`3.41%`) missing (`"?"`).
    - `studentRegistration.date_registration`: `45 / 32,593` (`0.14%`) missing.
    - `studentAssessment.score`: `173 / 173,912` (`0.10%`) missing.
