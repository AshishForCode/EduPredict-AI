# EduPredict AI — Feature Dictionary (Cutoff Day 90)

Total documented model features: 36 (27 numeric, 9 categorical). All identifiers (id_student, id_assessment, id_site, code_presentation) and leakage fields (inal_result, date_unregistration) are excluded.

| feature | category | type | source_tables | temporal_rule | rationale |
| --- | --- | --- | --- | --- | --- |
| code_module | Course Context | categorical | studentInfo | Static at enrollment | Captures subject difficulty, grading structure, and assessment load differences across modules (AAA–GGG). |
| presentation_semester | Course Context | categorical | studentInfo (derived from code_presentation) | Static at enrollment | Captures February ('B') vs October ('J') intake differences without leaking cohort-year strings. |
| module_presentation_length | Course Context | numeric | courses | Static at enrollment | Planned duration of the course presentation in days. |
| gender | Demographics | categorical | studentInfo | Static at enrollment | Demographic context factor included for cohort fairness and baseline modeling. |
| region | Demographics | categorical | studentInfo | Static at enrollment | Geographic region during presentation; captures regional educational background variation. |
| highest_education | Academic Background | categorical | studentInfo | Static at enrollment | Entry qualification level strongly relates to academic preparedness. |
| imd_band | Demographics | categorical | studentInfo | Static at enrollment | Socioeconomic deprivation decile band (normalized formatting; missing handled via imputer). |
| age_band | Demographics | categorical | studentInfo | Static at enrollment | Age group (0-35, 35-55, 55<=) reflecting study maturity and external commitments. |
| disability | Demographics | categorical | studentInfo | Static at enrollment | Declared disability indicator useful for identifying support needs. |
| num_of_prev_attempts | Academic History | numeric | studentInfo | Static at enrollment | Prior attempts on the module; EDA showed pass/distinction drops sharply for repeat attempts. |
| studied_credits | Academic Workload | numeric | studentInfo | Static at enrollment | Total concurrent credit load indicating student academic workload. |
| date_registration | Registration | numeric | studentRegistration | Masked to NaN if > cutoff_day | Registration timing relative to course start; early vs last-minute enrollment signal. |
| registered_early_days | Registration | numeric | studentRegistration | Derived from pre-cutoff registration | Days registered ahead of Day 0 (0 if registered on/after Day 0). |
| is_late_registration | Registration | numeric | studentRegistration | Derived from pre-cutoff registration | Binary indicator (1 if registered on or after Day 0, else 0). |
| scheduled_assessments_by_cutoff | Assessment Participation | numeric | assessments | assessments.date <= cutoff_day | Number of module assessments due by the prediction cutoff (normalizes submission opportunity). |
| assessments_submitted_by_cutoff | Assessment Participation | numeric | studentAssessment | date_submitted <= cutoff_day | Count of assessments submitted on or before cutoff_day; non-submission is a primary withdrawal/fail signal. |
| assessment_completion_rate | Assessment Participation | numeric | studentAssessment + assessments | Submissions <= cutoff_day / scheduled <= cutoff_day | Ratio of completed early assessments to scheduled assessments due by cutoff_day. |
| mean_score_by_cutoff | Assessment Performance | numeric | studentAssessment | date_submitted <= cutoff_day | Average score across early assessments; directly measures early academic mastery. |
| min_score_by_cutoff | Assessment Performance | numeric | studentAssessment | date_submitted <= cutoff_day | Minimum early assessment score; captures early academic struggle. |
| max_score_by_cutoff | Assessment Performance | numeric | studentAssessment | date_submitted <= cutoff_day | Maximum early assessment score; distinguishes high-achieving potential. |
| has_submitted_assessment | Assessment Participation | numeric | studentAssessment | date_submitted <= cutoff_day | Binary indicator (1 if >=1 assessment submitted by cutoff_day, else 0). |
| mean_submission_delay_days | Assessment Participation | numeric | studentAssessment + assessments | date_submitted <= cutoff_day & assessments.date <= cutoff_day | Average (date_submitted - due_date); negative values indicate proactive early submission. |
| banked_assessments_count | Assessment Participation | numeric | studentAssessment | date_submitted <= cutoff_day | Count of credit-transferred (banked) assessments before cutoff_day. |
| vle_total_clicks | VLE Engagement | numeric | studentVle | studentVle.date <= cutoff_day | Cumulative VLE clicks up to cutoff_day; EDA shows stark separation across outcomes. |
| vle_active_days | VLE Engagement | numeric | studentVle | studentVle.date <= cutoff_day | Distinct active days in VLE up to cutoff_day; measures study consistency. |
| vle_avg_clicks_per_active_day | VLE Engagement | numeric | studentVle | studentVle.date <= cutoff_day | Engagement intensity per active study day. |
| vle_unique_sites_visited | VLE Engagement | numeric | studentVle | studentVle.date <= cutoff_day | Breadth of distinct learning resources accessed by cutoff_day. |
| vle_pre_start_clicks | VLE Engagement | numeric | studentVle | studentVle.date < 0 and <= cutoff_day | Pre-semester onboarding clicks before Day 0. |
| vle_last_active_day | VLE Engagement | numeric | studentVle | studentVle.date <= cutoff_day | Most recent active VLE day up to cutoff_day (recency of engagement). |
| vle_days_since_last_activity | VLE Engagement | numeric | studentVle | cutoff_day - max(date <= cutoff_day) | Inactivity gap before cutoff_day; rising inactivity precedes disengagement. |
| has_vle_activity | VLE Engagement | numeric | studentVle | studentVle.date <= cutoff_day | Binary indicator (1 if any VLE click recorded by cutoff_day, else 0). |
| vle_clicks_oucontent | VLE Engagement | numeric | studentVle + vle | studentVle.date <= cutoff_day | Clicks on core course content materials ('oucontent') by cutoff_day. |
| vle_clicks_forumng | VLE Engagement | numeric | studentVle + vle | studentVle.date <= cutoff_day | Clicks on course discussion forums ('forumng') by cutoff_day. |
| vle_clicks_quiz | VLE Engagement | numeric | studentVle + vle | studentVle.date <= cutoff_day | Clicks on formative/practice quizzes ('quiz') by cutoff_day. |
| vle_clicks_homepage | VLE Engagement | numeric | studentVle + vle | studentVle.date <= cutoff_day | Clicks on module homepage ('homepage') by cutoff_day. |
| vle_clicks_subpage | VLE Engagement | numeric | studentVle + vle | studentVle.date <= cutoff_day | Clicks on module subpages ('subpage') by cutoff_day. |
