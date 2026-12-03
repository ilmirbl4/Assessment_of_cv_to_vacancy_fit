-- Старый импорт записывал подписи источника вместо кодов, используемых фильтрами.
WITH employment_codes(label, code) AS (
    VALUES ('полная занятость', 'full'),
           ('частичная занятость', 'part'),
           ('временная работа', 'temporary'),
           ('сезонная работа', 'seasonal'),
           ('стажировка', 'internship'),
           ('дистанционная (удаленная) работа', 'remote')
), schedule_codes(label, code) AS (
    VALUES ('полный рабочий день', 'fullDay'),
           ('сменная работа', 'shift'),
           ('вахтовый метод', 'rotation'),
           ('неполный рабочий день/неполная рабочая неделя', 'partTime'),
           ('режим гибкого рабочего времени', 'flexible'),
           ('ненормированный рабочий день', 'irregular')
), source_values AS (
    SELECT v.id, coalesce(e.code, v.employment_code) AS employment_code,
           coalesce(s.code, v.schedule_code) AS schedule_code, v.experience_code,
           coalesce(v.experience_years, CASE jsonb_typeof(v.raw_payload #> '{requirement,experience}')
               WHEN 'number' THEN trunc((v.raw_payload #>> '{requirement,experience}')::numeric)
               WHEN 'string' THEN CASE WHEN exp.digits ~ '^[0-9]{1,5}$' THEN exp.digits::numeric END
           END) AS years
    FROM vacancy v
    CROSS JOIN LATERAL (
        SELECT substring(v.raw_payload #>> '{requirement,experience}' FROM '[0-9]+') AS digits
    ) exp
    LEFT JOIN employment_codes e ON e.label =
        btrim(regexp_replace(translate(coalesce(v.employment_code, v.raw_payload->>'employment'),
            'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯё', 'абвгдеежзийклмнопрстуфхцчшщъыьэюяе'), '[[:space:]]+', ' ', 'g'))
    LEFT JOIN schedule_codes s ON s.label =
        btrim(regexp_replace(translate(coalesce(v.schedule_code, v.raw_payload->>'schedule'),
            'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯё', 'абвгдеежзийклмнопрстуфхцчшщъыьэюяе'), '[[:space:]]+', ' ', 'g'))
), normalized AS (
    SELECT id, employment_code, schedule_code,
           CASE WHEN years BETWEEN 0 AND 32767 THEN years::smallint END AS experience_years,
           coalesce(experience_code, CASE
               WHEN years = 0 THEN 'noExperience'
               WHEN years BETWEEN 1 AND 2 THEN 'between1And3'
               WHEN years BETWEEN 3 AND 5 THEN 'between3And6'
               WHEN years BETWEEN 6 AND 32767 THEN 'moreThan6'
           END) AS experience_code
    FROM source_values
)
UPDATE vacancy v
SET employment_code = n.employment_code,
    schedule_code = n.schedule_code,
    experience_years = n.experience_years,
    experience_code = n.experience_code
FROM normalized n
WHERE v.id = n.id
  AND (v.employment_code, v.schedule_code, v.experience_years, v.experience_code)
      IS DISTINCT FROM (n.employment_code, n.schedule_code, n.experience_years, n.experience_code);
