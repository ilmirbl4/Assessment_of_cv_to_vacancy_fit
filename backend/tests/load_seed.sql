-- Add 99,987 synthetic rows to the 13 active browser-fixture vacancies.
-- Eight salary groups, two regions and varying publication dates. Synthetic vectors retain unit scale.
WITH base AS (SELECT * FROM vacancy WHERE source_id='v011'),
populated AS (
    INSERT INTO vacancy (
        source_id,company_id,region_code,category_id,employment_code,schedule_code,experience_code,title,
        requirements,salary_min,salary_max,vacancy_url,published_at,source_modified_at,first_seen_at,last_seen_at,
        updated_at,content_hash,raw_payload,model_version
    )
    SELECT 'load-'||n,b.company_id,CASE WHEN n%2=0 THEN b.region_code ELSE '1600000000000' END,
           b.category_id,b.employment_code,b.schedule_code,b.experience_code,'Нагрузка '||n,
           b.requirements,60000+10000*(n%8),70000+10000*(n%8),'https://trudvsem.ru/vacancy/card/1234567890123/load-'||n,
           b.published_at - n%365,b.source_modified_at,b.first_seen_at,b.last_seen_at,b.updated_at,
           sha256(convert_to('load-'||n,'UTF8')), '{}'::jsonb,b.model_version
      FROM base b CROSS JOIN generate_series(1,99987) n
    RETURNING id,content_hash
),
encoded AS (
    INSERT INTO vacancy_embedding(vacancy_id,model_id,dim,embedding,content_hash)
    SELECT p.id,e.model_id,e.dim,e.embedding,p.content_hash
      FROM populated p CROSS JOIN vacancy_embedding e JOIN base b ON e.vacancy_id=b.id
)
INSERT INTO vacancy_requirement(vacancy_id,requirement_type,extractor_model_id,text,source_field,span_start,span_end)
SELECT p.id,r.requirement_type,r.extractor_model_id,r.text,r.source_field,r.span_start,r.span_end
  FROM populated p CROSS JOIN vacancy_requirement r JOIN base b ON r.vacancy_id=b.id;
ANALYZE vacancy;
ANALYZE vacancy_embedding;
