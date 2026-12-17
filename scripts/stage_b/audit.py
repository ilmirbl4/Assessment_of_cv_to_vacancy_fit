"""Small input and provenance checks. Never unpickle prediction files."""

from collections import Counter

from data_b import dump, local, rows, sha, split
from gate import norm

a = rows("train")
original = {r["sample_id"]: r for r in a}
s = split()
assert set(s) == set(original) and len(a) == 5823
c = rows("views/ce3/train")
assert {r["sample_id"] for r in c} == {r["sample_id"] for r in a if r["label"] != "NOT_ASSESSABLE"}
for r in c:
    for key in ["requirement_text", "chunk_text", "requirement_type", "label"]:
        assert r[key] == original[r["sample_id"]][key]
pilot = local("chunk/coverage_pilot")
pilot_ids = {r["resume_id"] for r in pilot}
pilot_txt = {r["resume_text"] for r in local("chunk/pilot_resumes")}
vac = {r["doc_id"]: r for r in local("chunk/vacancy_requirements")}
assert all(vac[r["doc_id"]]["vacancy_id"] == r["vacancy_id"] for r in pilot)
full = rows("validation_resume_coverage")
sets = {
    part: {norm(r["requirement_text"]) for r in a if s[r["sample_id"]] == part} for part in set(s.values())
}
train_keys = sets["fit"]
dev_keys = sets["dev_group"] - train_keys
cal_keys = sets["calibration_group"] - train_keys - dev_keys
samples = {
    k: sorted(sha(t.encode()) for t in values)
    for k, values in [("fit", train_keys), ("dev", dev_keys), ("calibration", cal_keys)]
}
assert not (train_keys & cal_keys or train_keys & dev_keys or dev_keys & cal_keys)
dump("gate_groups.json", samples)
data = {
    "train": len(a),
    "unique_ids": len(s),
    "ce3": len(c),
    "ce3_matches": True,
    "red_resumes": len(pilot_ids),
    "red_vs_ce": Counter(s[r["sample_id"]] for r in a if r["resume_id"] in pilot_ids),
    "red_vs_full_id": len(pilot_ids & {r["resume_id"] for r in full}),
    "red_vs_full_text": len(pilot_txt & {r["chunk_text"] for r in full}),
    "full_unique_resumes": len({r["resume_id"] for r in full}),
    "full_rows": len(full),
    "pilot_documents": len(vac),
    "gate_groups": {k: len(v) for k, v in samples.items()},
    "train_cal_intersection": len(train_keys & cal_keys),
}
dump("audit.json", data)
print(data)
