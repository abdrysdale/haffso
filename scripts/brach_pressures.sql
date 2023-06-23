CREATE VIEW IF NOT EXISTS brachial (pid, systolic, diastolic)
AS
SELECT cs.patient_id, MAX(cs.pressure), MIN(cs.pressure)
FROM continuous_solution cs
GROUP BY cs.patient_id
HAVING cs.pressure > 0 AND cs.x_index == 35;

CREATE VIEW IF NOT EXISTS systolic_brachial (pid, prescribed, actual)
AS
SELECT b.pid, gf.brachial_sys_pressure, b.systolic
FROM brachial b, global_features gf 
WHERE b.pid == gf.id;
