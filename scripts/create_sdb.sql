CREATE TABLE IF NOT EXISTS global_features (
id INTEGER PRIMARY KEY,
youngs_modulus REAL,
heart_rate REAL,
length_scale REAL,
brachial_sys_pressure REAL,
pulse_duration REAL,
pulse_delay REAL,
fourier_transform_length REAL
);

CREATE TABLE IF NOT EXISTS pulse_coefficients (
coefficient INTEGER,
patient_id INTEGER,
value REAL,

FOREIGN KEY (patient_id)
	REFERENCES global_features(id),
PRIMARY KEY (coefficient, patient_id)

);

CREATE TABLE IF NOT EXISTS vessel_info (
id INTEGER PRIMARY KEY,
name TEXT,
length REAL,
daughter_1 INTEGER,
daughter_2 INTEGER,
daughter_3 INTEGER
);

CREATE TABLE IF NOT EXISTS vessel_features (
patient_id INTEGER,
vessel_id INTEGER,
radius_init REAL,
radius_fin REAL,
windkessel_R REAL,
windkessel_C REAL,

FOREIGN KEY (patient_id)
	REFERENCES global_features(id),
FOREIGN KEY (vessel_id)
	REFERENCES vessel_info(id),
PRIMARY KEY (patient_id, vessel_id)

);

CREATE TABLE IF NOT EXISTS pressure_index (
patient_id INTEGER,
vessel_id INTEGER,
pde FLOAT,
FOREIGN KEY (patient_id)
	REFERENCES global_features(id),
FOREIGN KEY (vessel_id)
	REFERENCES vessel_features(vessel_id),
PRIMARY KEY (patient_id, vessel_id)
);

CREATE TABLE IF NOT EXISTS continuous_solution (
patient_id INTEGER,
vessel_id INTEGER,
x_index INTEGER,
t_index INTEGER,
x_val REAL,
t_val REAL,
pressure REAL,
FOREIGN KEY (patient_id)
	REFERENCES global_features(id),
FOREIGN KEY (vessel_id)
	REFERENCES vessel_features(vessel_id),
PRIMARY KEY (patient_id, vessel_id, x_index, t_index)
);
