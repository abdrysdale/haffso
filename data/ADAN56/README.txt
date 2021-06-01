A benchmark study of numerical schemes for one-dimensional arterial blood flow modelling
"Etienne Boileau, Perumal Nithiarasu, Pablo J. Blanco, Lucas O. Muller, Fredrik Eikeland Fossan, Leif Rune Hellevik,"
"Wouter P. Donders, Wouter Huberts, Marie Willemet, Jordi Alastruey"
Int. J. Numer. Meth. Biomed. Engng. 2015

"Refer to Table I and XI, XII and XIII and Figure 10 of the above-cited article."

All files are tab or space separated.

Files in this data supplement:

Filename: network.pdf (graphical representation of ADAN56)

Filename: mesh.csv (comma separated mesh file)
col 1: number of segment
col 2: first node of segment
col 3: last node of segment
col 4: length of segment [cm]
col 5: initial radius of segment [cm]
col 6: final radius of segment [cm]
col 7: resistance R1 [dyne*s/cm5] (if applicable)
col 8: resistance R2 [dyne*s/cm5] (if applicable)
col 9: compliance [cm5/dyne] (if applicable)
col 10: vessel (segment) name

Filename: daughters.csv (comma separated daughter file)
col 1: Segment number
col 2: Daughter 1 of the segment
col 3: Daughter 2 (bifurcation) of the segment
col 4: Daughter 3 (trifurcation) of the segment
col 5: Vessel name

Filename: mesh.xlsx (xlsx file containing the contents of mesh.csv and daughters.csv)
sheet 1: mesh.csv
sheet 2: daughters.csv
sheet 3: inflow.txt


Filename: inflow.txt (prescribed flow rate at inlet)
col 1: time [s]
col 2: flow rate [ml/s]

In NumData:

"Filename: X_Y.txt, with X={DCG,LCG,FEM,FVM,McC,STM}, Y={P,Q}"
col 1: time [s]
"col 2 to 13: pressure P [kPa] or flow rate Q [ml/s] for Z={AorticArchI,ThoAortaIII,AbdomAortaV,RightCCA,RightRenal,RightCommonIliac,RightICA,"
"RightRadial,RightInternalIliac,RightPOstInteross,RightFemoralII,RightAntTibial}"

"Filename: X.txt, with X={DCG,LCG,FEM,FVM,McC,STM}"
col 1: distance along aorta [m]
"col 2 to 7: pressure [kPa] for t={9.1,9.2,9.3,9.5,9.7,1.0} [s]"
col 8: systolic pressure [kPa]
col 9: diastolic pressure [kPa]
col 10: mean pressure [kPa]
