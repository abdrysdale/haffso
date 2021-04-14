from Main import main

FFR,gnode=main()

# to find the FFR in each vessel can use the following lines of code:
# FFR in vessel 1 is FFR[gnode[0,0]:gnode[0,1]]
# FFR in vessel 2 is FFR[gnode[1,0]:gnode[1,1]]
# FFR in each vessel follows a similar pattern

# for the purposes of testing I have hard codded the following to ensure 
# continuity of FFR across the vessel junction
ffr1=FFR[gnode[0,0]:gnode[0,1]]
ffr2=FFR[gnode[1,0]:gnode[1,1]]
ffr3=FFR[gnode[2,0]:gnode[2,1]]
ffr4=FFR[gnode[3,0]:gnode[3,1]]
ffr5=FFR[gnode[4,0]:gnode[4,1]]
