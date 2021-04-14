# test loading matlab files
def load_mat_input():

    import scipy.io
    import numpy as np
    mat = scipy.io.loadmat("MatInput")
    
    Daughter1=mat["Daughter1"]
    Daughter2=mat["Daughter2"]
    Daughter3=mat["Daughter3"]
    
    Length=np.divide(mat['Length'],10)
    
    Vessel=mat['Vessel']
    
    
    L={"1":mat['l1'],
       "2":mat['l2'],
       "3":mat['l3'],
       "4":mat['l4'],
       "5":mat['l5']}
    
    r={"1":mat['r1'],
       "2":mat['r2'],
       "3":mat['r3'],
       "4":mat['r4'],
       "5":mat['r5']}

    return Daughter1,Daughter2,Daughter3,Length,Vessel,L,r

