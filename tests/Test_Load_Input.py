# Load Input From Main File
import pickle


class Interface_object:
    def __init__(self, name, radius, mesh, connectors):
        self.Diameters_ = radius
        self.Nodes_distances_ = mesh
        self.Connections_ = connectors
        self.Name_ = name + "_trf"
        # self.save_obj()

    def save_obj(self):
        with open(self.Name_, "wb") as f:
            pickle.dump(self, f)


with open("Wales2", "rb") as f:
    Var_name = pickle.load(f)
