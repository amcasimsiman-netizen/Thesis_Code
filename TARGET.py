import numpy as np
from SPIRAL import ChemicalSignalModule, Simulation, default_params, render


class TargetSignalModule(ChemicalSignalModule):
    def seed(self, center):
        rho = np.sqrt(-self.params['GL_ETA'] / self.params['GL_A'])
        i0 = int(np.round((center[0] + self.radius) / self.k))
        j0 = int(np.round((center[1] + self.radius) / self.k))

        self.C[j0, i0] = rho
        self.W[j0, i0] = 0.0


class TargetSimulation(Simulation):
    def __init__(self, parameters):
        super().__init__(parameters)
        self.chemical_module = TargetSignalModule(parameters)


if __name__ == "__main__":
    sim_params_sym = default_params(placement='symmetric')
    sim_params_sym['CASE_NAME'] = 'Target Wave - Symmetric'

    sim_sym = TargetSimulation(sim_params_sym)
    sim_sym.initialize_simulation()
    render(sim_sym, sim_params_sym, "target_symmetric (1).mp4")

    sim_params_rand = default_params(placement='random', random_seed=None)
    sim_params_rand['CASE_NAME'] = 'Target Wave - Random'

    sim_rand = TargetSimulation(sim_params_rand)
    sim_rand.initialize_simulation()
    render(sim_rand, sim_params_rand, "target_random (1).mp4")