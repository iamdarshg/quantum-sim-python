# Usage

## Quick Start

### 1. GUI Mode (Recommended)
```bash
python demo.py gui
```
Or in Python:
```python
from quantum_lattice import launch_gui
launch_gui()
```

### 2. Command Line
```python
from quantum_lattice import create_simulator

# Create Au+Au collision at 200 GeV
simulator = create_simulator("Au197", "Au197", 200.0)
results = simulator.run_simulation()

print(f"Max temperature: {max(results['observables']['temperature']):.1f} MeV")
```

### 3. Interactive Demo
```bash
python demo.py
```

## Example Simulations

### RHIC Au+Au at 200 GeV
```python
simulator = create_simulator("Au197", "Au197", 200.0)
results = simulator.run_simulation()
```

### LHC Pb+Pb at 2.76 TeV
```python
simulator = create_simulator("Pb208", "Pb208", 2760.0)
results = simulator.run_simulation()
```

### Future O+O collisions
```python
simulator = create_simulator("O16", "O16", 100.0)
results = simulator.run_simulation()
```
