# Physics Details

## 🚀 Features

### 🎯 Physics
- **Complete Standard Model**: QED + QCD + Electroweak theory
- **Nuclear Database**: 12+ isotopes from H to U238 with experimental parameters
- **Realistic Nuclear Structure**: Woods-Saxon density profiles, shell effects
- **Advanced Collision Dynamics**: IP-Glasma initial conditions, Glauber geometry
- **Three-Nucleon Forces**: Disabled by default due to performance impact. Can be enabled by setting `include_three_nucleon_forces=True` in the `SimulationParameters`.

### 🎆 3D Visualization
- **Real-time 3D collision visualization** with Matplotlib
- **Particle production animation** showing expanding fireball
- **Nuclear structure display** with individual nucleons
- **Physics plots**: Temperature, energy density, particle multiplicity

### ⚡ Performance
- **Multithreaded computation** with automatic CPU core detection
- **Optimized algorithms** for maximum accuracy and speed
- **Adaptive time stepping** for optimal accuracy/speed balance
- **Memory-optimized** data structures for large systems

## 🏗️ Package Structure

```
quantum_lattice/
├── core/           # Main simulation engine
├── physics/        # Nuclear database & structure
├── numerical/      # Advanced numerical methods
└── gui/           # 3D visualization interface
```
