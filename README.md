# Piecewise PINN for a Tumor Model Parameter Estimation

A **Physics-Informed Neural Network (PINN)** framework designed to model tumor volume dynamics and estimate drug efficacy ($b$) from sparse experimental data.

## Basic Concept
Standard neural networks struggle with the "jumps" caused by periodic drug dosing. This model uses a **piecewise architecture**, where a separate neural network handles each time interval between doses, ensuring physical continuity and biological accuracy.

## Mathematical Background
The model is constrained by the following ODE system:

$$\frac{dx_1}{dt} = (a - n)x_1 - \frac{b \cdot x_1 \cdot x_3}{ED_{50} + x_3}$$
$$\frac{dx_2}{dt} = n \cdot x_1 + \frac{b \cdot x_1 \cdot x_3}{ED_{50} + x_3} - w \cdot x_2$$

* **$x_1, x_2$**: Living and dead tumor volumes.
* **$b$**: Target parameter (Treatment efficacy) discovered by the AI.
* **$x_3$**: Drug concentration (analytically calculated).

## Key Features
* **Piecewise Segments**: Individual networks for each dosing interval for higher precision.
* **Automatic Differentiation**: Uses PyTorch `autograd` to enforce ODE physics residuals via the chain rule.
* **Two-Phase Training**: 
    1.  **Warmup**: The AI learns the general growth/death shapes with a fixed $b$.
    2.  **Discovery**: $b$ is unfrozen, allowing the AI to pinpoint the true efficacy based on data.
* **Continuity Loss**: Acts as "mathematical glue" to ensure segments connect smoothly at dosing boundaries.

## Outputs
The script generates a `results_extended` folder containing:
* **Trajectory Plots**: PINN predictions vs. Ground Truth and fitted ODEs.
* **State Dynamics**: Internal living/dead tumor ratios over time.
* **Convergence Log**: Visualization of the $b$ parameter finding its target value.

## Quick Start
1.  **Install dependencies**:  
    `pip install torch numpy scipy matplotlib`
2.  **Run the script**: Executes the two-phase training automatically.
3.  **Google Colab**: If running in Colab, the results will be automatically zipped and downloaded upon completion.
