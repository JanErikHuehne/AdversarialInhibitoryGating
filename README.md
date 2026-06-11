# AdversarialInhibitoryGating
Can a "dumb" adverdary, one that knows nothing about the task and seeks a different objective than minimzing the task loss force the primary network to discover more robust, degenerate or biologically plausible solutions (like 3D manifolds for 3-bit memory)?
## The Adversarial Objective
We define two distinct loss terms that the populations trade off:
- E-Loss: 
    - CrossEntropy(y1,y2)
    - Goal: Minimize the error on the task 
    - Applied to $W_{EE}$ and $W_{EI}$
- I-Loss
    - Sum(m) + b ReversedTaskLoss
    - Goal: Maximize sparsity (make m as close to zero as possible) while trying to keep 
    the Task Loss below a catastrophe" threshold 
    - $W_{II}$ and $W_{IE}$

- We enforce Dale's low, EE and EI can only be positive, EI and II only be negative 

## The network
- We use a multiplicative gate, mimicing shunting inhibition found in biological dendrites
- Excitatory RNN: Computes the task 
- Inhibitory RNN: Observes $h_E$ and produces a mask $m \in [0,1]^N$
- The Effective State: $h_{eff} = h_E \odot m$



## Tasks
### Flip-Flop Memory Task

- The network is given multiple input channels with brief pulses, it must remember the sign of the last pulse for each channel until a new one arrives
