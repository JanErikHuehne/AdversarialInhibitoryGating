import jax.random as jrandom
import jax.numpy as jnp 
import jax 
from matplotlib import pyplot as plt 
def generate_flip_flop_data(key, batch_size, seq_len, n_bits=3):
    """
    Generates pulses and the corresponding memory targets
    """
    
    pulse_key, _ = jrandom.split(key)
    
    rand_vals = jrandom.uniform(pulse_key, (batch_size, seq_len, n_bits))
    
    inputs = jnp.where(rand_vals > 0.97, 1.0, 0.0)
    inputs = jnp.where(rand_vals < 0.03, -1.0, inputs)
    
    
    # To compute targets we need to carry forward the last non-zero pulse
    # This is essentially a cumulative last value seen scan 
    
    def body(last_val, current_in):
        new_val = jnp.where(jnp.absolute(current_in) > 0.5, current_in, last_val)
        return new_val, new_val 
    
    
    # 1. Define the function for a single sequence
    def scan_fn(inp):
        _, out = jax.lax.scan(body, jnp.zeros(n_bits), inp)
        return out

    # 2. Vectorize the function (vmap) and THEN call it with inputs
    targets = jax.vmap(scan_fn)(inputs)
    
    return inputs, targets 

# --- Visualization Script ---
def visualize_task(seq_len=200):
    key = jrandom.PRNGKey(42)  # Fixed key for reproducibility
    inputs, targets = generate_flip_flop_data(key, batch_size=1, seq_len=seq_len)
    
    # Squeeze out the batch dimension for plotting
    in_seq = inputs[0]    # Shape: (seq_len, 3)
    tar_seq = targets[0]  # Shape: (seq_len, 3)
    
    time = jnp.arange(seq_len)
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for i in range(3):
        # Plot pulses (inputs)
        axes[i].step(time, in_seq[:, i], where='post', label=f'Input Bit {i}', 
                     color=colors[i], alpha=0.3, linewidth=2)
        # Plot memory state (targets)
        axes[i].step(time, tar_seq[:, i], where='post', label=f'Target Bit {i}', 
                     color=colors[i], linewidth=2)
        
        axes[i].set_ylabel("Amplitude")
        axes[i].set_ylim(-1.2, 1.2)
        axes[i].legend(loc='upper right')
        axes[i].grid(True, alpha=0.3)

    plt.xlabel("Time Steps")
    plt.suptitle("3-Bit Flip-Flop Task: Inputs (Light) vs. Targets (Dark)", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Export to PNG
    plt.savefig("flip_flop_task.png", dpi=300)
    print("Visualization saved as flip_flop_task.png")
    plt.show()

if __name__ == "__main__":
    visualize_task()
