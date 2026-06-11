import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random 
import optax
from AdversarialInhibitoryGating.flip_flop_task import generate_flip_flop_data
from matplotlib import pyplot as plt 
N_E = 600
N_I = int(N_E/4)
N_IN, N_OUT = 3,3 
l_rate = 1e-3

optimizer = optax.adam(learning_rate=l_rate)

def init_ei_param(key, n_in, n_e, n_i, n_out):
    k1, k2, k3, k4, k5, k6 = random.split(key, 6)
    
    # Recurrent Scales (Glorot-style)
    # We want these to be around 1.0 - 1.2 to sustain memory
    scale_ee = 1.2 / jnp.sqrt(n_e)
    scale_ii = 1.0 / jnp.sqrt(n_i)
    
    # Cross-Talk Scales (E -> I and I -> E)
    # These should be slightly lower initially so they don't dominate
    scale_ie = 1.0 / jnp.sqrt(n_e)
    scale_ei = 1.0 / jnp.sqrt(n_i)

    return {
        # Recurrent
        "W_ee" : jnp.abs(random.normal(k1, (n_e, n_e))) * scale_ee,
        "W_ii" : -jnp.abs(random.normal(k4, (n_i, n_i))) * scale_ii,
        
        # Cross-Population
        "W_ie" : jnp.abs(random.normal(k2, (n_i, n_e))) * scale_ie,
        "W_ei" : -jnp.abs(random.normal(k3, (n_e, n_i))) * scale_ei,
        
        # Input/Output
        # Input weights don't need sqrt(N) scaling, but shouldn't be too huge
        "W_in" : random.normal(k5, (n_e + n_i, n_in)) * 2.0,
        
        # Output weights: Important! These read from N_E neurons.
        # If N_E is 400, use a smaller scale so the initial output isn't ±50.0
        "W_out": random.normal(k6, (n_out, n_e)) * (1.0 / jnp.sqrt(n_e))
    }
"""
def ei_step(params, states, x_t, n_e, n_i):
    h_e, h_i = states
    
    # Recurrent logic
    rec_e = jnp.dot(params["W_ee"], h_e) + jnp.dot(params['W_ei'], h_i)
    rec_i = jnp.dot(params["W_ie"], h_e) + jnp.dot(params['W_ii'], h_i)
    
    # Input logic - Slice the input weights
    # params['W_in'] is (500, 3)
    W_in_e = params['W_in'][:n_e, :] # (400, 3)
    W_in_i = params['W_in'][n_e:, :] # (100, 3)
    
    # Use jnp.dot for the input
    new_h_e = jnp.tanh(rec_e + jnp.dot(W_in_e, x_t))
    new_h_i = jnp.tanh(rec_i + jnp.dot(W_in_i, x_t))
    
    return (new_h_e, new_h_i), new_h_e
"""
def ei_step(params, states, x_t, n_e, n_i, dt=1.0, tau=10.0, g=1.1):
    """
    dt: Time step (e.g., 1.0ms)
    tau: Time constant (e.g., 10.0ms). Larger tau = slower, smoother integration.
    g: Gain factor. Higher g = more "chaotic"/stronger recurrence.
    """
    h_e, h_i = states
    decay = dt / tau
    
    # 1. Recurrent Inputs (scaled by g)
    # We apply 'g' to the recurrent weights to control the "edge of chaos"
    rec_e = g * (jnp.dot(params["W_ee"], h_e) + jnp.dot(params['W_ei'], h_i))
    rec_i = g * (jnp.dot(params["W_ie"], h_e) + jnp.dot(params['W_ii'], h_i))
    
    # 2. External Inputs
    W_in_e = params['W_in'][:n_e, :]
    W_in_i = params['W_in'][n_e:, :]
    input_e = jnp.dot(W_in_e, x_t)
    input_i = jnp.dot(W_in_i, x_t)
    
    # 3. Rate Update with Decay
    # new_h = (1 - decay) * old_h + decay * tanh(inputs)
    target_h_e = jnp.tanh(rec_e + input_e)
    target_h_i = jnp.tanh(rec_i + input_i)
    
    new_h_e = (1 - decay) * h_e + decay * target_h_e
    new_h_i = (1 - decay) * h_i + decay * target_h_i
    
    return (new_h_e, new_h_i), new_h_e  


def predict(params, inputs, n_e, n_i):
    
    batch_size, seq_len, _ = inputs.shape
    
    def rnn_loop(state, x_t):
        return ei_step(params, state, x_t, n_e, n_i)
    
    def single_sequence_predict(inp):
        init_h_e = jnp.zeros((n_e,))
        init_h_i = jnp.zeros((n_i,))
        init_state = (init_h_e, init_h_i)
        _, h_e_history = jax.lax.scan(rnn_loop, init_state, inp)
        return jnp.dot(h_e_history, params["W_out"].T)

    return jax.vmap(single_sequence_predict)(inputs)


def compute_losses(params, inputs, targets, n_e, n_i, alpha=0.1):
    """
    alpha: The adversarial weight
    Higher alpha = I-population tries harder to silence E-population
    """
    
    preds = predict(params, inputs, n_e, n_i)
    
    
    # Task loss 
    task_loss = jnp.mean(jnp.square(preds-targets))
    
    # Sparsity loss, minimizing L1 norm of E-activity
    # This forces E to find the most efficient (or degenerate) way to solve the problem 
    
    
    e_activity_penalty = jnp.mean(jnp.abs(preds))
    i_loss = task_loss + alpha * e_activity_penalty
    return task_loss, i_loss

def i_loss_decorrelation(h_e_history):
    # h_e_history shape: (Time, Neurons)
    # 1. Compute the correlation matrix between excitatory neurons
    # Adding a small epsilon for numerical stability
    corr_matrix = jnp.corrcoef(h_e_history.T + 1e-8)
    
    # 2. We want the off-diagonals to be 0
    # (Neurons should not be correlated with each other)
    n_e = h_e_history.shape[1]
    identity = jnp.eye(n_e)
    
    # Frobenius norm of (Corr - Identity)
    loss = jnp.mean(jnp.square(corr_matrix - identity))
    return loss


def make_train_step(optimizer, n_e, n_i):
    """
    This function 'bakes' the constants and the optimizer 
    into the train_step so JAX doesn't have to trace them.
    """
    
    @jax.jit
    def train_step(params, opt_state, inputs, targets, alpha):
        # n_e and n_i are now captured from the 'outer' scope
        
        def e_loss_fn(p):
            # Pass n_e, n_i into your compute_losses here
            t_loss, _ = compute_losses(p, inputs, targets, n_e, n_i, alpha)
            return t_loss
            
        def i_loss_fn(p):
            _, i_loss = compute_losses(p, inputs, targets, n_e, n_i, alpha)
            return i_loss

        grads_e = jax.grad(e_loss_fn)(params)
        grads_i = jax.grad(i_loss_fn)(params)
        
        combined_grads = {
            'W_ee' : grads_e['W_ee'],
            'W_ie' : grads_e['W_ie'],
            'W_out': grads_e['W_out'],
            "W_in":  grads_e["W_in"],
            "W_ei" : grads_i['W_ei'],
            'W_ii' : grads_i['W_ii'],
        }
        
        updates, new_opt_state = optimizer.update(combined_grads, opt_state)
        updated_params = optax.apply_updates(params, updates)
        
        final_params = {
            "W_ee": jnp.maximum(0.0, updated_params["W_ee"]),
            "W_ie": jnp.maximum(0.0, updated_params["W_ie"]),
            "W_ei": jnp.minimum(0.0, updated_params["W_ei"]),
            "W_ii": jnp.minimum(0.0, updated_params["W_ii"]),
            "W_in": updated_params["W_in"],
            "W_out": updated_params["W_out"]
        }
        return updated_params, new_opt_state, e_loss_fn(params)
    
    return train_step


def plot_final_results(params, n_e, n_i, seq_len=300):
    # 1. Generate a fresh, long-sequence test trial
    test_key = jax.random.PRNGKey(42)
    # We use a longer seq_len here to see if the memory holds over time
    inputs, targets = generate_flip_flop_data(test_key, batch_size=1, seq_len=seq_len, n_bits=3)
    
    # 2. Get network predictions
    # inputs[0] shape is (seq_len, 3)
    preds = predict(params, inputs, n_e, n_i)[0] 
    
    # 3. Plotting
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    for i in range(3):
        ax = axes[i]
        ax.plot(targets[0, :, i], 'k-', alpha=0.3, linewidth=3, label="Target")
        ax.plot(preds[:, i], 'r-', linewidth=1.5, label="Model Prediction")
        
        # Plot the input pulses for this specific bit
        # We scale them slightly so they are visible at the bottom
        ax.fill_between(range(seq_len), inputs[0, :, i] * 0.2 - 1.2, -1.2, 
                        color='blue', alpha=0.2, label="Input Pulses")
        
        ax.set_ylabel(f"Bit {i}")
        ax.set_ylim([-1.5, 1.5])
        if i == 0:
            ax.legend(loc='upper right', fontsize='small')
            ax.set_title("Network Output vs Target (Post-Training)")

    plt.xlabel("Time Steps")
    plt.tight_layout()
    plt.show()
    
    
key = jax.random.PRNGKey(0)
SEQ_LEN = 50
BATCH_SIZE = 64
EPOCHS = 10000
params = init_ei_param(key, N_IN, N_E, N_I, N_OUT)
opt_state = optimizer.init(params)
train_step = make_train_step(optimizer, N_E, N_I)
# Training Loop
for epoch in range(EPOCHS):
    # 1. Generate fresh data for this epoch
    key, subkey = jax.random.split(key)
    inputs, targets = generate_flip_flop_data(subkey, BATCH_SIZE, SEQ_LEN, N_OUT)
    
    # 2. Schedule alpha: Start at 0, ramp up to 0.05 after epoch 200
    alpha = 0.5 * jnp.clip((epoch - 200) / 800, 0.1, 1)
    
    # 3. Perform the adversarial training step
    params, opt_state, task_loss = train_step(
        params, opt_state, inputs, targets, alpha
    )
    
    # 4. Print progress
    if epoch % 100 == 0:
        print(f"Epoch {epoch} | Task Loss: {task_loss:.5f} | Alpha: {alpha:.3f}")
    if epoch % 1000 ==0: 
        plot_final_results(params, N_E, N_I)
